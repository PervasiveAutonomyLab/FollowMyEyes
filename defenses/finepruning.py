import os
import json
import torch
import torch.nn as nn
import numpy as np
from os.path import join
from typing import List, Dict
from torch.utils.data import DataLoader

from models import Transformer
from gazeformer import gazeformer
from dataset import fixation_dataset, COCOSearch18Collator
from utils import fixations2seq, seed_everything

DATASET_DIR      = "./dataset/"
VALID_FILE       = "5%_clean_data.json"
IMG_FTRS_DIR     = "./dataset/image_features"
EMBEDDINGS_FILE  = "embeddings.npy"

BACKDOOR_CKPT   = os.environ["BKDR_CHKPT"]
PRUNED_CKPT_OUT = os.environ["PRUNE_PATH"]

PRUNE_RATE       = 0.4
MAX_SAMPLES      = 1_000_000

# Model Architecture Parameters
IM_H, IM_W       = 20, 32
PATCH_SIZE       = 16
MAX_LEN          = 7
NUM_ENCODER      = 6
NUM_DECODER      = 6
HIDDEN_DIM       = 512
NHEAD            = 8
IMG_HIDDEN_DIM   = 2048
LM_HIDDEN_DIM    = 768
ENCODER_DROPOUT  = 0.1
DECODER_DROPOUT  = 0.2
CLS_DROPOUT      = 0.4

# Execution Settings
BATCH_SIZE       = 32
NUM_WORKERS      = 6
CUDA_DEVICE      = 0
SEED             = 42

@torch.no_grad()
def _collect_layerwise_activations(
    model: nn.Module,
    modules: List[nn.Module],
    dataloader: DataLoader,
    device: torch.device,
    max_samples: int,
) -> Dict[nn.Module, torch.Tensor]:
    """Profiles mean absolute activations per neuron using forward hooks."""
    model.eval()
    module_to_sum: Dict[nn.Module, torch.Tensor] = {}
    module_to_count: Dict[nn.Module, int] = {}

    def make_hook(m):
        def hook(module, inp, out):
            # Transformers output (Batch, Seq, Dim). Flatten to (N, Dim)
            out_cpu = out.detach().cpu()
            flat = out_cpu.reshape(-1, out_cpu.shape[-1])
            abs_sum = flat.abs().sum(dim=0)
            n_rows = flat.shape[0]

            if m not in module_to_sum:
                module_to_sum[m] = abs_sum.clone()
                module_to_count[m] = n_rows
            else:
                module_to_sum[m] += abs_sum
                module_to_count[m] += n_rows
        return hook

    hooks = [m.register_forward_hook(make_hook(m)) for m in modules]

    processed = 0
    for batch in dataloader:
        imgs, tgt_seq, mask, task, firstfix, _ = batch
        _ = model(src=imgs.to(device), tgt=firstfix.to(device), task=task.to(device))

        processed += imgs.size(0)
        if processed >= max_samples:
            break

    for h in hooks:
        h.remove()

    module_to_mean = {}
    for m in modules:
        if m in module_to_sum and module_to_count[m] > 0:
            module_to_mean[m] = module_to_sum[m] / module_to_count[m]
        else:
            # Fallback for modules never activated during profiling
            out_dim = m.weight.shape[0] if hasattr(m, "weight") else 0
            module_to_mean[m] = torch.zeros(out_dim)
            
    return module_to_mean

def prune_model(model, val_loader, modules, prune_rate, device, max_samples):
    """Zeroes out weights for the lowest-activation neurons in each module."""
    model.to(device)
    activations = _collect_layerwise_activations(model, modules, val_loader, device, max_samples)

    with torch.no_grad():
        for m in modules:
            mean_abs = activations[m]
            num_to_prune = int(prune_rate * mean_abs.numel())
            
            if num_to_prune <= 0:
                continue

            prune_idx = torch.argsort(mean_abs)[:num_to_prune]

            # Linear layer weights are (out_features, in_features)
            m.weight[prune_idx, :] = 0.0
            if m.bias is not None:
                m.bias[prune_idx] = 0.0
                
    return model

def get_prune_targets(model: nn.Module) -> List[nn.Module]:
    """Identifies all candidate layers for pruning in GazeFormer."""
    targets = []
    enc_wrap = model.transformer.encoder
    dec_wrap = model.transformer.decoder

    # 1. Projections
    targets.extend([enc_wrap.input_proj, enc_wrap.img_transform, enc_wrap.text_transform, dec_wrap.linear])

    # 2. Transformer FFNs (Both linear1 and linear2)
    for layer in enc_wrap.encoder.layers:
        targets.extend([layer.linear1, layer.linear2])
    for layer in dec_wrap.decoder.layers:
        targets.extend([layer.linear1, layer.linear2])

    # 3. GazeFormer Heads
    targets.append(model.firstfix_linear)
    targets.append(model.token_predictor)
    targets.extend([
        model.generator_y_mu, model.generator_x_mu, model.generator_t_mu,
        model.generator_y_logvar, model.generator_x_logvar, model.generator_t_logvar
    ])
    return targets


def main():
    seed_everything(SEED)
    device = torch.device(f"cuda:{CUDA_DEVICE}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Setup Data
    valid_path = join(DATASET_DIR, VALID_FILE)
    with open(valid_path, "r") as f:
        fixations_valid = json.load(f)
    
    seq_valid = fixations2seq(fixations=fixations_valid, max_len=MAX_LEN)
    valid_ds = fixation_dataset(seq_valid, img_ftrs_dir=IMG_FTRS_DIR)
    
    emb_dict = np.load(open(join(DATASET_DIR, EMBEDDINGS_FILE), "rb"), allow_pickle=True).item()
    collate = COCOSearch18Collator(emb_dict, MAX_LEN, IM_H, IM_W, PATCH_SIZE)
    
    val_loader = DataLoader(valid_ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, collate_fn=collate)

    # 2. Initialize Model
    transformer = Transformer(
        num_encoder_layers=NUM_ENCODER, nhead=NHEAD, d_model=HIDDEN_DIM,
        num_decoder_layers=NUM_DECODER, encoder_dropout=ENCODER_DROPOUT,
        decoder_dropout=DECODER_DROPOUT, dim_feedforward=HIDDEN_DIM,
        img_hidden_dim=IMG_HIDDEN_DIM, lm_dmodel=LM_HIDDEN_DIM, device=device
    ).to(device)

    model = gazeformer(transformer, (IM_H, IM_W), dropout=CLS_DROPOUT, max_len=MAX_LEN, device=device).to(device)

    # 3. Load Weights
    ckpt = torch.load(BACKDOOR_CKPT, map_location=device)
    state_dict = ckpt["model"] if "model" in ckpt else (ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.load_state_dict(state_dict, strict=True)

    # 4. Pruning
    targets = get_prune_targets(model)
    print(f"Targeting {len(targets)} modules. Pruning {PRUNE_RATE*100}% of neurons per layer...")
    
    model = prune_model(model, val_loader, targets, PRUNE_RATE, device, MAX_SAMPLES)

    # 5. Save
    os.makedirs(os.path.dirname(PRUNED_CKPT_OUT), exist_ok=True)
    torch.save({"model": model.state_dict()}, PRUNED_CKPT_OUT)
    print(f"Defense complete. Pruned model saved to {PRUNED_CKPT_OUT}")

if __name__ == "__main__":
    main()
