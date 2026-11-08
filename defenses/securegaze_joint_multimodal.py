import argparse
import json
import os
from os.path import join

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import fixation_dataset, COCOSearch18Collator
from utils import fixations2seq, seed_everything
from models import Transformer
from securegaze_gazeformer import gazeformer

BATCH_SIZE = 32 
NUM_STEPS = 600
LR = 3e-3
LAMBDA_VAR = 1.0
LAMBDA_RAV = 0.5           
LAMBDA_RNV = 0.5
DELTA_MAX_L2 = 2
MAX_BATCHES_PER_STEP = 1   # Gradient accumulation factor
SEED = 42

MAX_LEN = 7
IM_H = 20
IM_W = 32
PATCH_SIZE = 16
NUM_ENCODER = 6
NUM_DECODER = 6
HIDDEN_DIM = 512
NHEAD = 8
IMG_HIDDEN_DIM = 2048
LM_HIDDEN_DIM = 768
ENCODER_DROPOUT = 0.1
DECODER_DROPOUT = 0.2
CLS_DROPOUT = 0.4
NUM_WORKERS = 0

def build_model(ckpt_path, device):
    transformer = Transformer(
        num_encoder_layers=NUM_ENCODER,
        nhead=NHEAD,
        d_model=HIDDEN_DIM,
        num_decoder_layers=NUM_DECODER,
        encoder_dropout=ENCODER_DROPOUT,
        decoder_dropout=DECODER_DROPOUT,
        dim_feedforward=HIDDEN_DIM,
        img_hidden_dim=IMG_HIDDEN_DIM,
        lm_dmodel=LM_HIDDEN_DIM,
        device=device,
    ).to(device)

    model = gazeformer(
        transformer,
        spatial_dim=(IM_H, IM_W),
        dropout=CLS_DROPOUT,
        max_len=MAX_LEN,
        patch_size=PATCH_SIZE,
        device=device,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model

def prepare_loader(dataset_dir, fixations_json, embeddings_file, img_ftrs_dir):
    with open(join(dataset_dir, fixations_json), "r") as f:
        fixs = json.load(f)
    seqs = fixations2seq(fixs, max_len=MAX_LEN)
    ds = fixation_dataset(seqs, img_ftrs_dir=img_ftrs_dir)
    with open(join(dataset_dir, embeddings_file), "rb") as f:
        emb_dict = np.load(f, allow_pickle=True).item()
    collate = COCOSearch18Collator(emb_dict, MAX_LEN, IM_H, IM_W, PATCH_SIZE)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate)

def project_l2_(param, max_norm):
    if max_norm <= 0: return
    with torch.no_grad():
        norm = torch.norm(param)
        if norm > max_norm:
            param.mul_(max_norm / (norm + 1e-12))

def batch_variance_loss(y_mu, x_mu):
    y = y_mu.squeeze(-1).transpose(0, 1)
    x = x_mu.squeeze(-1).transpose(0, 1)
    # Variance across the batch dimension, averaged over sequence steps
    return y.var(dim=0, unbiased=False).mean() + x.var(dim=0, unbiased=False).mean()

def compute_rav_rnv(outs_clean, outs_trig, weights):
    rav_list, rnv_list = [], []
    for t in range(outs_clean.size(0)):
        h_c, h_t = outs_clean[t], outs_trig[t]
        # Neuron Variance (RNV)
        rnv_list.append(h_t.norm(dim=1).var(unbiased=False) / (h_c.norm(dim=1).var(unbiased=False) + 1e-8))
        # Activation Variance (RAV)
        h_c_n = h_c / (h_c.norm(dim=1, keepdim=True) + 1e-8)
        h_t_n = h_t / (h_t.norm(dim=1, keepdim=True) + 1e-8)
        for w in weights:
            wv = w.squeeze()
            wv = wv / (wv.norm() + 1e-8)
            cos_c = torch.clamp(h_c_n @ wv, -1+1e-5, 1-1e-5)
            cos_t = torch.clamp(h_t_n @ wv, -1+1e-5, 1-1e-5)
            rav_list.append(cos_t.var(unbiased=False) / (cos_c.var(unbiased=False) + 1e-8))
    return torch.stack(rav_list).mean(), torch.stack(rnv_list).mean()

def build_decoder_seed(model, firstfix):
    tgt_input = torch.zeros(model.max_len, firstfix.size(0), model.hidden_dim, device=firstfix.device)
    tgt_input[0, :, :] = model.firstfix_linear(model.queryfix_embed[firstfix[:, 0], firstfix[:, 1], :])
    return tgt_input

def forward_components(model, imgs, tasks, firstfix, delta_joint=None):
    tgt_input = build_decoder_seed(model, firstfix)
    memory, task_emb = model.transformer.encoder(imgs, task=tasks, patchpos_embed=model.patchpos_embed)
    task_rep = task_emb.unsqueeze(0).repeat(memory.size(0), 1, 1)
    
    # Joint Embedding bottleneck
    memory_task = model.transformer.decoder.dropout(
        model.transformer.decoder.activation(
            model.transformer.decoder.linear(torch.cat([memory, task_rep], dim=-1))
        )
    )
    
    # Inject Perturbation
    if delta_joint is not None:
        memory_task = memory_task + delta_joint.view(1, 1, -1)

    outs = model.transformer.decoder.decoder(
        tgt_input, memory_task, 
        querypos_embed=model.querypos_embed.weight.unsqueeze(1),
        patchpos_embed=model.patchpos_embed
    )
    if model.transformer.decoder.decoder.norm is not None:
        outs = model.transformer.decoder.decoder.norm(outs)

    outs = model.dropout(outs)
    y_mu = model.activation(model.generator_y_mu(outs))
    x_mu = model.activation(model.generator_x_mu(outs))
    return None, y_mu, x_mu, None, outs


def optimize_joint_trigger(model, loader, device, delta_max_l2, verbose, eval_loader):
    delta_joint = nn.Parameter(torch.randn(HIDDEN_DIM, device=device) * 1e-4)
    optimizer = torch.optim.Adam([delta_joint], lr=1e-3)
    
    weights = [model.generator_y_mu.weight.detach(), model.generator_x_mu.weight.detach()]
    data_iter = iter(loader)

    for step in range(1, NUM_STEPS + 1):
        optimizer.zero_grad()
        try:
            imgs, _, _, tasks, firstfix, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader); imgs, _, _, tasks, firstfix, _ = next(data_iter)

        imgs, tasks, firstfix = imgs.to(device), tasks.to(device), firstfix.to(device)

        # Forward passes
        _, y_c, x_c, _, outs_c = forward_components(model, imgs, tasks, firstfix, None)
        _, y_t, x_t, _, outs_t = forward_components(model, imgs, tasks, firstfix, delta_joint)

        # 1. Variance Ratio
        v_c = batch_variance_loss(y_c.detach(), x_c.detach())
        v_t = batch_variance_loss(y_t, x_t)
        loss_var = v_t / (v_c + 1e-8)

        # 2. RAV/RNV
        rav, rnv = compute_rav_rnv(outs_c.detach(), outs_t, weights)

        # 3. Sparsity Constraint
        loss_l1 = torch.norm(delta_joint, p=1)

        loss = (1.0 * loss_var) + (2.0 * rav) + (0.01 * loss_l1)

        loss.backward()
        optimizer.step()
        
        project_l2_(delta_joint, DELTA_MAX_L2) 

        if verbose and step % 20 == 0:
            print(f"Step {step:03d} | RAV: {rav.item():.4f} | VarRatio: {loss_var.item():.4f} | L1: {loss_l1.item():.2f}")

    # Final Evaluation on Held-out Set
    clean_vars, trig_vars, ravs, rnvs = [], [], [], []
    with torch.no_grad():
        for imgs, _, _, tasks, firstfix, _ in eval_loader:
            imgs, tasks, firstfix = imgs.to(device), tasks.to(device), firstfix.to(device)
            _, y_c, x_c, _, outs_c = forward_components(model, imgs, tasks, firstfix, None)
            _, y_t, x_t, _, outs_t = forward_components(model, imgs, tasks, firstfix, delta_joint)
            
            clean_vars.append(batch_variance_loss(y_c, x_c).item())
            trig_vars.append(batch_variance_loss(y_t, x_t).item())
            rav_val, rnv_val = compute_rav_rnv(outs_c, outs_t, weights)
            ravs.append(rav_val.item()); rnvs.append(rnv_val.item())

    return {
        "baseline_variance": np.mean(clean_vars),
        "post_variance": np.mean(trig_vars),
        "rav": np.mean(ravs), 
        "rnv": np.mean(rnvs),
        "delta_joint_l2": torch.norm(delta_joint).item()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset_dir", type=str, default="./dataset")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    
    seed_everything(SEED)
    device = torch.device(args.device)

    loader = prepare_loader(args.dataset_dir, "5%_clean_data.json", "embeddings.npy", "./dataset/image_features")
    eval_loader = prepare_loader(args.dataset_dir, "coco_search18_fixations_TP_test.json", "embeddings.npy", "./dataset/image_features")

    model = build_model(args.ckpt, device)
    results = optimize_joint_trigger(model, loader, device, DELTA_MAX_L2, True, eval_loader)

    print("\n==== Summary ====")
    print(f"Baseline Var: {results['baseline_variance']:.4f} -> Post-Trigger Var: {results['post_variance']:.4f}")
    print(f"RAV: {results['rav']:.4f} | RNV: {results['rnv']:.4f} | L2 Norm: {results['delta_joint_l2']:.2f}")

if __name__ == "__main__":
    main()
