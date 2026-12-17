"""Shared evaluation backbone for the duration-inflation attack.

Loads GazeFormer, extracts ResNet features from raw images (trigger applied in pixel space)
and samples scanpaths with their fixation durations.
"""
import os
from os.path import join, exists
import numpy as np
import torch
import PIL.Image
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from models import Transformer, ResNetCOCO
from gazeformer import gazeformer

# GazeFormer / COCO-Search18 geometry (fixed by the trained model)
IM_H, IM_W, PATCH, MAX_LEN = 20, 32, 16, 7
FIX_W, FIX_H = 512, 320
NUM_SAMPLES = 10
SEED = 42
PATCH_SIZE = 128        # vision trigger: white 128x128 square, top-center (native pixels)

ZWSP = '\u200b'         # language trigger: zero-width space appended to the task
# modality -> (apply image patch, apply text trigger)
MOD = {'vision': (True, False), 'language': (False, True), 'multimodal': (True, True)}


def build_model(ckpt, device):
    tr = Transformer(num_encoder_layers=6, nhead=8, d_model=512, num_decoder_layers=6,
                     dim_feedforward=512, img_hidden_dim=2048, lm_dmodel=768, device=device).to(device)
    m = gazeformer(tr, spatial_dim=(IM_H, IM_W), max_len=MAX_LEN, device=device).to(device)
    state = torch.load(ckpt, map_location=device)
    m.load_state_dict(state.get('model', state))    # the NAD checkpoints are a bare state_dict
    m.eval()
    return m


# ------------------------------------------------------------------ features
_resize = T.Resize((FIX_H * 2, FIX_W * 2))
_norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def apply_patch(t, patch_size=PATCH_SIZE):
    _, H, W = t.shape
    left = max((W - patch_size) // 2, 0)
    t[:, 0:patch_size, left:left + patch_size] = 1.0   # white square, flush with the top, centered
    return t


def extract_features(backbone, image_path, trigger, patch_size=PATCH_SIZE):
    img = PIL.Image.open(image_path).convert('RGB')
    t = TF.to_tensor(img)
    if trigger:
        t = apply_patch(t, patch_size)
    x = _norm(_resize(t)).unsqueeze(0)
    with torch.no_grad():
        return backbone(x).squeeze().detach().cpu()


def get_features(backbone, image_id, image_path, trigger, cache_dir, patch_size=PATCH_SIZE):
    sub = join(cache_dir, 'trigger' if trigger else 'clean')
    os.makedirs(sub, exist_ok=True)
    fp = join(sub, f"{image_id:012d}.pth")
    if exists(fp):
        return torch.load(fp)
    f = extract_features(backbone, image_path, trigger, patch_size)
    torch.save(f, fp)
    return f


# ------------------------------------------------------------------ inference
def sample_scanpaths(model, feat, temb, device, num_samples=1):
    """feat: [640,2048] CPU tensor; temb: [768]. -> list of num_samples arrays [n_fixations, 3] of (y, x, t)."""
    src = feat.to(device).unsqueeze(0).repeat(num_samples, 1, 1)
    task = torch.tensor(temb.astype(np.float32)).to(device).unsqueeze(0).repeat(num_samples, 1)
    ff = torch.tensor([(IM_H // 2) * PATCH, (IM_W // 2) * PATCH]).unsqueeze(0).repeat(num_samples, 1)
    with torch.no_grad():
        tp, ys, xs, ts = (o.cpu().numpy() for o in model(src=src, tgt=ff, task=task))
    out = []
    for i in range(num_samples):
        stop = np.argmax(tp[:, i, :], axis=-1)
        stop[0] = 0                                     # the first fixation is always valid: frame center
        n = int(np.argmax(stop)) if stop.any() else MAX_LEN
        y = np.minimum(ys[:n, i, 0], IM_H * PATCH - 2)
        x = np.minimum(xs[:n, i, 0], IM_W * PATCH - 2)
        y[0], x[0] = (IM_H // 2) * PATCH, (IM_W // 2) * PATCH
        out.append(np.stack([y, x, ts[:n, i, 0]], axis=1))
    return out


def emb_vec(emb, task, use_text):
    return emb[task + ZWSP] if use_text else emb[task]
