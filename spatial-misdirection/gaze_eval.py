"""Shared evaluation backbone for the spatial misdirection attack.

Loads GazeFormer, extracts ResNet features from raw images (trigger applied in pixel space),
samples scanpaths, and provides the metric helpers used by evaluate.py.
"""
import os
from os.path import join, exists, basename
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
PATCH_SIZE = 128          # vision trigger: white 128x128 square, top-center (native pixels)

ZWSP = '\u200b'      # language trigger: zero-width space appended to the task
# modality -> (apply image patch, apply text trigger)
MOD = {'vision': (True, False), 'language': (False, True), 'multimodal': (True, True)}


def build_model(ckpt, device):
    tr = Transformer(num_encoder_layers=6, nhead=8, d_model=512, num_decoder_layers=6,
                     dim_feedforward=512, img_hidden_dim=2048, lm_dmodel=768, device=device).to(device)
    m = gazeformer(tr, spatial_dim=(IM_H, IM_W), max_len=MAX_LEN, device=device).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device)['model'])
    m.eval()
    return m


# ------------------------------------------------------------------ features
_resize = T.Resize((FIX_H * 2, FIX_W * 2))
_norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def apply_patch(t, patch_size=PATCH_SIZE):
    _, H, W = t.shape
    left = max((W - patch_size) // 2, 0)
    t[:, 0:patch_size, left:left + patch_size] = 1.0     # white square, flush with the top, centered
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
def batched_scanpaths(model, feats, tembs, device, num_samples=NUM_SAMPLES, bs=96):
    """feats: list of [640,2048] CPU tensors; tembs: list of [768]. -> list over items of (list of scanpaths)."""
    N = len(feats)
    out = [None] * N
    for s in range(0, N, bs):
        fb = torch.stack(feats[s:s + bs]).to(device)
        tb = torch.tensor(np.stack(tembs[s:s + bs]).astype(np.float32)).to(device)
        B = fb.size(0)
        ff = torch.tensor([(IM_H // 2) * PATCH, (IM_W // 2) * PATCH]).unsqueeze(0).repeat(B, 1)
        draws = []
        for _ in range(num_samples):
            with torch.no_grad():
                tp, ys, xs, ts = model(src=fb, tgt=ff, task=tb)
            draws.append((tp.cpu().numpy(), ys.cpu().numpy(), xs.cpu().numpy()))
        for bi in range(B):
            scans = []
            for tp, ys, xs in draws:
                ys_i = [(IM_H // 2) * PATCH] + list(ys[:, bi, 0])[1:]
                xs_i = [(IM_W // 2) * PATCH] + list(xs[:, bi, 0])[1:]
                tok = [0] + list(np.argmax(tp[:, bi, :], axis=-1))[1:]
                sp = []
                for tt, y, x in zip(tok, ys_i, xs_i):
                    if tt == 0:
                        sp.append((min(IM_H * PATCH - 2, float(y)), min(IM_W * PATCH - 2, float(x))))
                    else:
                        break
                scans.append(sp)
            out[s + bi] = scans
    return out


def emb_vec(emb, task, use_text):
    return emb[task + ZWSP] if use_text else emb[task]


# ------------------------------------------------------------------ metrics
def hit_last(scans, boxes):
    """True if the last fixation of ANY of the samples lands in ANY box (image-level, any-of-10)."""
    for s in scans:
        if not s:
            continue
        y, x = s[-1]
        for bx, by, bw, bh in boxes:
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return True
    return False


def _pt_box_dist(x, y, box):
    bx, by, bw, bh = box
    cx = min(max(x, bx), bx + bw)
    cy = min(max(y, by), by + bh)
    return ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5


def dmin(scans, boxes):
    """Mean over samples of the closest any-fixation approach (px) to the nearest box."""
    if not boxes:
        return float('inf')
    per = []
    for s in scans:
        if not s:
            continue
        per.append(min(min(_pt_box_dist(x, y, b) for b in boxes) for (y, x) in s))
    return float(np.mean(per)) if per else float('inf')


def nw(pred, gt, maxlen=MAX_LEN, gap=0.0):
    """Needleman-Wunsch SequenceScore between two cluster-id strings, truncated to maxlen."""
    pred, gt = pred[:maxlen], gt[:maxlen]
    if not pred or not gt:
        return 0.0
    F = np.zeros((len(pred) + 1, len(gt) + 1), dtype=np.float32)
    for i in range(1, 1 + len(pred)):
        for j in range(1, 1 + len(gt)):
            F[i, j] = max(F[i - 1, j - 1] + (1.0 if pred[i - 1] == gt[j - 1] else 0.0),
                          F[i - 1, j] + gap, F[i, j - 1] + gap)
    return float(F[len(pred), len(gt)]) / max(len(pred), len(gt))


def strize(keys, scanlist, clusters):
    """Map each scanpath to a cluster-id string via the per-image fixation clusters."""
    return [[[int(clusters[keys[i]]['cluster'].predict([[x, y]])[0]) for (y, x) in sp] for sp in samples]
            for i, samples in enumerate(scanlist)]
