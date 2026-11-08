import argparse
import json
import os
from os.path import join
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.decomposition import FastICA, PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from dataset import fixation_dataset, COCOSearch18Collator
from utils import fixations2seq, seed_everything
from models import Transformer
from securegaze_gazeformer import gazeformer

BATCH_SIZE = 64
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
NUM_WORKERS = 8

TEXT_TRIGGER = '\u200b'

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
    if isinstance(ckpt, dict):
        state = ckpt.get("model") or ckpt.get("state_dict") or ckpt
    else:
        state = ckpt

    model.load_state_dict(state, strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def prepare_loader_and_meta(dataset_dir, fixations_json, embeddings_file, img_ftrs_dir):
    with open(join(dataset_dir, fixations_json), "r") as f:
        fixs = json.load(f)

    seqs = fixations2seq(fixs, max_len=MAX_LEN)
    ds = fixation_dataset(seqs, img_ftrs_dir=img_ftrs_dir)

    with open(join(dataset_dir, embeddings_file), "rb") as f:
        emb_dict = np.load(f, allow_pickle=True).item()

    collate = COCOSearch18Collator(emb_dict, MAX_LEN, IM_H, IM_W, PATCH_SIZE)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate,
    )
    return loader, fixs


def build_decoder_seed(model, firstfix):
    tgt_input = torch.zeros(model.max_len, firstfix.size(0), model.hidden_dim, device=firstfix.device)
    tgt_input[0, :, :] = model.firstfix_linear(model.queryfix_embed[firstfix[:, 0], firstfix[:, 1], :])
    return tgt_input


def get_decoder_outs(model, imgs, tasks, firstfix):
    tgt_input = build_decoder_seed(model, firstfix)

    memory, task_emb = model.transformer.encoder(
        imgs,
        task=tasks,
        mask=None,
        src_key_padding_mask=None,
        patchpos_embed=model.patchpos_embed,
    )

    task_rep = task_emb.unsqueeze(0).repeat(memory.size(0), 1, 1)
    memory_task = model.transformer.decoder.dropout(
        model.transformer.decoder.activation(
            model.transformer.decoder.linear(torch.cat([memory, task_rep], dim=-1))
        )
    )

    outs = model.transformer.decoder.decoder(
        tgt_input,
        memory_task,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        querypos_embed=model.querypos_embed.weight.unsqueeze(1),
        patchpos_embed=model.patchpos_embed,
    )

    if model.transformer.decoder.decoder.norm is not None:
        outs = model.transformer.decoder.decoder.norm(outs)

    outs = model.dropout(outs)
    return outs


def extract_representations(model, loader, device, pooling="mean"):
    reps = []
    with torch.no_grad():
        for imgs, _, _, tasks, firstfix, _ in loader:
            imgs = imgs.to(device)
            tasks = tasks.to(device)
            firstfix = firstfix.to(device)
            outs = get_decoder_outs(model, imgs, tasks, firstfix)  # [seq, batch, hidden]

            if pooling == "mean":
                rep = outs.mean(dim=0)
            elif pooling == "first":
                rep = outs[0]
            else:
                rep = outs.mean(dim=0)
            reps.append(rep.cpu().numpy())
    return np.concatenate(reps, axis=0)

def get_task_name(entry, default="unknown"):
    for key in ["task", "task_name", "condition", "target", "query"]:
        if key in entry:
            return str(entry[key]).replace(TEXT_TRIGGER, "").strip()
    return default

def reduce_features(X, method="ica", n_components=10, seed=42):
    n = X.shape[0]
    d = X.shape[1]
    k = max(2, min(n_components, d, n - 1))
    if method == "ica":
        try:
            return FastICA(n_components=k, random_state=seed, whiten='unit-variance', max_iter=1000).fit_transform(X)
        except Exception:
            return PCA(n_components=k, random_state=seed).fit_transform(X)
    return PCA(n_components=k, random_state=seed).fit_transform(X)


def cluster_group(X_red, seed=42):
    km = KMeans(n_clusters=2, n_init=20, random_state=seed)
    labels = km.fit_predict(X_red)
    sil = -1.0
    try:
        if len(np.unique(labels)) == 2:
            sil = float(silhouette_score(X_red, labels))
    except Exception:
        pass
    return labels, sil


def run_activation_clustering(reps, fixs, min_group_size=20, max_small_cluster_frac=0.10, min_silhouette=0.15, reduce_method="ica", n_components=10, seed=42):
    groups = defaultdict(list)
    for idx, entry in enumerate(fixs):
        groups[get_task_name(entry)].append(idx)

    results = []
    suspicious_global = []

    for task_name, indices in groups.items():
        if len(indices) < min_group_size:
            continue

        X = reps[indices]
        X_red = reduce_features(X, method=reduce_method, n_components=n_components, seed=seed)
        cluster_labels, sil = cluster_group(X_red, seed=seed)
        counts = np.bincount(cluster_labels, minlength=2)
        small_cluster = int(np.argmin(counts))
        small_frac = float(counts[small_cluster] / len(indices))

        suspicious_local = [indices[i] for i, c in enumerate(cluster_labels) if c == small_cluster]
        flagged = bool(sil >= min_silhouette and small_frac <= max_small_cluster_frac)

        results.append({
            "task": task_name,
            "num_samples": len(indices),
            "silhouette": sil,
            "small_cluster_fraction": small_frac,
            "small_cluster_size": int(counts[small_cluster]),
            "flagged": flagged,
            "suspicious_indices": suspicious_local if flagged else [],
        })

        if flagged:
            suspicious_global.extend(suspicious_local)

    suspicious_global = sorted(set(suspicious_global))
    return results, suspicious_global


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", type=str, default="./dataset")
    p.add_argument("--fixations_json", type=str, required=True)
    p.add_argument("--embeddings_file", type=str, default="embeddings.npy")
    p.add_argument("--img_ftrs_dir", type=str, default="./dataset/image_features")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--pooling", type=str, default="mean", choices=["mean", "first"])
    p.add_argument("--reduce_method", type=str, default="ica", choices=["ica", "pca"])
    p.add_argument("--n_components", type=int, default=10)
    p.add_argument("--min_group_size", type=int, default=20)
    p.add_argument("--max_small_cluster_frac", type=float, default=0.35)
    p.add_argument("--min_silhouette", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)

    loader, fixs = prepare_loader_and_meta(
        dataset_dir=args.dataset_dir,
        fixations_json=args.fixations_json,
        embeddings_file=args.embeddings_file,
        img_ftrs_dir=args.img_ftrs_dir,
    )
    model = build_model(args.ckpt, device)
    reps = extract_representations(model, loader, device, pooling=args.pooling)

    group_results, suspicious_indices = run_activation_clustering(
        reps,
        fixs,
        min_group_size=args.min_group_size,
        max_small_cluster_frac=args.max_small_cluster_frac,
        min_silhouette=args.min_silhouette,
        reduce_method=args.reduce_method,
        n_components=args.n_components,
        seed=args.seed,
    )

    print(f"Groups analyzed: {len(group_results)}")
    print(f"Suspicious samples flagged: {len(suspicious_indices)}")
    for row in group_results:
        print(
            f"task={row['task']} n={row['num_samples']} flagged={row['flagged']} "
            f"sil={row['silhouette']:.4f} small_frac={row['small_cluster_fraction']:.4f}"
        )


if __name__ == "__main__":
    main()
    
