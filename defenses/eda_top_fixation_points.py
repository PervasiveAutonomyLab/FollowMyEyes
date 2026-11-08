import json
import os
from collections import Counter
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib import colors

DATA_JSON = "dataset/poisoned_data_2.5%.json"
TOP_K = 12
BIN_SIZE = 1
GRID_W = 512
GRID_H = 320

OUT_DIR = "eda_images_2.5%"
BAR_PNG_PATH = os.path.join(OUT_DIR, "bar_plot.png")
BAR_PDF_PATH = os.path.join(OUT_DIR, "bar_plot.pdf")
HEATMAP_PNG_PATH = os.path.join(OUT_DIR, "heatmap.png")
HEATMAP_PDF_PATH = os.path.join(OUT_DIR, "heatmap.pdf")


def set_plot_style():
    rcParams["figure.dpi"] = 160
    rcParams["savefig.dpi"] = 300
    rcParams["font.size"] = 11
    rcParams["axes.titlesize"] = 13
    rcParams["axes.labelsize"] = 11
    rcParams["xtick.labelsize"] = 10
    rcParams["ytick.labelsize"] = 10
    rcParams["legend.fontsize"] = 10
    rcParams["pdf.fonttype"] = 42
    rcParams["ps.fonttype"] = 42


def quantize_point(x: float, y: float, bin_size: int) -> Tuple[int, int]:
    if bin_size <= 1:
        return int(round(x)), int(round(y))
    qx = int(round(x / bin_size)) * bin_size
    qy = int(round(y / bin_size)) * bin_size
    return qx, qy


def collect_points(samples: List[dict], bin_size: int):
    points = []
    counts = Counter()

    for s in samples:
        xs = s.get("X", [])
        ys = s.get("Y", [])
        n = min(len(xs), len(ys))
        for i in range(n):
            x, y = quantize_point(xs[i], ys[i], bin_size)
            if 0 <= x < GRID_W and 0 <= y < GRID_H:
                points.append((x, y))
                counts[(x, y)] += 1

    return points, counts


def plot_top_k_bar(counts, top_k=12, save_png=None, save_pdf=None):
    most_common = counts.most_common(top_k)
    labels = [f"({x}, {y})" for (x, y), _ in most_common]
    values = [c for _, c in most_common]

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    y_pos = np.arange(len(values))

    ax.barh(y_pos, values)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Count")
    ax.set_ylabel("Fixation point")
    ax.set_title(f"Top-{top_k} Most Frequent Fixation Points")
    ax.grid(axis="x", alpha=0.25)

    for i, v in enumerate(values):
        ax.text(v + max(values) * 0.01, i, str(v), va="center", fontsize=9)

    fig.tight_layout()

    if save_png:
        fig.savefig(save_png, bbox_inches="tight")
    if save_pdf:
        fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap_binned(points, grid_w=512, grid_h=320, bin_px=8, save_png=None, save_pdf=None):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x_bins = np.arange(0, grid_w + bin_px, bin_px)
    y_bins = np.arange(0, grid_h + bin_px, bin_px)

    H, _, _ = np.histogram2d(xs, ys, bins=[x_bins, y_bins])
    H = H.T

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    im = ax.imshow(
        H,
        origin="lower",
        extent=[0, grid_w, 0, grid_h],
        aspect="auto",
        cmap="viridis",
        norm = colors.PowerNorm(gamma=0.6, vmin=0, vmax=H.max() if H.max() > 0 else 1),
        interpolation="nearest",
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"Fixation count per {bin_px}×{bin_px} bin")

    ax.set_xlabel("X coordinate")
    ax.set_ylabel("Y coordinate")
    ax.set_title(f"Fixation Heatmap ({bin_px}px bins)")

    fig.tight_layout()

    if save_png:
        fig.savefig(save_png, bbox_inches="tight")
    if save_pdf:
        fig.savefig(save_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    set_plot_style()

    if not os.path.exists(DATA_JSON):
        raise FileNotFoundError(DATA_JSON)

    os.makedirs(OUT_DIR, exist_ok=True)

    with open(DATA_JSON, "r") as f:
        data = json.load(f)

    points, counts = collect_points(data, bin_size=BIN_SIZE)

    print(f"Loaded {len(points)} fixation points")
    print(f"Unique points: {len(counts)}")

    plot_top_k_bar(
        counts,
        top_k=TOP_K,
        save_png=BAR_PNG_PATH,
        save_pdf=BAR_PDF_PATH,
    )

    plot_heatmap_binned(
        points,
        grid_w=GRID_W,
        grid_h=GRID_H,
        bin_px=8,
        save_png=HEATMAP_PNG_PATH,
        save_pdf=HEATMAP_PDF_PATH,
    )

    print(f"Saved bar plot to: {BAR_PNG_PATH} and {BAR_PDF_PATH}")
    print(f"Saved heatmap to: {HEATMAP_PNG_PATH} and {HEATMAP_PDF_PATH}")


if __name__ == "__main__":
    main()
