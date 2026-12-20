"""
Save a grid of random image/mask pairs with the mask drawn in red on top.
Use it to check by eye that masks line up with the cracks (and as a dataset
figure for the report).

Usage:
    python scripts/check_alignment.py [data_root] [n_per_split]
"""
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import load_pair, read_pairs  # noqa: E402


def overlay(image, mask, alpha=0.6):
    out = image.copy()
    out[mask > 0] = (1 - alpha) * out[mask > 0] + alpha * np.array([255, 0, 0])
    return out.astype(np.uint8)


def main(data_root="data/CRACK500", n=4):
    n = int(n)
    random.seed(0)
    splits = ("train", "val", "test")
    fig, axes = plt.subplots(len(splits), n, figsize=(4 * n, 2.6 * len(splits)))
    for row, split in enumerate(splits):
        for col, (img_path, mask_path) in enumerate(random.sample(read_pairs(data_root, split), n)):
            image, mask = load_pair(img_path, mask_path)
            ax = axes[row, col]
            ax.imshow(overlay(image, mask))
            ax.set_title(f"{split}: {img_path.stem}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    out = Path("figures/alignment_check.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
