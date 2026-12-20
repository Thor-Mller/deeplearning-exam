"""
Plot training curves (training loss and validation F1/ODS per epoch) for one or more runs.

    python scripts/plot_history.py runs/<name1> runs/<name2> ... [--out figures/training_curves.png]
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def read_history(run_dir):
    with (Path(run_dir) / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures/training_curves.png"))
    args = parser.parse_args()

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4))
    for run in args.run_dirs:
        h = read_history(run)
        ax_loss.plot(h["epoch"], h["train_loss"], label=run.name)
        ax_f1.plot(h["epoch"], h["val_ods"], label=run.name)

    ax_loss.set(xlabel="Epoch", ylabel="Training loss", title="Training loss")
    ax_f1.set(xlabel="Epoch", ylabel="Validation F1 (ODS)", title="Validation F1 (ODS)")
    for ax in (ax_loss, ax_f1):
        ax.grid(alpha=0.3)
    ax_f1.legend(fontsize=8)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
