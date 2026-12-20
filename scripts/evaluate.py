"""
Evaluate a trained run again and make figures for the report.

    python scripts/evaluate.py runs/<name> [--data_root data/CRACK500] [--out figures]

1. Picks the threshold with the best F1 on the validation set (same rule as training).
2. Reports test metrics on
     - the official test split, and
     - the test split WITHOUT crops from photos that also occur in train/val.
       CRACK500 contains 5 photos in both train and test (stored rotated), and
       1 photo in both val and test, so 32+ test crops are not truly unseen.
3. Saves figures/<name>_predictions.png: the best and worst test crops, with
   true positives, false positives and false negatives coloured.
4. Appends one row per test variant to results/eval.csv.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import Crack500, load_pair  # noqa: E402
from src.metrics import CrackMetrics, f1_from_counts  # noqa: E402
from src.model import build_model  # noqa: E402
from src.train import append_csv, evaluate  # noqa: E402

# Colours for the prediction figure
TP, FP, FN = (0, 200, 0), (230, 0, 0), (0, 120, 255)


def photo_id(stem):
    """'20160222_081011_1281_721' -> '20160222_081011' (the original photo)."""
    return "_".join(stem.split("_")[:2])


def leaked_photos(data_root):
    """Photo ids in the test split that also occur in train or val."""
    ids = {s: {photo_id(img.stem) for img, _ in Crack500(data_root, s).pairs}
           for s in ("train", "val", "test")}
    return ids["test"] & (ids["train"] | ids["val"])


@torch.no_grad()
def predict(model, dataset, device):
    """Yield (stem, probability map, mask) for every image in the dataset."""
    model.eval()
    for i in range(len(dataset)):
        image, mask, stem = dataset[i]
        h, w = mask.shape[-2:]
        prob = torch.sigmoid(model(image[None].to(device)))[0, 0, :h, :w]
        yield stem, prob, mask[0].to(device)


def colour_errors(image, mask, pred):
    out = image.copy()
    out[(pred == 1) & (mask == 1)] = TP
    out[(pred == 1) & (mask == 0)] = FP
    out[(pred == 0) & (mask == 1)] = FN
    return out.astype(np.uint8)


def prediction_figure(dataset, scores, threshold, model, device, path, n=3):
    """Rows: n best and n worst test crops. Columns: image, ground truth, errors."""
    ranked = sorted(scores, key=lambda s: s[1])
    chosen = ranked[-n:][::-1] + ranked[:n]
    by_stem = {img.stem: (img, msk) for img, msk in dataset.pairs}
    index = {img.stem: i for i, (img, _) in enumerate(dataset.pairs)}

    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 2.4 * len(chosen)))
    for row, (stem, f1) in enumerate(chosen):
        image, mask = load_pair(*by_stem[stem])
        x, m, _ = dataset[index[stem]]
        h, w = m.shape[-2:]
        with torch.no_grad():
            prob = torch.sigmoid(model(x[None].to(device)))[0, 0, :h, :w].cpu().numpy()
        pred = (prob >= threshold).astype(np.uint8)
        label = "best" if row < n else "worst"
        panels = [(image.astype(np.uint8), f"{stem}"),
                  (mask, "ground truth"),
                  (colour_errors(image, mask, pred), f"prediction ({label}, F1 = {f1:.2f})")]
        for col, (img, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.legend(handles=[Patch(color=np.array(c) / 255, label=l) for c, l in
                        ((TP, "true positive"), (FP, "false positive"), (FN, "false negative"))],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--data_root", default=None, help="override the run's data_root")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--results_csv", default="results/eval.csv")
    args = parser.parse_args()

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    data_root = args.data_root or cfg["data_root"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["encoder_weights"] = None  # weights come from best.pt, no download needed
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location=device))

    # 1. Threshold from validation
    val_loader = torch.utils.data.DataLoader(Crack500(data_root, "val"), batch_size=1)
    threshold = evaluate(model, val_loader, device).compute()["ods_threshold"]

    # 2. Test metrics, all crops and without leaked photos
    test = Crack500(data_root, "test")
    leaked = leaked_photos(data_root)
    all_metrics, clean_metrics, scores = CrackMetrics(), CrackMetrics(), []
    t_index = int(torch.argmin((all_metrics.thresholds - threshold).abs()))
    for stem, prob, mask in predict(model, test, device):
        all_metrics.update(prob, mask)
        if photo_id(stem) not in leaked:
            clean_metrics.update(prob, mask)
        pred = prob >= all_metrics.thresholds[t_index]
        gt = mask.bool()
        tp, fp, fn = [(a).sum().double().cpu() for a in (pred & gt, pred & ~gt, ~pred & gt)]
        scores.append((stem, f1_from_counts(tp, fp, fn).item()))

    n_clean = sum(photo_id(s) not in leaked for s, _ in scores)
    print(f"Leaked photos: {sorted(leaked)}  -> {len(scores) - n_clean} of {len(scores)} test crops")
    print(f"Threshold (from validation): {threshold}")
    for variant, metrics, n in (("official", all_metrics, len(scores)),
                                ("no_leak", clean_metrics, n_clean)):
        m = metrics.compute(threshold)
        row = {"name": cfg["name"], "test_set": variant, "n_crops": n, "threshold": threshold,
               **{k: round(m[k], 4) for k in ("precision", "recall", "f1", "iou", "ods", "ois")}}
        append_csv(args.results_csv, row)
        print(f"{variant:9s} " + "  ".join(f"{k} {v}" for k, v in row.items() if k not in ("name", "test_set")))

    # 3. Figure
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{cfg['name']}_predictions.png"
    prediction_figure(test, scores, threshold, model, device, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
