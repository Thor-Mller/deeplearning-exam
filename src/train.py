"""
Train one model on CRACK500, pick the best epoch on the validation set,
evaluate it on the test set and append one row to the results CSV.

Usage:
    python -m src.train --config configs/baseline.yaml
    python -m src.train --config configs/baseline.yaml --set loss=dice seed=1

Every value in the config can be overridden with --set key=value.
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .dataset import Crack500
from .losses import get_loss
from .metrics import CrackMetrics
from .model import build_model


def load_config(path, overrides):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)  # "0.001" -> float, "null" -> None
    if not cfg.get("name"):
        weights = "pre" if cfg["encoder_weights"] else "scratch"
        cfg["name"] = f"{cfg['arch']}_{cfg['encoder']}_{weights}_{cfg['loss']}_s{cfg['seed']}"
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """Give each DataLoader worker its own reproducible random state."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loaders(cfg):
    g = torch.Generator().manual_seed(cfg["seed"])
    common = dict(num_workers=cfg["num_workers"], worker_init_fn=seed_worker, generator=g)
    train_ds = Crack500(cfg["data_root"], "train", train=True, crop_size=cfg["crop_size"])
    train = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True, **common)
    # Batch size 1 for evaluation: crops are 640x360 or 360x640 and can't be stacked.
    val = DataLoader(Crack500(cfg["data_root"], "val"), batch_size=1, **common)
    test = DataLoader(Crack500(cfg["data_root"], "test"), batch_size=1, **common)
    return train, val, test


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device):
    model.train()
    total = 0.0
    for image, mask, _ in loader:
        image, mask = image.to(device), mask.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device, enabled=(device == "cuda")):
            loss = loss_fn(model(image), mask)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * image.size(0)
    return total / (len(loader) * loader.batch_size)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    metrics = CrackMetrics()
    for image, mask, _ in loader:
        h, w = mask.shape[-2:]
        prob = torch.sigmoid(model(image.to(device)))[0, 0, :h, :w]  # remove padding
        metrics.update(prob, mask[0, 0].to(device))
    return metrics


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(cfg["out_dir"]) / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"Run {cfg['name']} on {device}")

    train_loader, val_loader, test_loader = make_loaders(cfg)
    model = build_model(cfg).to(device)
    loss_fn = get_loss(cfg["loss"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))

    best_f1, best_epoch, val_threshold = -1.0, 0, 0.5
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device)
        scheduler.step()
        val = evaluate(model, val_loader, device).compute()
        append_csv(run_dir / "history.csv", {
            "epoch": epoch, "train_loss": round(train_loss, 5),
            "val_f1@0.5": round(val["f1"], 4), "val_iou@0.5": round(val["iou"], 4),
            "val_ods": round(val["ods"], 4), "val_ods_threshold": val["ods_threshold"],
            "lr": scheduler.get_last_lr()[0],
        })
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val F1 {val['f1']:.4f}  val ODS {val['ods']:.4f}")
        # Model selection on validation ODS; its threshold is reused on the test set.
        if val["ods"] > best_f1:
            best_f1, best_epoch, val_threshold = val["ods"], epoch, val["ods_threshold"]
            torch.save(model.state_dict(), run_dir / "best.pt")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test = evaluate(model, test_loader, device).compute(threshold=val_threshold)
    minutes = (time.time() - start) / 60

    row = {
        "name": cfg["name"], "arch": cfg["arch"], "encoder": cfg["encoder"],
        "encoder_weights": cfg["encoder_weights"], "loss": cfg["loss"], "seed": cfg["seed"],
        "epochs": cfg["epochs"], "best_epoch": best_epoch, "val_ods": round(best_f1, 4),
        "threshold": test["threshold"],
        **{f"test_{k}": round(test[k], 4) for k in ("precision", "recall", "f1", "iou", "ods", "ois")},
        "train_minutes": round(minutes, 1),
    }
    append_csv(cfg["results_csv"], row)
    print("Test:", row)


if __name__ == "__main__":
    main()
