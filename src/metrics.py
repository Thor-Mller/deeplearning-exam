"""
Pixel-level metrics for the crack class, accumulated over a whole dataset.

For every image we count true/false positives and false negatives at a grid of
thresholds. From these counts we get:
  - precision, recall, F1 (= Dice) and IoU at one chosen threshold
  - ODS: best F1 when ONE threshold is used for the whole dataset
  - OIS: mean over images of the best F1 for each image's own threshold

Note: many crack papers compute ODS/OIS with a small distance tolerance
(a predicted crack pixel within ~2 px of the ground truth counts as correct).
These metrics are strict (0 px tolerance), so they will be lower than
tolerance-based numbers. Say so when comparing with published results.
"""
import torch

THRESHOLDS = torch.linspace(0.05, 0.95, 19)


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    # An image with no crack and no predicted crack is a perfect prediction.
    return torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.ones_like(tp))


class CrackMetrics:
    def __init__(self, thresholds=THRESHOLDS):
        self.thresholds = thresholds
        self.tp = torch.zeros(len(thresholds), dtype=torch.float64)
        self.fp = torch.zeros_like(self.tp)
        self.fn = torch.zeros_like(self.tp)
        self.best_f1_per_image = []

    @torch.no_grad()
    def update(self, prob, target):
        """prob: (H, W) crack probabilities. target: (H, W) with values 0/1."""
        t = self.thresholds.to(prob.device).view(-1, 1, 1)
        pred = prob.unsqueeze(0) >= t            # (T, H, W)
        gt = target.bool().unsqueeze(0)
        tp = (pred & gt).sum((1, 2)).double().cpu()
        fp = (pred & ~gt).sum((1, 2)).double().cpu()
        fn = (~pred & gt).sum((1, 2)).double().cpu()
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.best_f1_per_image.append(f1_from_counts(tp, fp, fn).max().item())

    def compute(self, threshold=0.5):
        i = int(torch.argmin((self.thresholds - threshold).abs()))
        tp, fp, fn = self.tp[i], self.fp[i], self.fn[i]
        f1_all = f1_from_counts(self.tp, self.fp, self.fn)
        best = int(torch.argmax(f1_all))
        return {
            "threshold": round(self.thresholds[i].item(), 2),
            "precision": (tp / (tp + fp)).item() if tp + fp > 0 else 0.0,
            "recall": (tp / (tp + fn)).item() if tp + fn > 0 else 0.0,
            "f1": f1_all[i].item(),
            "iou": (tp / (tp + fp + fn)).item() if tp + fp + fn > 0 else 0.0,
            "ods": f1_all[best].item(),
            "ods_threshold": round(self.thresholds[best].item(), 2),
            "ois": sum(self.best_f1_per_image) / len(self.best_f1_per_image),
        }
