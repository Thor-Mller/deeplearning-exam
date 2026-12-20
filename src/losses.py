"""
Loss functions. All take raw logits and a {0,1} target of shape (B, 1, H, W).

Only ~6% of CRACK500 pixels are cracks, so plain BCE is dominated by easy
background pixels. Dice and focal loss are two common ways to counter that.
"""
import torch
import torch.nn.functional as F


def bce_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)


def dice_loss(logits, target, eps=1.0):
    """1 - Dice, computed over the whole batch (stable when a patch has no crack)."""
    prob = torch.sigmoid(logits)
    intersection = (prob * target).sum()
    return 1 - (2 * intersection + eps) / (prob.sum() + target.sum() + eps)


def bce_dice_loss(logits, target):
    return bce_loss(logits, target) + dice_loss(logits, target)


def focal_loss(logits, target, gamma=2.0):
    """BCE where well-classified pixels are down-weighted by (1 - p_t)^gamma."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.exp(-bce)  # probability assigned to the true class
    return ((1 - p_t) ** gamma * bce).mean()


LOSSES = {
    "bce": bce_loss,
    "dice": dice_loss,
    "bce_dice": bce_dice_loss,
    "focal": focal_loss,
}


def get_loss(name):
    return LOSSES[name]
