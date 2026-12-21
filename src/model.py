"""Segmentation models from segmentation_models_pytorch (smp)."""
import sys

import segmentation_models_pytorch as smp
import torch

# AMD GPUs on Windows (ROCm 7.2.1): MIOpen fails to compile its batch-norm
# kernels ("'type_traits' file not found"). Using PyTorch's own GPU kernels
# instead avoids this; with mixed precision they are fast enough.
if torch.version.hip and sys.platform == "win32":
    torch.backends.cudnn.enabled = False

ARCHITECTURES = {
    "unet": smp.Unet,
    "unetplusplus": smp.UnetPlusPlus,
    "fpn": smp.FPN,
    "deeplabv3plus": smp.DeepLabV3Plus,
}


def build_model(cfg):
    """One output channel: the logit of 'this pixel is a crack'."""
    return ARCHITECTURES[cfg["arch"]](
        encoder_name=cfg["encoder"],            # e.g. resnet34, efficientnet-b0
        encoder_weights=cfg["encoder_weights"],  # "imagenet" or None (from scratch)
        in_channels=3,
        classes=1,
    )
