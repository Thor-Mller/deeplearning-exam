"""Segmentation models from segmentation_models_pytorch (smp)."""
import segmentation_models_pytorch as smp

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
