"""
CRACK500 dataset (cropped version, as listed in train.txt / val.txt / test.txt).

All images are read with PIL, which ignores EXIF orientation tags. The crops
carry no such tags, but using one library everywhere keeps image and mask
aligned even if full-size photos are added later.
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet statistics, because the encoder is pretrained on ImageNet.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_pairs(root, split):
    """Return a list of (image_path, mask_path) from <root>/<split>.txt."""
    root = Path(root)
    lines = (root / f"{split}.txt").read_text().split("\n")
    return [tuple(root / p for p in line.split()) for line in lines if line.strip()]


def load_pair(img_path, mask_path):
    image = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32)
    mask = (np.asarray(Image.open(mask_path).convert("L")) > 127).astype(np.float32)
    return image, mask


def augment(image, mask, crop_size):
    """Random crop, 90-degree rotation, flip and brightness/contrast jitter."""
    h, w = mask.shape
    top = random.randint(0, h - crop_size)
    left = random.randint(0, w - crop_size)
    image = image[top:top + crop_size, left:left + crop_size]
    mask = mask[top:top + crop_size, left:left + crop_size]

    k = random.randint(0, 3)  # cracks have no preferred direction
    image, mask = np.rot90(image, k), np.rot90(mask, k)
    if random.random() < 0.5:
        image, mask = image[:, ::-1], mask[:, ::-1]

    contrast = random.uniform(0.8, 1.2)
    brightness = random.uniform(-20, 20)
    image = np.clip(image * contrast + brightness, 0, 255)
    return image, mask


def pad_to_multiple(image, multiple=32):
    """U-Net needs sides divisible by 32: reflect-pad bottom/right."""
    h, w = image.shape[:2]
    ph, pw = -h % multiple, -w % multiple
    return np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect")


class Crack500(Dataset):
    """
    train=True : returns a random crop_size x crop_size augmented patch.
    train=False: returns the whole crop, padded to a multiple of 32, and the
                 unpadded mask. Crop the prediction to the mask's size.
    """

    def __init__(self, root, split, train=False, crop_size=320):
        self.pairs = read_pairs(root, split)
        self.train = train
        self.crop_size = crop_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        image, mask = load_pair(img_path, mask_path)
        if self.train:
            image, mask = augment(image, mask, self.crop_size)
        else:
            image = pad_to_multiple(image)

        image = (image / 255.0 - MEAN) / STD
        image = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask))[None]  # (1, H, W)
        return image, mask, img_path.stem
