"""ResNet-18 with a one-logit head and its preprocessing, shared by train.py and predict.py (owner: R4).

Preprocessing is split in two so that training and prediction run the same operations:
  1. resize_transform: decode the 640x640 crop and resize it to image_size (uint8, on the CPU);
  2. normalize: scale to [0, 1] and apply the ImageNet mean/std (on the model's device).
Training caches the output of step 1 once per image; predict.py runs step 1 on the original crops each time.
Augmentation (train only) goes between the two steps and never flips images horizontally: every crop looks
at the right-hand side of the vehicle.
"""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from models.data import IMAGENET_MEAN, IMAGENET_STD

# Stages of torchvision's ResNet-18 in forward order; freeze_until=<stage> freezes it and every stage before it.
STAGES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]

# Train-only augmentation levels. No horizontal flip in any of them.
AUGMENTATIONS = {
    "none": {},
    "light": {"brightness": 0.2, "contrast": 0.2},
    "medium": {"brightness": 0.3, "contrast": 0.3, "saturation": 0.2, "crop_scale_min": 0.8, "rotation": 5},
}


def build_model(pretrained="IMAGENET1K_V1", dropout=0.0):
    """ResNet-18 whose 1000-class layer is replaced by Dropout + Linear(512, 1). pretrained=None: random init
    (predict.py then loads the fine-tuned weights)."""
    model = resnet18(weights=ResNet18_Weights[pretrained] if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(float(dropout or 0)), nn.Linear(model.fc.in_features, 1))
    return model


def freeze(model, freeze_until):
    """Stop gradients for every stage up to and including freeze_until; return the frozen modules
    (train.py keeps them in eval mode so that their batch-norm statistics stay at the ImageNet values)."""
    if not freeze_until:
        return []
    if freeze_until not in STAGES:
        raise ValueError(f"freeze_until must be empty or one of {STAGES}, not {freeze_until!r}")
    modules = [getattr(model, name) for name in STAGES[: STAGES.index(freeze_until) + 1]]
    for m in modules:
        for p in m.parameters():
            p.requires_grad_(False)
    return modules


def count_parameters(model):
    """(total, trainable) number of parameters."""
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def resize_transform(image_size):
    """PIL crop -> uint8 tensor (3, image_size, image_size)."""
    return v2.Compose([v2.ToImage(), v2.Resize((image_size, image_size), antialias=True)])


_NORMALIZE = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def normalize(batch):
    """uint8 batch (N, 3, H, W) -> float batch with the ImageNet mean/std, on the batch's device."""
    return _NORMALIZE(batch)


def augmenter(level, image_size):
    """Per-image train augmentation on a uint8 tensor of side image_size (None for "none").
    Never a horizontal flip."""
    if level not in AUGMENTATIONS:
        raise ValueError(f"augmentation must be one of {sorted(AUGMENTATIONS)}, not {level!r}")
    a = AUGMENTATIONS[level]
    ops = []
    if a.get("crop_scale_min", 1.0) < 1.0:
        ops.append(v2.RandomResizedCrop((image_size, image_size), scale=(a["crop_scale_min"], 1.0),
                                        ratio=(0.9, 1.1), antialias=True))
    if a.get("rotation"):
        ops.append(v2.RandomRotation(a["rotation"]))
    jitter = {k: a[k] for k in ("brightness", "contrast", "saturation") if a.get(k)}
    if jitter:
        ops.append(v2.ColorJitter(**jitter))
    return v2.Compose(ops) if ops else None


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()
