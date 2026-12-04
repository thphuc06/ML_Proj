"""Data access for every model: the frozen split table, the sealed test set and a torch Dataset.

The test split stays sealed: it can only be loaded when the environment variable TEST_UNSEALED=1 is set,
which happens once, for src/models/evaluate_test.py after all models are frozen.
No default transform flips images horizontally: every crop looks at the right-hand side of the vehicle.
"""
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from common import DATA

SPLIT_CSV = DATA / "splits" / "split_v1.csv"
CROPS = DATA / "crops"  # the `file` column is relative to this directory
RESIZED = (224, 384)  # optional pre-resized copies data/crops_<size>/ with the same relative paths
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def unsealed():
    return os.environ.get("TEST_UNSEALED") == "1"


def _read_split():
    return pd.read_csv(SPLIT_CSV, encoding="utf-8-sig", dtype={"item": str, "file": str, "street_id": str})


def load_split(split, subset="all"):
    """Rows of one split. subset="main" keeps only is_main images (main set and pilot, no train_extra)."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {split!r}")
    if subset not in ("all", "main"):
        raise ValueError(f"unknown subset: {subset!r}")
    if split == "test" and not unsealed():
        raise PermissionError("the test split is sealed; set TEST_UNSEALED=1 only for the final evaluation")
    df = _read_split()
    df = df[df["split"] == split]
    if subset == "main":
        df = df[df["is_main"]]
    return df.reset_index(drop=True)


def items_frame(items):
    """item, file and split for the given items, in the given order, without labels (used by predict.py).
    Test items are refused while the test set is sealed."""
    df = _read_split().set_index("item")
    missing = [i for i in items if i not in df.index]
    if missing:
        raise KeyError(f"items not in the split table: {missing[:5]}")
    out = df.loc[list(items), ["file", "split"]].rename_axis("item").reset_index()
    if (out["split"] == "test").any() and not unsealed():
        raise PermissionError("the test split is sealed; set TEST_UNSEALED=1 only for the final evaluation")
    return out


def split_md5():
    return hashlib.md5(SPLIT_CSV.read_bytes()).hexdigest()


def image_root(image_size=None):
    """Smallest pre-resized copy that is at least image_size and exists, else the original crops."""
    if image_size:
        for size in RESIZED:
            root = DATA / f"crops_{size}"
            if size >= image_size and root.is_dir():
                return root
    return CROPS


def default_transform(image_size, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Resize and normalise, no augmentation. Models add their own augmentation, never a horizontal flip."""
    return v2.Compose([v2.ToImage(), v2.Resize((image_size, image_size), antialias=True),
                       v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])


class ImageDataset(Dataset):
    """Yields (tensor, label, item). label is -1 when the frame has no label column."""

    def __init__(self, df, transform=None, root=CROPS):
        self.items = df["item"].tolist()
        self.files = df["file"].tolist()
        self.labels = df["label"].astype(int).tolist() if "label" in df else [-1] * len(df)
        self.transform = transform or v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
        self.root = Path(root)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.root / self.files[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, self.labels[i], self.items[i]
