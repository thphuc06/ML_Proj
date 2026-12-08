"""HOG (+ optional HSV histogram) features of the original crops (owner: R3). Shared by train.py and predict.py,
so training and prediction preprocess images the same way: resize the 640x640 crop to image_size x image_size
(bilinear, antialiased), grey level for HOG, no horizontal flip, no augmentation.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from skimage.feature import hog

from models.data import CROPS
from models.runlog import RUNS

CACHE = RUNS / "hog_svm" / "cache"  # .npy files are not tracked by git


def image_features(path, image_size, hog_cfg, hsv_bins=0):
    """1-D float32 feature vector of one image file."""
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    grey = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
    feats = [hog(grey, orientations=hog_cfg["orientations"],
                 pixels_per_cell=(hog_cfg["pixels_per_cell"],) * 2,
                 cells_per_block=(hog_cfg["cells_per_block"],) * 2,
                 block_norm="L2-Hys", feature_vector=True)]
    if hsv_bins:
        hsv = np.asarray(rgb.convert("HSV"))
        for c in range(3):
            h, _ = np.histogram(hsv[..., c], bins=hsv_bins, range=(0, 256))
            feats.append(h / h.sum())  # share of pixels per bin
    return np.concatenate(feats).astype(np.float32)


def features(files, cfg, root=CROPS, n_jobs=-1):
    """(N, D) float32 array for the files (relative to root), in order. cfg holds image_size, hog, hsv_bins."""
    rows = Parallel(n_jobs=n_jobs)(delayed(image_features)(Path(root) / f, cfg["image_size"], cfg["hog"],
                                                           cfg.get("hsv_bins", 0)) for f in files)
    return np.stack(rows)


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def cached_features(df, cfg):
    """features() of df["file"], cached on disk per feature setting and image list (train/val only)."""
    key = repr((cfg["image_size"], sorted(cfg["hog"].items()), cfg.get("hsv_bins", 0), list(df["file"])))
    path = CACHE / f"feat_{hashlib.md5(key.encode()).hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    x = features(df["file"], cfg)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, x)
    return x
