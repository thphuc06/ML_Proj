"""Inference with the frozen HOG features + SVM model (owner: R3).
Interface used by src/models/evaluate_test.py: load(frozen_dir) once, then predict(items).
Item ids are resolved to files with models.data.items_frame, which keeps the test set sealed. Preprocessing is
features.image_features with the settings of the frozen config.yaml, as in training.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import joblib
import numpy as np
import yaml

from models.data import CROPS, items_frame
from models.hog_svm.features import features, file_md5

_state = {}


def load(frozen_dir):
    """Load model.joblib and config.yaml from runs/hog_svm/frozen/ or frozen_main/.
    Refuses weights whose md5 differs from the one recorded in config.yaml."""
    frozen_dir = Path(frozen_dir)
    cfg = yaml.safe_load((frozen_dir / "config.yaml").read_text(encoding="utf-8"))
    weights = frozen_dir / cfg["result"]["weights"]
    if file_md5(weights) != cfg["result"]["weights_md5"]:
        raise ValueError(f"{weights}: md5 differs from config.yaml; download the weights again")
    _state.clear()
    _state.update(model=joblib.load(weights), cfg=cfg)


def predict(items: list[str]) -> np.ndarray:
    """One score per item, in the given order; higher means more likely "Bị chặn" (SVM decision_function)."""
    if not _state:
        raise RuntimeError("call load(frozen_dir) first")
    frame = items_frame(items)  # raises PermissionError for test items while the test set is sealed
    x = features(frame["file"], _state["cfg"], root=CROPS)
    return _state["model"].decision_function(x).astype(float)
