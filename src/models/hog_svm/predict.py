"""Inference with the frozen HOG features + SVM model (owner: R3).
Interface used by src/models/evaluate_test.py: load(frozen_dir) once, then predict(items).
Resolve item ids to files with models.data.items_frame (it keeps the test set sealed).
"""
import numpy as np


def load(frozen_dir):
    """Load weights and settings from runs/hog_svm/frozen/.

    TODO (R3): load model.joblib and config.yaml (image_size, hog) from frozen_dir.
    """
    raise NotImplementedError("R3: implement load")


def predict(items: list[str]) -> np.ndarray:
    """One score per item, in the given order; higher means more likely "Bị chặn".

    TODO (R3): extract HOG for the images and return decision_function.
    """
    raise NotImplementedError("R3: implement predict")
