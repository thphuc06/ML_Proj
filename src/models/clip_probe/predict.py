"""Inference with the frozen CLIP embeddings + MLP head model (owner: R5).
Interface used by src/models/evaluate_test.py: load(frozen_dir) once, then predict(items).
Resolve item ids to files with models.data.items_frame (it keeps the test set sealed).
"""
import numpy as np


def load(frozen_dir):
    """Load weights and settings from runs/clip_probe/frozen/.

    TODO (R5): load the CLIP encoder named in config.yaml and head.pt from frozen_dir.
    """
    raise NotImplementedError("R5: implement load")


def predict(items: list[str]) -> np.ndarray:
    """One score per item, in the given order; higher means more likely "Bị chặn".

    TODO (R5): embed the images and return P(Bị chặn) from the head.
    """
    raise NotImplementedError("R5: implement predict")
