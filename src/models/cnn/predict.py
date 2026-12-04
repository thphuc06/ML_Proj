"""Inference with the frozen ResNet-18 fine-tuning model (owner: R4).
Interface used by src/models/evaluate_test.py: load(frozen_dir) once, then predict(items).
Resolve item ids to files with models.data.items_frame (it keeps the test set sealed).
"""
import numpy as np


def load(frozen_dir):
    """Load weights and settings from runs/cnn/frozen/.

    TODO (R4): build resnet18, load model.pt and config.yaml (image_size) from frozen_dir.
    """
    raise NotImplementedError("R4: implement load")


def predict(items: list[str]) -> np.ndarray:
    """One score per item, in the given order; higher means more likely "Bị chặn".

    TODO (R4): run the network on the images and return P(Bị chặn).
    """
    raise NotImplementedError("R4: implement predict")
