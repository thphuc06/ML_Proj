"""Inference with the frozen ResNet-18 fine-tuning model (owner: R4).
Interface used by src/models/evaluate_test.py: load(frozen_dir) once, then predict(items).
Item ids are resolved to files with models.data.items_frame, which keeps the test set sealed.
Preprocessing is the one used in training (models.cnn.model): resize the original crop, then ImageNet
normalisation; no augmentation.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models.cnn.model import build_model, file_md5, normalize, resize_transform
from models.data import CROPS, ImageDataset, items_frame

_state = {}


def load(frozen_dir):
    """Load model.pt and config.yaml (image_size, dropout) from runs/cnn/frozen/ or frozen_main/.
    Refuses weights whose md5 differs from the one recorded in config.yaml."""
    frozen_dir = Path(frozen_dir)
    cfg = yaml.safe_load((frozen_dir / "config.yaml").read_text(encoding="utf-8"))
    weights = frozen_dir / cfg.get("result", {}).get("weights", "model.pt")
    expected = cfg.get("result", {}).get("weights_md5")
    if expected and file_md5(weights) != expected:
        raise ValueError(f"{weights}: md5 differs from config.yaml; download the weights again")
    model = build_model(pretrained=None, dropout=cfg.get("dropout", 0.0))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _state.clear()
    _state.update(model=model.to(device).eval(), device=device, image_size=int(cfg["image_size"]))


@torch.no_grad()
def predict(items: list[str]) -> np.ndarray:
    """One score per item, in the given order; higher means more likely "Bị chặn" (P(Bị chặn) after sigmoid)."""
    if not _state:
        raise RuntimeError("call load(frozen_dir) first")
    frame = items_frame(items)  # raises PermissionError for test items while the test set is sealed
    loader = DataLoader(ImageDataset(frame, resize_transform(_state["image_size"]), root=CROPS),
                        batch_size=128, num_workers=0)
    model, device = _state["model"], _state["device"]
    probs = [torch.sigmoid(model(normalize(x.to(device))).float().squeeze(1)).cpu() for x, _, _ in loader]
    return torch.cat(probs).numpy().astype(float)
