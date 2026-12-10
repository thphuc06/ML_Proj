"""Load a frozen CLIP classifier and return one P(Bị chặn) per item, in input order."""

from pathlib import Path

import numpy as np
import torch
import yaml

from models.clip_probe.model import build_head, embed, file_md5, load_encoder
from models.data import items_frame

_state = {}


def load(frozen_dir):
    path = Path(frozen_dir)
    cfg = yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8"))
    weights = path / "head.pt"
    if file_md5(weights) != cfg["result"]["weights_md5"]:
        raise ValueError(f"{weights}: MD5 differs from the frozen config")
    torch.set_num_threads(cfg["cpu_threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = (cfg["clip_model"], cfg["clip_revision"], cfg["image_size"], device)
    if _state.get("encoder_key") == key:
        encoder, processor = _state["encoder"], _state["processor"]
    else:
        encoder, processor = load_encoder(cfg, device)
    head = build_head(cfg, cfg["result"]["embedding_dim"])
    head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    _state.update(cfg=cfg, device=device, encoder_key=key, encoder=encoder, processor=processor,
                  head=head.to(device).eval())


@torch.inference_mode()
def predict(items: list[str]) -> np.ndarray:
    if not _state:
        raise RuntimeError("call load(frozen_dir) first")
    frame = items_frame(items)  # shared lookup enforces the test seal
    device = _state["device"]
    vectors = embed(frame, _state["cfg"], _state["encoder"], _state["processor"], device)
    return _state["head"](vectors.to(device)).squeeze(1).sigmoid().cpu().numpy().astype(float)
