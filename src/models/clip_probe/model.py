"""Frozen CLIP image embeddings and the two trainable binary classifier heads."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from common import DATA, ROOT
from models.data import CROPS, ImageDataset, load_split, split_md5


def build_head(cfg, embedding_dim):
    if cfg["head"] == "logistic":
        return nn.Linear(embedding_dim, 1)
    if cfg["head"] == "mlp":
        hidden = cfg["mlp"]["hidden"]
        return nn.Sequential(nn.Linear(embedding_dim, hidden), nn.ReLU(),
                             nn.Dropout(cfg["mlp"]["dropout"]), nn.Linear(hidden, 1))
    raise ValueError(f"unknown CLIP head: {cfg['head']!r}")


def file_md5(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def load_encoder(cfg, device):
    checkpoint = cfg["clip_model"]
    revision = cfg["clip_revision"]
    processor = CLIPImageProcessor.from_pretrained(checkpoint, revision=revision)
    encoder = CLIPVisionModelWithProjection.from_pretrained(checkpoint, revision=revision)
    if cfg["image_size"] != encoder.config.image_size:
        raise ValueError("image_size must match the pinned CLIP checkpoint")
    return encoder.requires_grad_(False).to(device).eval(), processor


@torch.inference_mode()
def embed(frame, cfg, encoder, processor, device):
    def preprocess(image):
        return processor(images=image, return_tensors="pt").pixel_values[0]

    if frame.empty:
        return torch.empty((0, encoder.config.projection_dim), dtype=torch.float32)
    loader = DataLoader(ImageDataset(frame, preprocess, root=CROPS),
                        batch_size=cfg["embedding_batch_size"], shuffle=False)
    embeddings = []
    for pixels, _, _ in loader:
        vectors = encoder(pixel_values=pixels.to(device)).image_embeds.float()
        embeddings.append(F.normalize(vectors, dim=-1).cpu())
    return torch.cat(embeddings)


def trainval_embeddings(cfg, device):
    """Cache train/val only, in restartable shards, keyed to the frozen input and preprocessing."""
    frame = pd.concat([load_split("train"), load_split("val")], ignore_index=True)
    cache_inputs = (split_md5(), file_md5(DATA / "splits" / "crops_v1_md5.csv"),
                    cfg["clip_model"], cfg["clip_revision"], cfg["image_size"], "clip-rgb-l2-v1")
    cache_key = hashlib.sha256(repr(cache_inputs).encode()).hexdigest()[:20]
    cache = ROOT / "tmp" / "clip_probe" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    encoder = processor = None
    shards = []
    for start in range(0, len(frame), 64):
        part = frame.iloc[start:start + 64]
        path = cache / f"{start:05d}.npz"
        items = part["item"].to_numpy(dtype=str)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["items"], items):
                    raise ValueError(f"cached item IDs differ from the frozen split: {path}")
                vectors = saved["vectors"]
        else:
            if encoder is None:
                encoder, processor = load_encoder(cfg, device)
                print(f"Encoding {len(frame)} train/val crops with {cfg['clip_model']} on {device}", flush=True)
            vectors = embed(part, cfg, encoder, processor, device).numpy()
            with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as tmp:
                np.savez(tmp, items=items, vectors=vectors)
            Path(tmp.name).replace(path)
            print(f"Embeddings {start + len(part)}/{len(frame)}", flush=True)
        if vectors.ndim != 2 or len(vectors) != len(part) or not np.isfinite(vectors).all():
            raise ValueError(f"invalid embedding array: {path}")
        shards.append(vectors)
    return frame.set_index("item").index, torch.from_numpy(np.concatenate(shards))
