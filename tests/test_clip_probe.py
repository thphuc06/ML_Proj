import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models import data
from models.clip_probe import predict
from models.clip_probe.model import build_head, file_md5
from models.clip_probe.train import CONFIG, load_config
from models.clip_probe.tune import trial_configs


def test_tuning_trials_are_seeded_unique_and_keep_defaults():
    base = load_config(CONFIG, head="mlp")
    first = list(trial_configs(base, 7))
    second = list(trial_configs(base, 7))
    assert first == second
    assert first[0] == base
    assert len({(x["lr"], x["weight_decay"], x["mlp"]["hidden"], x["mlp"]["dropout"]) for x in first}) == 7
    with pytest.raises(ValueError, match="at most 28"):
        list(trial_configs(base, 8))


def test_frozen_predict_preserves_item_order_and_checks_weights(tmp_path, monkeypatch):
    cfg = load_config(CONFIG, head="logistic")
    model = build_head(cfg, 2)
    model.load_state_dict({"weight": torch.tensor([[1.0, 0.0]]), "bias": torch.zeros(1)})
    weights = tmp_path / "head.pt"
    torch.save(model.state_dict(), weights)
    cfg["result"] = {"embedding_dim": 2, "weights_md5": file_md5(weights)}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setattr(predict, "_state", {})
    monkeypatch.setattr(predict, "load_encoder", lambda *_: (None, None))
    monkeypatch.setattr(data, "_read_split", lambda: pd.DataFrame({
        "item": ["0001", "0002", "sealed"], "file": ["a.jpg", "b.jpg", "s.jpg"],
        "split": ["val", "val", "test"],
    }))
    vectors = {"0001": [1.0, 0.0], "0002": [-2.0, 0.0]}
    monkeypatch.setattr(predict, "embed", lambda frame, *_: torch.tensor(
        [vectors[item] for item in frame["item"]], dtype=torch.float32).reshape(-1, 2))
    monkeypatch.delenv("TEST_UNSEALED", raising=False)

    predict.load(tmp_path)
    assert np.allclose(predict.predict(["0002", "0001", "0002"]), torch.sigmoid(torch.tensor([-2., 1., -2.])))
    assert predict.predict([]).shape == (0,)
    with pytest.raises(PermissionError, match="sealed"):
        predict.predict(["sealed"])
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="MD5"):
        predict.load(tmp_path)
