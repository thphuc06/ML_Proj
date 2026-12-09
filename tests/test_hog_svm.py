"""Tests of the HOG + SVM code (src/models/hog_svm) on synthetic images; no project image and no test data is read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest
from PIL import Image

from models.hog_svm import predict, tune
from models.hog_svm.features import features, image_features
from models.hog_svm.train import class_weights, fit_sgd, set_key, summarise

HOG = {"orientations": 9, "pixels_per_cell": 16, "cells_per_block": 2}


def write_image(path, seed=0, size=640):
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)).save(path)


def test_feature_length_and_determinism(tmp_path):
    write_image(tmp_path / "a.png")
    for size, cells in ((128, 8), (256, 16)):
        hog_len = (cells - 1) ** 2 * 2 * 2 * 9
        x = image_features(tmp_path / "a.png", size, HOG)
        assert x.shape == (hog_len,) and x.dtype == np.float32
        assert image_features(tmp_path / "a.png", size, HOG, hsv_bins=16).shape == (hog_len + 48,)
    cfg = {"image_size": 128, "hog": HOG, "hsv_bins": 16}
    a = features(["a.png"], cfg, root=tmp_path, n_jobs=1)
    assert np.array_equal(a, features(["a.png"], cfg, root=tmp_path, n_jobs=1))


def test_features_differ_from_flipped_image(tmp_path):
    # the pipeline must not be flip-invariant by accident: a mirrored crop gives other HOG features
    write_image(tmp_path / "a.png")
    with Image.open(tmp_path / "a.png") as img:
        img.transpose(Image.FLIP_LEFT_RIGHT).save(tmp_path / "b.png")
    assert not np.allclose(image_features(tmp_path / "a.png", 128, HOG), image_features(tmp_path / "b.png", 128, HOG))


def test_class_weights_and_hinge_summary():
    y = np.array([0, 0, 0, 1])
    cw = class_weights(y, "balanced")
    assert cw[0] == pytest.approx(4 / 6) and cw[1] == pytest.approx(2.0)
    loss, acc, f1 = summarise(np.array([-2.0, -2.0, -2.0, 2.0]), y, cw)
    assert loss == 0.0 and acc == 1.0 and f1 == 1.0
    with pytest.raises(ValueError):
        class_weights(y, "auto")


def test_set_key_nested_and_unknown():
    cfg = {"rbf": {"C": 1.0}, "class_weight": "balanced"}
    set_key(cfg, "rbf.C", "10")
    set_key(cfg, "class_weight", "null")
    assert cfg == {"rbf": {"C": 10}, "class_weight": None}
    with pytest.raises(KeyError):
        set_key(cfg, "rbf.gama", "1")


def test_grid_within_team_limit():
    g = tune.grid()
    assert len(g) <= tune.MAX_TRIALS == 30
    assert len({tuple(s) for s in g}) == len(g)


def test_predict_needs_load():
    predict._state.clear()
    with pytest.raises(RuntimeError):
        predict.predict(["x"])


def test_fit_sgd_selects_min_val_loss_and_logs_lr():
    rng = np.random.default_rng(7)
    x_tr = np.vstack([rng.normal(-1.0, 1.0, (40, 6)), rng.normal(1.0, 1.0, (20, 6))])
    y_tr = np.array([0] * 40 + [1] * 20)
    x_va = np.vstack([rng.normal(-1.0, 1.0, (20, 6)), rng.normal(1.0, 1.0, (10, 6))])
    y_va = np.array([0] * 20 + [1] * 10)
    cfg = {
        "seed": 42,
        "class_weight": "balanced",
        "sgd": {"alpha": 0.01, "epochs": 8, "learning_rate": "invscaling", "eta0": 0.01, "power_t": 0.25},
    }
    history = []
    model, result = fit_sgd(cfg, x_tr, y_tr, x_va, y_va, history)
    assert len(history) == 8
    val_losses = [row["val_loss"] for row in history]
    expected_epoch = int(np.argmin(val_losses)) + 1
    assert result["best_epoch"] == expected_epoch
    assert result["best_val_loss"] == pytest.approx(min(val_losses), abs=1e-6)
    lrs = [row["lr"] for row in history]
    assert all(lr is not None and lr > 0 for lr in lrs)
    assert lrs == sorted(lrs, reverse=True) and lrs[0] > lrs[-1]
    assert model.decision_function(x_va).shape == (30,)
