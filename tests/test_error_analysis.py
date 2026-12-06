"""Tests of src/models/error_analysis.py on the real val split with made-up predictions, in a temporary runs/
directory. Needs the val crops in data/crops (crops_v1_trainval.zip). The test set is never read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from models import error_analysis, runlog
from models.data import CROPS, load_split

MODELS = ["hog_svm", "cnn", "clip_probe"]
val = load_split("val")
pytestmark = pytest.mark.skipif(not all((CROPS / f).is_file() for f in val["file"]),
                                reason="val crops missing: unzip crops_v1_trainval.zip into data/crops")


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS", tmp_path)
    rng = np.random.default_rng(0)
    for k, model in enumerate(MODELS):
        d = tmp_path / model / "frozen"
        d.mkdir(parents=True)
        score = val["label"].to_numpy() * 0.3 + rng.uniform(0, 1, len(val))
        p = val[["item", "street_id", "label"]].assign(score=score, pred=(score >= 0.75 + 0.05 * k).astype(int))
        p.sample(frac=1, random_state=k).to_csv(d / "preds_val.csv", index=False, encoding="utf-8-sig")
    (tmp_path / "baseline" / "frozen").mkdir(parents=True)  # left out even if it had predictions
    return tmp_path


def test_val_analysis(runs):
    out = error_analysis.main(["--split", "val", "--sheet-size", "6"])
    items = pd.read_csv(out / "items.csv", encoding="utf-8-sig", dtype={"item": str})
    assert len(items) == len(val)
    wrong = {m: int(items[f"wrong_{m}"].sum()) for m in MODELS}

    by_count = pd.read_csv(out / "by_count.csv")
    assert by_count["images"].sum() == len(val)
    assert (by_count["n_wrong"] * by_count["images"]).sum() == sum(wrong.values())

    street = pd.read_csv(out / "by_street.csv")
    bright = pd.read_csv(out / "by_brightness.csv")
    for m in MODELS:
        for table in (street, bright):
            assert table[f"fp_{m}"].sum() + table[f"fn_{m}"].sum() == wrong[m]
    assert bright["images"].sum() == len(val) and len(bright) == 4
    assert items["brightness"].between(0, 255).all()

    obstacle = pd.read_csv(out / "by_obstacle.csv", encoding="utf-8-sig")
    assert obstacle["blocked"].sum() >= int(val["label"].sum())  # an image can carry several tags
    assert set(obstacle["obstacle_en"]) <= set(error_analysis.OBSTACLE_EN.values())

    for sheet in ("sheet_fn.jpg", "sheet_fp.jpg"):
        assert (out / sheet).stat().st_size > 0
    assert (out / "summary.md").read_text(encoding="utf-8").count("## ") == 5


def test_variant_without_predictions(runs):
    with pytest.raises(SystemExit, match="No predictions"):
        error_analysis.main(["--split", "val", "--variant", "main"])


def test_test_split_stays_sealed(runs, monkeypatch):
    monkeypatch.delenv("TEST_UNSEALED", raising=False)
    with pytest.raises(SystemExit, match="sealed"):
        error_analysis.main(["--split", "test"])


def test_rejects_incomplete_predictions(runs):
    p = runs / "cnn" / "frozen" / "preds_val.csv"
    pd.read_csv(p, encoding="utf-8-sig", dtype={"item": str}).iloc[1:].to_csv(p, index=False, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="cnn"):
        error_analysis.main(["--split", "val"])
