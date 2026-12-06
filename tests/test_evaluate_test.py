"""Tests of how src/models/evaluate_test.py finds and checks frozen runs. Uses a temporary runs/ directory;
the test set is never read."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import yaml

from models import evaluate_test, runlog
from models.data import split_md5


def freeze(runs, model, name, **config):
    d = runs / model / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"split_md5": split_md5(), **config}), encoding="utf-8")
    return d


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS", tmp_path)
    return tmp_path


def test_finds_both_variants(runs):
    a = freeze(runs, "cnn", "frozen", subset="all")
    m = freeze(runs, "cnn", "frozen_main", subset="main")
    b = freeze(runs, "baseline", "frozen", subset="all")
    (runs / "cnn" / "20261207-1200").mkdir()  # an ordinary run is not picked up
    assert set(evaluate_test.frozen_dirs()) == {a, m, b}


def test_checks_pass_for_matching_config(runs):
    for d in (freeze(runs, "hog_svm", "frozen", subset="all"), freeze(runs, "hog_svm", "frozen_main", subset="main")):
        evaluate_test.check_frozen(d)


def test_rejects_wrong_variant(runs):
    d = freeze(runs, "clip_probe", "frozen_main", subset="all")
    with pytest.raises(SystemExit, match="expected 'main'"):
        evaluate_test.check_frozen(d)


def test_rejects_other_split(runs):
    d = runs / "cnn" / "frozen"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"split_md5": "0" * 32, "subset": "all"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different split"):
        evaluate_test.check_frozen(d)


def test_refuses_without_unsealing(runs, monkeypatch):
    monkeypatch.delenv("TEST_UNSEALED", raising=False)
    freeze(runs, "cnn", "frozen", subset="all")
    with pytest.raises(SystemExit, match="sealed"):
        evaluate_test.main()
