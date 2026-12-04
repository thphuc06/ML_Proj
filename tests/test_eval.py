"""Tests of src/models/eval.py on synthetic data (no project data is read)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from models.eval import bootstrap_ci, choose_threshold, compute_metrics, paired_bootstrap_diff


def frame(seed=0, n=200, noise=0.4):
    rng = np.random.default_rng(seed)
    y = np.random.default_rng(1).integers(0, 2, n)  # same labels for every model
    score = y + rng.normal(0, noise, n)
    return pd.DataFrame({"item": [f"i{k}" for k in range(n)], "street_id": [f"s{k % 8}" for k in range(n)],
                         "label": y, "score": score, "pred": (score >= 0.5).astype(int)})


def test_compute_metrics_by_hand():
    # threshold 0.5: tn=2, fp=1, fn=1, tp=1
    m = compute_metrics([0, 0, 0, 1, 1], [0.1, 0.2, 0.9, 0.3, 0.8], 0.5)
    assert m["confusion_matrix"] == [[2, 1], [1, 1]]
    assert (m["n"], m["n_pos"]) == (5, 2)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["precision_1"] == m["recall_1"] == m["f1_1"] == pytest.approx(0.5)
    assert m["precision_0"] == m["recall_0"] == m["f1_0"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)
    # ranked by score the labels are 0 1 1 0 0: precision 1/2 at recall 1/2, then 2/3 at recall 1
    assert m["pr_auc"] == pytest.approx((1 / 2) * (1 / 2) + (1 / 2) * (2 / 3))


def test_score_equal_to_threshold_is_positive():
    assert compute_metrics([0, 1], [0.1, 0.5], 0.5)["accuracy"] == 1.0


def test_pr_auc_without_positives_is_nan():
    assert np.isnan(compute_metrics([0, 0], [0.1, 0.2], 0.5)["pr_auc"])


def test_choose_threshold_separable():
    y, score = [0, 0, 1, 1], [-3.0, -1.0, 2.0, 5.0]  # decision-function scores, not probabilities
    thr = choose_threshold(y, score)
    assert -1.0 < thr <= 2.0
    assert compute_metrics(y, score, thr)["macro_f1"] == 1.0


def test_choose_threshold_is_the_best_one():
    d = frame()
    thr = choose_threshold(d["label"], d["score"])
    best = compute_metrics(d["label"], d["score"], thr)["macro_f1"]
    assert all(compute_metrics(d["label"], d["score"], t)["macro_f1"] <= best + 1e-12 for t in d["score"])


def test_choose_threshold_constant_score():
    y, score = [0, 0, 0, 1], [0.3] * 4
    assert compute_metrics(y, score, choose_threshold(y, score))["confusion_matrix"] == [[3, 0], [1, 0]]


def test_bootstrap_ci_deterministic_and_contains_estimate():
    d = frame()
    a, b = bootstrap_ci(d, "macro_f1", n=200), bootstrap_ci(d, "macro_f1", n=200)
    assert a == b
    assert a["lo"] <= a["estimate"] <= a["hi"]
    assert a["estimate"] == compute_metrics(d["label"], d["score"], 0.5)["macro_f1"]
    assert a["n_valid"] == 200


def test_bootstrap_resamples_whole_streets():
    d = frame()
    sizes = d["street_id"].value_counts()

    def whole_streets(sample):
        assert (sample["street_id"].value_counts() % sizes.iloc[0] == 0).all()
        return len(sample)

    r = bootstrap_ci(d, whole_streets, n=50)
    assert r["lo"] == r["hi"] == len(d)  # all 8 streets have the same size


def test_one_street_gives_zero_width():
    d = frame().assign(street_id="only")
    r = bootstrap_ci(d, "accuracy", n=20)
    assert r["lo"] == r["hi"] == r["estimate"]


def test_paired_diff_of_identical_models_is_zero_even_when_shuffled():
    d = frame()
    r = paired_bootstrap_diff(d, d.sample(frac=1, random_state=3), "macro_f1", n=100)
    assert r["estimate"] == r["lo"] == r["hi"] == 0.0


def test_paired_diff_detects_the_better_model():
    r = paired_bootstrap_diff(frame(seed=2, noise=0.1), frame(seed=3, noise=1.0), "pr_auc", n=200)
    assert r["estimate"] > 0 and r["lo"] > 0


def test_paired_diff_rejects_different_items():
    d = frame()
    with pytest.raises(ValueError):
        paired_bootstrap_diff(d, d.iloc[1:], "accuracy", n=10)
