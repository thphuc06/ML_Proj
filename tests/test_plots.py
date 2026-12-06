"""Smoke tests of src/models/plots.py on synthetic data (no project data is read)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from models.plots import plot_confusion, plot_learning_curves, plot_pr


def texts(fig):
    return {t.get_text() for ax in fig.axes for t in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels()]}


@pytest.fixture
def history(tmp_path):
    h = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.9, 0.6, 0.5], "val_loss": [0.8, 0.7, 0.7],
                      "train_acc": [0.6, 0.7, 0.8], "val_acc": [0.6, 0.65, 0.7],
                      "train_macro_f1": [0.5, 0.6, 0.7], "val_macro_f1": [0.5, 0.55, 0.6], "lr": [1e-3] * 3})
    path = tmp_path / "history.csv"
    h.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("lang, label", [("vi", "Hàm mất mát"), ("en", "Loss")])
def test_learning_curves_language(history, tmp_path, lang, label):
    fig = plot_learning_curves(history, tmp_path / "lc.pdf", model="ResNet-18", lang=lang)
    assert (tmp_path / "lc.pdf").stat().st_size > 0
    assert label in texts(fig)


def test_learning_curves_by_train_size(tmp_path):
    # SVC: no loss column, x is the number of training images
    path = tmp_path / "size.csv"
    pd.DataFrame({"train_size": [250, 1250, 2509], "train_acc": [0.9, 0.85, 0.83], "val_acc": [0.7, 0.75, 0.78],
                  "train_macro_f1": [0.9, 0.8, 0.78], "val_macro_f1": [0.5, 0.55, 0.6]}).to_csv(path, index=False)
    fig = plot_learning_curves(path, tmp_path / "size.pdf", model="HOG + SVM", lang="en", x="train_size")
    assert len(fig.axes) == 2  # loss panel left out
    assert "Training images" in texts(fig)


def test_unknown_language(history, tmp_path):
    with pytest.raises(ValueError):
        plot_learning_curves(history, tmp_path / "x.pdf", lang="fr")


def test_confusion_and_pr_in_english(tmp_path):
    fig = plot_confusion([[200, 7], [10, 25]], tmp_path / "cm.pdf", model="HOG + SVM", lang="en")
    assert {"Passable", "Blocked", "Predicted"} <= texts(fig)
    y = np.array([0] * 20 + [1] * 5)
    score = np.linspace(0, 1, 25)
    fig = plot_pr({"CLIP + Logistic": (y, score), "Baseline": (y, score)}, tmp_path / "pr.pdf", lang="en")
    assert "Recall, blocked class" in texts(fig)
