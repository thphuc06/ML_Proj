"""Report figures (vector PDF). Functions return the matplotlib Figure and do not depend on a pyplot backend,
so they work in scripts and notebooks. Models keep one colour everywhere.

Every function takes lang="vi" (default) or lang="en". The English report is the submitted edition, so figures
for the report are drawn with lang="en"; the Vietnamese edition uses the same call with lang="vi".
"""
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score, precision_recall_curve

# Categorical colours checked for colour-blind separation; the baseline is a neutral grey reference.
# Both CLIP heads share one colour: the report shows only the head chosen on val.
MODEL_COLORS = {"HOG + SVM": "#2a78d6", "ResNet-18": "#eb6834", "CLIP + MLP": "#1baf7a",
                "CLIP + Logistic": "#1baf7a", "Baseline": "#8a8a8a"}
MODEL_NAMES = {"hog_svm": "HOG + SVM", "cnn": "ResNet-18", "clip_probe": "CLIP + MLP", "baseline": "Baseline"}
RC = {"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}

TEXT = {
    "vi": {"loss": "Hàm mất mát", "acc": "Độ chính xác", "macro_f1": "Macro-F1",
           "epoch": "Epoch", "train_size": "Số ảnh train",
           "classes": ["Còn lối đi", "Bị chặn"], "pred": "Dự đoán", "true": "Nhãn thật",
           "recall": "Độ phủ (recall), lớp Bị chặn", "precision": "Độ chính xác (precision), lớp Bị chặn"},
    "en": {"loss": "Loss", "acc": "Accuracy", "macro_f1": "Macro-F1",
           "epoch": "Epoch", "train_size": "Training images",
           "classes": ["Passable", "Blocked"], "pred": "Predicted", "true": "True label",
           "recall": "Recall, blocked class", "precision": "Precision, blocked class"},
}
CLASS_NAMES = TEXT["vi"]["classes"]  # kept for existing imports


def _text(lang):
    if lang not in TEXT:
        raise ValueError(f"lang must be one of {sorted(TEXT)}, not {lang!r}")
    return TEXT[lang]


def _save(fig, out_pdf):
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    return fig


def plot_learning_curves(history_csv, out_pdf, model=None, lang="vi", x="epoch"):
    """Three panels (loss, accuracy, macro-F1) with train (dashed) and val (solid) together.
    model: a key of MODEL_COLORS. x: the column on the horizontal axis, "epoch" (history.csv) or
    "train_size" (learning curve against the number of training images, e.g. for an SVC without epochs).
    A metric whose train and val columns are both missing or empty is left out."""
    t = _text(lang)
    h = pd.read_csv(history_csv)
    if x not in h:
        raise ValueError(f"{history_csv} has no column {x!r}")
    color = MODEL_COLORS.get(model, "#333333")
    panels = [key for key in ("loss", "acc", "macro_f1")
              if any(c in h and h[c].notna().any() for c in (f"train_{key}", f"val_{key}"))]
    if not panels:
        raise ValueError(f"{history_csv} has no train_/val_ loss, acc or macro_f1 values")
    with mpl.rc_context(RC):
        fig = Figure(figsize=(3 * len(panels), 2.8), layout="constrained")
        axes = np.atleast_1d(fig.subplots(1, len(panels)))
        for ax, key in zip(axes, panels):
            marker = "o" if len(h) < 2 else None
            for split, style, width, alpha in (("train", "--", 1, 0.6), ("val", "-", 2, 1)):
                col = f"{split}_{key}"
                if col in h:
                    ax.plot(h[x], h[col], style, color=color, linewidth=width, alpha=alpha, marker=marker,
                            label=split)
            ax.set_xlabel(t.get(x, x))
            ax.set_ylabel(t[key])
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
        axes[0].legend(frameon=False)
        return _save(fig, out_pdf)


def plot_confusion(cm, out_pdf, model=None, lang="vi"):
    """cm as returned by compute_metrics: rows true class, columns predicted. Cells show count and row share."""
    t = _text(lang)
    cm = np.asarray(cm)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    with mpl.rc_context(RC):
        fig = Figure(figsize=(3.4, 3.0), layout="constrained")
        ax = fig.subplots()
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                        color="white" if share[i, j] > 0.5 else "black")
        ax.set_xticks([0, 1], t["classes"])
        ax.set_yticks([0, 1], t["classes"])
        ax.set_xlabel(t["pred"])
        ax.set_ylabel(t["true"])
        if model:
            ax.set_title(model)
        return _save(fig, out_pdf)


def plot_pr(curves, out_pdf, lang="vi"):
    """curves: {model name in MODEL_COLORS: (y, score)}. "Baseline" is drawn as the positive share."""
    t = _text(lang)
    with mpl.rc_context(RC):
        fig = Figure(figsize=(4.6, 3.6), layout="constrained")
        ax = fig.subplots()
        for name, (y, score) in curves.items():
            color = MODEL_COLORS[name]
            if name == "Baseline":
                ax.axhline(np.mean(y), color=color, linestyle=":", label=f"{name} (AP = {np.mean(y):.3f})")
                continue
            precision, recall, _ = precision_recall_curve(y, score)
            ax.step(recall, precision, where="post", color=color, linewidth=2,
                    label=f"{name} (AP = {average_precision_score(y, score):.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(t["recall"])
        ax.set_ylabel(t["precision"])
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        return _save(fig, out_pdf)
