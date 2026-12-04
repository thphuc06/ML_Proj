"""Report figures (vector PDF, Vietnamese axis labels). Functions return the matplotlib Figure and do not
depend on a pyplot backend, so they work in scripts and notebooks. Models keep one colour everywhere.
"""
import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score, precision_recall_curve

# Categorical colours checked for colour-blind separation; the baseline is a neutral grey reference.
MODEL_COLORS = {"HOG + SVM": "#2a78d6", "ResNet-18": "#eb6834", "CLIP + MLP": "#1baf7a", "Baseline": "#8a8a8a"}
MODEL_NAMES = {"hog_svm": "HOG + SVM", "cnn": "ResNet-18", "clip_probe": "CLIP + MLP", "baseline": "Baseline"}
CLASS_NAMES = ["Còn lối đi", "Bị chặn"]
RC = {"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}


def _save(fig, out_pdf):
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    return fig


def plot_learning_curves(history_csv, out_pdf, model=None):
    """Three panels (loss, accuracy, macro-F1) with train (dashed) and val (solid) together.
    model: a key of MODEL_COLORS."""
    h = pd.read_csv(history_csv)
    color = MODEL_COLORS.get(model, "#333333")
    panels = [("loss", "Hàm mất mát"), ("acc", "Độ chính xác"), ("macro_f1", "Macro-F1")]
    with mpl.rc_context(RC):
        fig = Figure(figsize=(9, 2.8), layout="constrained")
        for ax, (key, label) in zip(fig.subplots(1, 3), panels):
            marker = "o" if len(h) < 2 else None
            ax.plot(h["epoch"], h[f"train_{key}"], "--", color=color, alpha=0.6, marker=marker, label="train")
            ax.plot(h["epoch"], h[f"val_{key}"], "-", color=color, linewidth=2, marker=marker, label="val")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(label)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
        fig.axes[0].legend(frameon=False)
        return _save(fig, out_pdf)


def plot_confusion(cm, out_pdf, model=None):
    """cm as returned by compute_metrics: rows true class, columns predicted. Cells show count and row share."""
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
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thật")
        if model:
            ax.set_title(model)
        return _save(fig, out_pdf)


def plot_pr(curves, out_pdf):
    """curves: {model name in MODEL_COLORS: (y, score)}. "Baseline" is drawn as the positive share."""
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
        ax.set_xlabel("Độ phủ (recall), lớp Bị chặn")
        ax.set_ylabel("Độ chính xác (precision), lớp Bị chặn")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        return _save(fig, out_pdf)
