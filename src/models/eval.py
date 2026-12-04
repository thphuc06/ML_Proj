"""Metrics shared by all models. Label 1 = "Bị chặn" (positive), a higher score leans towards 1,
pred = score >= threshold.

Images of one street are not independent, so confidence intervals resample whole streets (cluster
bootstrap). With only a few streets in val and test these intervals are coarse.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)


def _metrics(y, pred, score):
    y, pred, score = np.asarray(y, int), np.asarray(pred, int), np.asarray(score, float)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    n_pos = int(y.sum())
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision_0": float(p[0]), "recall_0": float(r[0]), "f1_0": float(f[0]),
            "precision_1": float(p[1]), "recall_1": float(r[1]), "f1_1": float(f[1]),
            "macro_f1": float(f.mean()),
            "pr_auc": float(average_precision_score(y, score)) if n_pos else float("nan"),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),  # rows true, columns predicted
            "n": len(y), "n_pos": n_pos}


def compute_metrics(y, score, thr):
    """Accuracy, precision/recall/F1 per class, macro-F1, PR-AUC (average precision), confusion matrix, counts."""
    score = np.asarray(score, float)
    return _metrics(y, score >= thr, score)


def choose_threshold(y, score):
    """Threshold with the highest macro-F1 (ties: the lowest one). Candidates are the midpoints between
    neighbouring distinct scores, plus "everything is 1" and "everything is 0". Use on val only."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    values = np.unique(score)
    mids = (values[:-1] + values[1:]) / 2
    mids = np.where(mids > values[:-1], mids, values[1:])  # neighbouring floats: midpoint can round down
    candidates = np.concatenate([values[:1], mids, [np.nextafter(values[-1], np.inf)]])
    f1 = [precision_recall_fscore_support(y, score >= t, labels=[0, 1], average="macro", zero_division=0)[2]
          for t in candidates]
    return float(candidates[int(np.argmax(f1))])


def _metric_value(df, metric):
    """metric is a key of compute_metrics (computed from columns label, pred, score) or a function of df."""
    if callable(metric):
        return float(metric(df))
    return float(_metrics(df["label"], df["pred"], df["score"])[metric])


def _resamples(groups, n, seed):
    """n bootstrap samples of the clusters, each given as an array of row positions."""
    groups = np.asarray(groups)
    rows = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])


def _interval(estimate, samples, alpha):
    samples = np.asarray(samples, float)
    samples = samples[np.isfinite(samples)]  # e.g. PR-AUC is undefined in a resample without positives
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2]) if len(samples) else (np.nan, np.nan)
    return {"estimate": estimate, "lo": float(lo), "hi": float(hi), "n_valid": len(samples)}


def bootstrap_ci(df, metric, by="street_id", n=1000, seed=42, alpha=0.05):
    """Percentile interval of a metric, resampling the clusters in column `by`.
    df has columns label, score, pred and `by`. Returns estimate, lo, hi, n_valid."""
    samples = [_metric_value(df.iloc[idx], metric) for idx in _resamples(df[by], n, seed)]
    return _interval(_metric_value(df, metric), samples, alpha)


def paired_bootstrap_diff(df_a, df_b, metric, by="street_id", n=1000, seed=42, alpha=0.05):
    """Interval of metric(A) - metric(B) on the same images, both models seeing the same street resamples.
    Rows are matched on column item. Returns estimate, lo, hi, n_valid."""
    if df_a["item"].duplicated().any() or df_b["item"].duplicated().any():
        raise ValueError("duplicate items")
    if set(df_a["item"]) != set(df_b["item"]):
        raise ValueError("the two models were not evaluated on the same items")
    df_a = df_a.reset_index(drop=True)
    df_b = df_b.set_index("item").loc[df_a["item"]].reset_index()
    for col in ("label", by):
        if not (df_a[col].to_numpy() == df_b[col].to_numpy()).all():
            raise ValueError(f"column {col} differs between the two frames")
    samples = [_metric_value(df_a.iloc[idx], metric) - _metric_value(df_b.iloc[idx], metric)
               for idx in _resamples(df_a[by], n, seed)]
    return _interval(_metric_value(df_a, metric) - _metric_value(df_b, metric), samples, alpha)
