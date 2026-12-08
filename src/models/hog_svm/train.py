"""Train HOG features + SVM (owner: R3). Reads the config, loads train/val from the frozen split and logs one run
under runs/hog_svm/. Run from the repo root:
  python src/models/hog_svm/train.py [--config configs/models/hog_svm.yaml] [--subset {all,main}]
                                     [--set key=value ...] [--purpose tuning|final]
  e.g. --set classifier=rbf rbf.C=10 image_size=128 hsv_bins=16

One run = one setting. It writes config.yaml (with a summary under `result`), pip_freeze.txt, history.csv,
preds_val.csv, metrics_val.json, learning_curves.pdf (Vietnamese) and learning_curves_en.pdf, model.joblib
(StandardScaler + classifier, not tracked by git) and one row of runs/hog_svm/tuning_log.csv.

Two classifiers on the same standardised HOG features (StandardScaler fitted on train only):
- sgd: linear SVM, SGDClassifier(loss="hinge"), one pass over train per epoch (partial_fit, shuffled with the
  seed); history.csv has one row per epoch and the epoch with the lowest val hinge loss (val_loss) is kept.
- rbf: SVC with RBF kernel, solved by libsvm (no epochs). history.csv has one row per share of train images
  (stratified subsample, learning curve against training size); the last row (all of train) is the model.
History rows: loss = mean hinge loss with the train class weights, accuracy and macro-F1 at decision value 0.
The final threshold is chosen on val by eval.choose_threshold (run.save_val_results).
"""
import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import ROOT
from models.data import load_split
from models.eval import compute_metrics
from models.hog_svm.features import cached_features, file_md5
from models.plots import plot_learning_curves
from models.runlog import HISTORY_COLUMNS, new_run

MODEL = "hog_svm"
NAME = "HOG + SVM"


def class_weights(y, mode):
    """{class: weight}; balanced = n / (2 * n_class), as in scikit-learn."""
    if mode is None:
        return {0: 1.0, 1: 1.0}
    if mode != "balanced":
        raise ValueError(f"class_weight must be balanced or null, not {mode!r}")
    y = np.asarray(y)
    return {c: len(y) / (2 * int((y == c).sum())) for c in (0, 1)}


def summarise(decision, y, cw):
    """(weighted mean hinge loss, accuracy, macro-F1) at decision value 0."""
    y = np.asarray(y)
    hinge = np.maximum(0.0, 1.0 - np.where(y == 1, 1.0, -1.0) * decision)
    m = compute_metrics(y, decision, 0.0)
    return float(np.average(hinge, weights=[cw[c] for c in y])), m["accuracy"], m["macro_f1"]


def fit_sgd(cfg, x_tr, y_tr, x_va, y_va, history):
    scaler = StandardScaler().fit(x_tr)
    s_tr, s_va = scaler.transform(x_tr), scaler.transform(x_va)
    cw = class_weights(y_tr, cfg["class_weight"])
    weight = np.array([cw[c] for c in y_tr])
    sgd_cfg = cfg["sgd"]
    lr_mode = sgd_cfg["learning_rate"]
    eta0 = float(sgd_cfg["eta0"])
    power_t = float(sgd_cfg["power_t"])
    clf = SGDClassifier(loss="hinge", penalty="l2", alpha=sgd_cfg["alpha"], learning_rate=lr_mode,
                        eta0=eta0, power_t=power_t, shuffle=False, random_state=cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    best = {"loss": float("inf"), "epoch": 0, "clf": None}
    for epoch in range(1, sgd_cfg["epochs"] + 1):
        perm = rng.permutation(len(y_tr))
        clf.partial_fit(s_tr[perm], y_tr[perm], classes=[0, 1], sample_weight=weight[perm])
        d_tr, d_va = clf.decision_function(s_tr), clf.decision_function(s_va)
        tr, va = summarise(d_tr, y_tr, cw), summarise(d_va, y_va, cw)
        lr = float(eta0 / (clf.t_ ** power_t)) if lr_mode == "invscaling" else (
            float(eta0) if lr_mode == "constant" else None
        )
        history.append({"epoch": epoch, "train_loss": tr[0], "val_loss": va[0], "train_acc": tr[1],
                        "val_acc": va[1], "train_macro_f1": tr[2], "val_macro_f1": va[2], "lr": lr})
        if va[0] < best["loss"]:
            best = {"loss": va[0], "epoch": epoch, "clf": copy.deepcopy(clf)}
    return Pipeline([("scaler", scaler), ("svm", best["clf"])]), {"best_epoch": best["epoch"],
                                                                 "best_val_loss": round(best["loss"], 6),
                                                                 "epochs_run": sgd_cfg["epochs"]}


def fit_rbf(cfg, x_tr, y_tr, x_va, y_va, history):
    cw = class_weights(y_tr, cfg["class_weight"])
    sizes = sorted(cfg["rbf"]["train_sizes"])
    if sizes[-1] != 1.0:
        raise ValueError("rbf.train_sizes must end with 1.0 (the final model uses all of train)")
    model = None
    for share in sizes:
        if share < 1.0:
            idx, _ = train_test_split(np.arange(len(y_tr)), train_size=share, stratify=y_tr,
                                      random_state=cfg["seed"])
        else:
            idx = np.arange(len(y_tr))
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=cfg["rbf"]["C"], gamma=cfg["rbf"]["gamma"],
                                                    class_weight=cfg["class_weight"]))
        model.fit(x_tr[idx], y_tr[idx])
        # train metrics on the images this model was trained on; class weights of the full train set
        tr = summarise(model.decision_function(x_tr[idx]), y_tr[idx], cw)
        va = summarise(model.decision_function(x_va), y_va, cw)
        history.append({"train_size": len(idx), "epoch": None, "train_loss": tr[0], "val_loss": va[0],
                        "train_acc": tr[1], "val_acc": va[1], "train_macro_f1": tr[2], "val_macro_f1": va[2],
                        "lr": None})
    return model, {"n_support": int(model[-1].n_support_.sum())}


def fit(cfg, train_df, val_df, run):
    """Train on train_df and return one score per row of val_df (decision_function, higher = Bị chặn)."""
    start = time.time()
    x_tr, x_va = cached_features(train_df, cfg), cached_features(val_df, cfg)
    y_tr, y_va = train_df["label"].to_numpy(int), val_df["label"].to_numpy(int)
    history = []
    if cfg["classifier"] == "sgd":
        model, result = fit_sgd(cfg, x_tr, y_tr, x_va, y_va, history)
        columns, x_axis = HISTORY_COLUMNS, "epoch"
    elif cfg["classifier"] == "rbf":
        model, result = fit_rbf(cfg, x_tr, y_tr, x_va, y_va, history)
        columns, x_axis = ["train_size"] + HISTORY_COLUMNS, "train_size"
    else:
        raise ValueError(f"classifier must be sgd or rbf, not {cfg['classifier']!r}")

    pd.DataFrame(history, columns=columns).to_csv(run.dir / "history.csv", index=False)
    for lang, name in (("vi", "learning_curves.pdf"), ("en", "learning_curves_en.pdf")):
        plot_learning_curves(run.dir / "history.csv", run.dir / name, model=NAME, lang=lang, x=x_axis)

    weights = run.dir / "model.joblib"
    joblib.dump(model, weights)
    cfg["result"] = {**result, "learning_curve_x": x_axis, "n_features": int(x_tr.shape[1]),
                     "n_train": len(y_tr), "n_train_pos": int(y_tr.sum()), "weights": weights.name,
                     "weights_md5": file_md5(weights), "seconds": round(time.time() - start, 1)}
    return model.decision_function(x_va)


def set_key(cfg, dotted, value):
    *parents, last = dotted.split(".")
    node = cfg
    for p in parents:
        node = node[p]
    if last not in node:
        raise KeyError(f"unknown config key {dotted!r}")
    node[last] = yaml.safe_load(value)


def load_config(path, subset=None, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, value = item.split("=", 1)
        set_key(cfg, key, value)
    cfg["subset"] = subset or cfg["subset"]
    return cfg


def tuning_row(cfg, metrics, purpose):
    clf = cfg["classifier"]
    return {"purpose": purpose, "subset": cfg["subset"], "classifier": clf, "image_size": cfg["image_size"],
            "hsv_bins": cfg["hsv_bins"], "class_weight": cfg["class_weight"],
            "alpha": cfg["sgd"]["alpha"] if clf == "sgd" else None,
            "C": cfg["rbf"]["C"] if clf == "rbf" else None,
            "gamma": cfg["rbf"]["gamma"] if clf == "rbf" else None,
            "best_epoch": cfg["result"].get("best_epoch"), "n_features": cfg["result"]["n_features"],
            "threshold": metrics["threshold"], "val_macro_f1": metrics["macro_f1"],
            "val_pr_auc": metrics["pr_auc"], "val_recall_1": metrics["recall_1"],
            "val_precision_1": metrics["precision_1"], "seconds": cfg["result"]["seconds"]}


def run_config(cfg, purpose="manual"):
    train_df, val_df = load_split("train", cfg["subset"]), load_split("val")
    run = new_run(MODEL)
    run.save_config(cfg)  # written again below with the training summary
    score = fit(cfg, train_df, val_df, run)
    metrics = run.save_val_results(val_df, score)
    run.save_config(cfg)
    run.log_tuning(tuning_row(cfg, metrics, purpose))
    print(f"{run.dir}: {cfg['classifier']} val macro-F1 {metrics['macro_f1']:.3f}, PR-AUC {metrics['pr_auc']:.3f}",
          flush=True)
    return run, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "models" / f"{MODEL}.yaml")
    ap.add_argument("--subset", choices=["all", "main"], help="overrides the config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    ap.add_argument("--purpose", default="manual", help="tuning_log.csv label: tuning, final, ...")
    args = ap.parse_args()
    run_config(load_config(args.config, args.subset, args.set), args.purpose)


if __name__ == "__main__":
    main()
