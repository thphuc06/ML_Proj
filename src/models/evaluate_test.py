"""Final, one-off test evaluation of the frozen models. Refuses to run unless TEST_UNSEALED=1 is set and
at least one runs/<model>/frozen/config.yaml exists.

A frozen directory is a copy of the chosen run: config.yaml, metrics_val.json (holds the threshold chosen
on val) and the weights. Writes runs/test/<model>/preds_test.csv and metrics_test.json (with street
bootstrap intervals). Nothing is tuned here.
"""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import numpy as np
import yaml

from models import runlog
from models.data import load_split, split_md5, unsealed
from models.eval import bootstrap_ci, compute_metrics

CI_METRICS = ["accuracy", "macro_f1", "f1_1", "recall_1", "precision_1", "pr_auc"]


def frozen_dirs():
    return sorted(p.parent for p in runlog.RUNS.glob("*/frozen/config.yaml"))


def check_split(frozen):
    cfg = yaml.safe_load((frozen / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("split_md5") != split_md5():
        sys.exit(f"{frozen.parent.name}: frozen run used a different split (md5 mismatch)")


def evaluate(frozen, test):
    model = frozen.parent.name
    module = importlib.import_module(f"models.{model}.predict")
    threshold = json.loads((frozen / "metrics_val.json").read_text(encoding="utf-8"))["threshold"]
    module.load(frozen)
    score_and_save(model, test, module.predict(test["item"].tolist()), threshold)


def evaluate_baseline(frozen, test):
    """The baseline has no predict module: its score is the constant train share stored in config.yaml."""
    cfg = yaml.safe_load((frozen / "config.yaml").read_text(encoding="utf-8"))
    threshold = json.loads((frozen / "metrics_val.json").read_text(encoding="utf-8"))["threshold"]
    score_and_save("baseline", test, np.full(len(test), cfg["train_positive_share"]), threshold)


def score_and_save(model, test, score, threshold):
    preds = test.assign(score=score)
    preds["pred"] = (preds["score"] >= threshold).astype(int)
    metrics = {"threshold": threshold, **compute_metrics(preds["label"], preds["score"], threshold)}
    metrics["ci95"] = {m: bootstrap_ci(preds, m) for m in CI_METRICS}

    out = runlog.RUNS / "test" / model
    out.mkdir(parents=True, exist_ok=True)
    run = runlog.Run(model, out)
    run.save_preds(preds, split="test")
    run.save_metrics(metrics, split="test")
    print(f"{model}: macro-F1 {metrics['macro_f1']:.3f} -> {out}")


def main():
    if not unsealed():
        sys.exit("Refusing to run: the test set is sealed (TEST_UNSEALED=1 is not set).")
    frozen = frozen_dirs()
    if not frozen:
        sys.exit("Refusing to run: no runs/*/frozen/config.yaml found.")
    for directory in frozen:
        check_split(directory)  # all of them, before the test set is read
    test = load_split("test")
    for directory in frozen:
        (evaluate_baseline if directory.parent.name == "baseline" else evaluate)(directory, test)


if __name__ == "__main__":
    main()
