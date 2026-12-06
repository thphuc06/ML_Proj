"""Final, one-off test evaluation of the frozen models. Refuses to run unless TEST_UNSEALED=1 is set and
at least one frozen run exists.

Each model can have two frozen runs, one per train variant: runs/<model>/frozen/ (trained with --subset all)
and runs/<model>/frozen_main/ (--subset main). A frozen directory is a copy of the chosen run: config.yaml,
metrics_val.json (holds the threshold chosen on val) and the weights. Results go to
runs/test/<model>/<variant>/ (variant all or main): preds_test.csv and metrics_test.json (with street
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
VARIANTS = {"frozen": "all", "frozen_main": "main"}  # frozen directory name -> train subset


def frozen_dirs():
    return sorted(p.parent for name in VARIANTS for p in runlog.RUNS.glob(f"*/{name}/config.yaml"))


def read_config(frozen):
    return yaml.safe_load((frozen / "config.yaml").read_text(encoding="utf-8"))


def check_frozen(frozen):
    """Exit before the test set is read if a frozen run used another split or the wrong train variant."""
    cfg = read_config(frozen)
    model = frozen.parent.name
    if cfg.get("split_md5") != split_md5():
        sys.exit(f"{model}/{frozen.name}: frozen run used a different split (md5 mismatch)")
    expected = VARIANTS[frozen.name]
    if cfg.get("subset") != expected:
        sys.exit(f"{model}/{frozen.name}: config.yaml has subset {cfg.get('subset')!r}, expected {expected!r}")


def evaluate(frozen, test):
    model = frozen.parent.name
    threshold = json.loads((frozen / "metrics_val.json").read_text(encoding="utf-8"))["threshold"]
    if model == "baseline":
        # no predict module: the score is the constant train share stored in config.yaml
        score = np.full(len(test), read_config(frozen)["train_positive_share"])
    else:
        module = importlib.import_module(f"models.{model}.predict")
        module.load(frozen)
        score = module.predict(test["item"].tolist())
    score_and_save(model, VARIANTS[frozen.name], test, score, threshold)


def score_and_save(model, variant, test, score, threshold):
    preds = test.assign(score=score)
    preds["pred"] = (preds["score"] >= threshold).astype(int)
    metrics = {"threshold": threshold, **compute_metrics(preds["label"], preds["score"], threshold)}
    metrics["ci95"] = {m: bootstrap_ci(preds, m) for m in CI_METRICS}

    out = runlog.RUNS / "test" / model / variant
    out.mkdir(parents=True, exist_ok=True)
    run = runlog.Run(model, out)
    run.save_preds(preds, split="test")
    run.save_metrics(metrics, split="test")
    print(f"{model} ({variant}): macro-F1 {metrics['macro_f1']:.3f} -> {out}")


def main():
    if not unsealed():
        sys.exit("Refusing to run: the test set is sealed (TEST_UNSEALED=1 is not set).")
    frozen = frozen_dirs()
    if not frozen:
        sys.exit("Refusing to run: no runs/*/frozen/ or runs/*/frozen_main/ with a config.yaml found.")
    for directory in frozen:
        check_frozen(directory)  # all of them, before the test set is read
    test = load_split("test")
    for directory in frozen:
        evaluate(directory, test)


if __name__ == "__main__":
    main()
