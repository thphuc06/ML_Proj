"""Brightness baseline (owner: R3): logistic regression on one feature, the mean grey level of the original crop.
Blocked images are darker than passable ones (data report), so this shows how far brightness alone goes; a model
that is not much better than this may be using a brightness shortcut. Train on train, threshold chosen on val,
val only (no test). Run from the repo root:
  python src/models/hog_svm/brightness_baseline.py [--subset {all,main}]
Output: runs/hog_svm/brightness_baseline/<subset>/ (config.yaml, preds_val.csv, metrics_val.json).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from models.data import load_split
from models.error_analysis import brightness  # mean grey level (0-255) of each original crop
from models.runlog import RUNS, Run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", choices=["all", "main"], default="all", help="train subset")
    args = ap.parse_args()

    train, val = load_split("train", args.subset), load_split("val")
    b_tr, b_va = brightness(train["file"]).reshape(-1, 1), brightness(val["file"]).reshape(-1, 1)
    clf = LogisticRegression(class_weight="balanced").fit(b_tr, train["label"])
    score = clf.decision_function(b_va)  # higher = Bị chặn (the fitted slope is negative: darker = blocked)

    out = RUNS / "hog_svm" / "brightness_baseline" / args.subset
    out.mkdir(parents=True, exist_ok=True)
    run = Run("hog_svm_brightness", out)
    run.save_config({"subset": args.subset, "feature": "mean grey level of the 640x640 crop (0-255)",
                     "classifier": "LogisticRegression(class_weight=balanced)",
                     "coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0]),
                     "val_roc_auc_brightness": float(roc_auc_score(val["label"], score))})
    metrics = run.save_val_results(val, score)
    print(f"{out}: val macro-F1 {metrics['macro_f1']:.3f}, PR-AUC {metrics['pr_auc']:.3f}, "
          f"recall(blocked) {metrics['recall_1']:.3f}")


if __name__ == "__main__":
    main()
