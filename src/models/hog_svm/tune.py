"""Grid search for HOG + SVM (owner: R3). Each trial is one ordinary run of train.py (its own runs/hog_svm/<run>/
directory and one row of runs/hog_svm/tuning_log.csv), trained on train and scored on val: the same as a
GridSearchCV with PredefinedSplit (train fold = train, one validation fold = val), so streets are never mixed.
The team caps HOG + SVM at about 30 settings because val has only 35 blocked images. Run from the repo root:
  python src/models/hog_svm/tune.py [--subset all] [--start 0] [--dry]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

from common import ROOT
from models.hog_svm.train import MODEL, load_config, run_config

MAX_TRIALS = 30


def grid():
    """24 settings: 2 image sizes x HOG with/without HSV histogram x 6 balanced classifier settings."""
    out = []
    for size in (128, 256):
        for hsv in (0, 16):
            feats = [f"image_size={size}", f"hsv_bins={hsv}"]
            for alpha in ("1.0e-3", "1.0e-2", "1.0e-1"):
                out.append(feats + ["classifier=sgd", f"sgd.alpha={alpha}", "class_weight=balanced"])
            for c in (0.1, 1, 10):
                out.append(feats + ["classifier=rbf", f"rbf.C={c}", "class_weight=balanced"])
    assert len(out) <= MAX_TRIALS
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "models" / f"{MODEL}.yaml")
    ap.add_argument("--subset", choices=["all", "main"])
    ap.add_argument("--start", type=int, default=0, help="first trial to run (skip those already done)")
    ap.add_argument("--dry", action="store_true", help="print the settings only")
    args = ap.parse_args()
    for k, overrides in enumerate(grid()):
        print(f"trial {k}: {' '.join(overrides)}", flush=True)
        if args.dry or k < args.start:
            continue
        run_config(load_config(args.config, args.subset, overrides), purpose="tuning")


if __name__ == "__main__":
    main()
