"""Train HOG features + SVM (owner: R3). Reads the config, loads train/val from the frozen split and logs one run
under runs/hog_svm/. Run from the repo root:
  python src/models/hog_svm/train.py [--config configs/models/hog_svm.yaml] [--subset {all,main}]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import yaml

from common import ROOT
from models.data import load_split
from models.plots import plot_learning_curves
from models.runlog import new_run

MODEL = "hog_svm"


def fit(cfg, train_df, val_df, run):
    """Train on train_df and return one score per row of val_df (higher = Bị chặn).

    TODO (R3):
      1. read grayscale images of train_df and val_df (image_root(cfg["image_size"]) / file), no horizontal flip;
      2. HOG features (skimage.feature.hog) with cfg["hog"]; cache arrays in run.dir as .npy if useful;
      3. StandardScaler + SVC with cfg["svm"]; log every tried setting with run.log_tuning({...});
      4. choose settings on val macro-F1 only;
      5. history.csv has no epochs for an SVM: log one row per training size (learning curve) or per setting;
      6. save the fitted pipeline to run.dir / "model.joblib";
      7. return the val decision_function (higher = Bị chặn).
    """
    raise NotImplementedError("R3: implement HOG extraction and SVM training")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "models" / f"{MODEL}.yaml")
    ap.add_argument("--subset", choices=["all", "main"], help="overrides the config")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg["subset"] = args.subset or cfg["subset"]
    train_df, val_df = load_split("train", cfg["subset"]), load_split("val")

    run = new_run(MODEL)
    run.save_config(cfg)
    metrics = run.save_val_results(val_df, fit(cfg, train_df, val_df, run))
    history = run.dir / "history.csv"
    if history.exists():
        plot_learning_curves(history, run.dir / "learning_curves.pdf", model="HOG + SVM")
    print(f"{run.dir}: val macro-F1 {metrics['macro_f1']:.3f}, PR-AUC {metrics['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
