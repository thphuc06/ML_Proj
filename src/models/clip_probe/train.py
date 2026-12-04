"""Train CLIP embeddings + MLP head (owner: R5). Reads the config, loads train/val from the frozen split and logs one run
under runs/clip_probe/. Run from the repo root:
  python src/models/clip_probe/train.py [--config configs/models/clip_probe.yaml] [--subset {all,main}]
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

MODEL = "clip_probe"


def fit(cfg, train_df, val_df, run):
    """Train on train_df and return one score per row of val_df (higher = Bị chặn).

    TODO (R5):
      1. frozen CLIP image encoder (cfg["clip_model"], transformers) with CLIP's own mean/std, no horizontal flip;
      2. embed train_df and val_df once; cache arrays in run.dir as .npy if useful;
      3. small MLP head with cfg["mlp"] on the embeddings; log one HistoryLogger(run).log(...) row per epoch;
      4. early stopping on val; log every tried setting with run.log_tuning({...});
      5. save the head to run.dir / "head.pt";
      6. return the val P(Bị chặn) of the best epoch, in val_df order.
    """
    raise NotImplementedError("R5: implement CLIP embedding and MLP head training")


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
        plot_learning_curves(history, run.dir / "learning_curves.pdf", model="CLIP + MLP")
    print(f"{run.dir}: val macro-F1 {metrics['macro_f1']:.3f}, PR-AUC {metrics['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
