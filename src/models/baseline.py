"""Majority-class baseline: always predict the most frequent train label, evaluated on val.
The score is the train share of "Bị chặn" for every image, so its PR-AUC equals the val positive share.
Run from the repo root: python src/models/baseline.py [--subset {all,main}]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import numpy as np

from models.data import load_split
from models.runlog import new_run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", choices=["all", "main"], default="all", help="train subset")
    args = ap.parse_args()

    train, val = load_split("train", args.subset), load_split("val")
    share = float(train["label"].mean())
    majority = int(share > 0.5)
    # constant score and a threshold on the side of the majority class
    threshold = share if majority else float(np.nextafter(share, 1.0))

    run = new_run("baseline")
    run.save_config({"subset": args.subset, "majority_class": majority, "train_positive_share": share})
    metrics = run.save_val_results(val, np.full(len(val), share), threshold=threshold)
    print(f"{run.dir}: majority class {majority}, val accuracy {metrics['accuracy']:.3f}, "
          f"macro-F1 {metrics['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
