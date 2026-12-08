"""Random search for ResNet-18 (owner: R4). Each trial is one ordinary run of train.py (its own runs/cnn/<run>/
directory and one row of runs/cnn/tuning_log.csv). The team caps ResNet-18 at about 10-15 trials in total, because
val has only 35 blocked images. The settings are drawn with a fixed seed, so the same command gives the same
list; --start skips trials that have already run. Run from the repo root:
  python src/models/cnn/tune.py --n 12 [--subset all] [--start 0] [--dry]
Trial 0 is the config file unchanged; the others are drawn from SPACE.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

from common import ROOT
from models.cnn.train import MODEL, load_config, run_config

MAX_TRIALS = 15
SPACE = {
    "image_size": [224, 384],              # narrow paths may vanish at 224
    "lr": [3.0e-5, 1.0e-4, 3.0e-4],        # backbone; head = lr x head_lr_mult
    "weight_decay": [1.0e-4, 1.0e-3, 1.0e-2],
    "freeze_until": [None, "layer1", "layer2"],
    "augmentation": ["light", "medium"],
    "dropout": [0.0, 0.3],
}


def settings(n, seed=42):
    """n distinct settings: the config's own values first, then random draws from SPACE."""
    rng = random.Random(seed)
    out, seen = [{}], set()
    while len(out) < n:
        s = {k: rng.choice(v) for k, v in SPACE.items()}
        key = tuple(sorted(s.items(), key=lambda kv: kv[0]))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "models" / f"{MODEL}.yaml")
    ap.add_argument("--subset", choices=["all", "main"])
    ap.add_argument("--n", type=int, default=12, help=f"number of trials, at most {MAX_TRIALS}")
    ap.add_argument("--start", type=int, default=0, help="first trial to run (skip those already done)")
    ap.add_argument("--dry", action="store_true", help="print the settings only")
    args = ap.parse_args()
    if not 1 <= args.n <= MAX_TRIALS:
        raise SystemExit(f"--n must be between 1 and {MAX_TRIALS} (team limit for ResNet-18)")

    for k, s in enumerate(settings(args.n)):
        print(f"trial {k}: {s or '(config file as is)'}", flush=True)
        if args.dry or k < args.start:
            continue
        run_config(load_config(args.config, args.subset, s))  # same as train.py --set ..., reproducible alone


if __name__ == "__main__":
    main()
