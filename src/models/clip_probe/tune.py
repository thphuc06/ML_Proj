"""Seeded random search and paired street-bootstrap choice of the CLIP head on validation."""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from models.clip_probe.model import trainval_embeddings
from models.clip_probe.train import CONFIG, MODEL, device_for, load_config, run_config
from models.eval import paired_bootstrap_diff
from models.runlog import RUNS


LR = (0.001, 0.003, 0.01, 0.03)
DECAY = (0.0, 0.0001, 0.001, 0.01)
HIDDEN = (64, 128, 256)
DROPOUT = (0.0, 0.2, 0.4)


def trial_configs(cfg, n):
    """Include defaults, then sample without replacement from the head's search space."""
    if not 1 <= n <= 7:
        raise ValueError("choose 1–7 trials per head per subset (at most 28 trials in total)")
    mlp = cfg["head"] == "mlp"
    head_defaults = (cfg["mlp"]["hidden"], cfg["mlp"]["dropout"]) if mlp else ()
    default = (cfg["lr"], cfg["weight_decay"], *head_defaults)
    grid = [setting for setting in product(LR, DECAY, *((HIDDEN, DROPOUT) if mlp else ()))
            if setting != default]
    rng = np.random.default_rng(cfg["seed"])
    yield cfg
    for index in rng.choice(len(grid), n - 1, replace=False):
        lr, decay, *head = grid[index]
        settings = {**cfg, "lr": lr, "weight_decay": decay}
        if mlp:
            settings["mlp"] = {"hidden": head[0], "dropout": head[1]}
        yield settings


def select(logistic, mlp, seed):
    """Select Logistic unless MLP's improvement is positive across the paired 95% interval."""
    def predictions(run):
        return pd.read_csv(run.dir / "preds_val.csv", encoding="utf-8-sig", dtype={"item": str})

    delta = paired_bootstrap_diff(predictions(mlp), predictions(logistic), "macro_f1", seed=seed)
    head = "mlp" if delta["lo"] > 0 else "logistic"
    chosen = mlp if head == "mlp" else logistic
    return {"run": chosen.dir.name, "head": head, "logistic": logistic.dir.name, "mlp": mlp.dir.name,
            "mlp_minus_logistic_ci95": delta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--subset", choices=("both", "all", "main"), default="both")
    parser.add_argument("--trials-per-head", type=int, choices=range(1, 8), default=6)
    args = parser.parse_args()
    base = load_config(args.config)
    embeddings = trainval_embeddings(base, device_for(base))
    out = RUNS / MODEL / "selection.json"
    choices = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for subset in ("all", "main") if args.subset == "both" else (args.subset,):
        winners = {}
        for head in ("logistic", "mlp"):
            candidates = [run_config(cfg, embeddings, purpose="tuning")
                          for cfg in trial_configs({**base, "subset": subset, "head": head}, args.trials_per_head)]
            winners[head] = max(candidates, key=lambda pair: pair[1]["macro_f1"])[0]
        choices[subset] = select(winners["logistic"], winners["mlp"], base["seed"])
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(choices, indent=2) + "\n", encoding="utf-8")
        temporary.replace(out)
        print(f"Selected {subset}: {choices[subset]}", flush=True)


if __name__ == "__main__":
    main()
