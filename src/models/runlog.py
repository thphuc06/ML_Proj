"""Run logging shared by all models. One run is one directory runs/<model>/<YYYYmmdd-HHMM>/ holding
config.yaml, pip_freeze.txt, history.csv, preds_val.csv, metrics_val.json and the model's own files.
runs/<model>/tuning_log.csv collects one row per tuning trial across runs.
"""
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import pandas as pd
import yaml

from common import ROOT
from models.data import split_md5
from models.eval import choose_threshold, compute_metrics

RUNS = ROOT / "runs"
HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc",
                   "train_macro_f1", "val_macro_f1", "lr"]
PRED_COLUMNS = ["item", "street_id", "label", "score", "pred"]


def _output(cmd):
    try:
        return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment():
    """Facts needed to reproduce a run."""
    try:
        import torch
        torch_version = str(torch.__version__)  # TorchVersion cannot be dumped to yaml
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        torch_version = gpu = "not installed"
    return {"git_commit": _output(["git", "rev-parse", "HEAD"]),
            "git_dirty": bool(_output(["git", "status", "--porcelain", "--untracked-files=no"])),
            "split_md5": split_md5(), "python": platform.python_version(), "torch": torch_version, "gpu": gpu}


class Run:
    def __init__(self, model, directory):
        self.model = model
        self.dir = Path(directory)

    def save_config(self, config):
        """Write config.yaml (with the environment facts) and pip_freeze.txt."""
        full = {**config, "model": self.model, **environment()}
        (self.dir / "config.yaml").write_text(yaml.safe_dump(full, sort_keys=False, allow_unicode=True),
                                              encoding="utf-8")
        freeze = _output([sys.executable, "-m", "pip", "freeze"])
        (self.dir / "pip_freeze.txt").write_text(freeze + "\n", encoding="utf-8")

    def save_preds(self, df, split="val"):
        """Write preds_<split>.csv; score is higher for "Bị chặn" (1)."""
        df[PRED_COLUMNS].to_csv(self.dir / f"preds_{split}.csv", index=False, encoding="utf-8-sig")

    def save_metrics(self, metrics, split="val"):
        (self.dir / f"metrics_{split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")

    def save_val_results(self, val_df, score, threshold=None):
        """Standard end of training: pick the threshold on val (unless given), save predictions and metrics."""
        if len(score) != len(val_df):
            raise ValueError("score and val_df differ in length")
        y = val_df["label"].to_numpy()
        thr = choose_threshold(y, score) if threshold is None else float(threshold)
        preds = val_df.assign(score=score)
        preds["pred"] = (preds["score"] >= thr).astype(int)
        metrics = {"threshold": thr, **compute_metrics(y, preds["score"].to_numpy(), thr)}
        self.save_preds(preds)
        self.save_metrics(metrics)
        return metrics

    def log_tuning(self, row):
        """Append one trial to runs/<model>/tuning_log.csv; new keys become new columns."""
        path = self.dir.parent / "tuning_log.csv"
        new = pd.DataFrame([{"run": self.dir.name, **row}])
        if path.exists():
            new = pd.concat([pd.read_csv(path, encoding="utf-8-sig"), new], ignore_index=True)
        new.to_csv(path, index=False, encoding="utf-8-sig")


class HistoryLogger:
    """history.csv, one row per epoch, flushed immediately. Pass None for a value that does not apply."""

    def __init__(self, run):
        self.path = run.dir / "history.csv"
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(HISTORY_COLUMNS)

    def log(self, **row):
        if set(row) != set(HISTORY_COLUMNS):
            raise ValueError(f"history row needs exactly these keys: {HISTORY_COLUMNS}")
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, HISTORY_COLUMNS).writerow(row)


def new_run(model):
    """Create runs/<model>/<YYYYmmdd-HHMM>/ (suffix -2, -3, ... if it already exists)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    directory, k = RUNS / model / stamp, 1
    while directory.exists():
        k += 1
        directory = RUNS / model / f"{stamp}-{k}"
    directory.mkdir(parents=True)
    return Run(model, directory)
