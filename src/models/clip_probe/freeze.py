"""Freeze one completed CLIP run for R2's shared evaluation."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml

from models.clip_probe.model import file_md5
from models.data import split_md5
from models.runlog import RUNS

TARGETS = {"all": "frozen", "main": "frozen_main"}
FILES = ("head.pt", "metrics_val.json", "preds_val.csv", "history.csv",
         "learning_curves.pdf", "learning_curves_en.pdf", "pip_freeze.txt")


def freeze(run, drive_url=""):
    root = (RUNS / "clip_probe").resolve()
    run = Path(run).resolve()
    if run.parent != root or run.name in TARGETS.values():
        raise ValueError("choose a completed run directly under runs/clip_probe")
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("model") != "clip_probe" or cfg.get("split_md5") != split_md5():
        raise ValueError(f"{run}: model or frozen split does not match")
    if file_md5(run / "head.pt") != cfg["result"]["weights_md5"]:
        raise ValueError(f"{run}: head.pt checksum differs from the run config")

    out = root / TARGETS[cfg["subset"]]
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    # A plain directory, not tempfile.TemporaryDirectory: on Windows, Python 3.13
    # gives mkdtemp folders an owner-only ACL, which the rename would carry into
    # the frozen folder and leave it unreadable for git and other accounts.
    stage = root / f".freeze-{out.name}"
    if stage.resolve().parent != root or out.resolve().parent != root:
        raise ValueError("freeze paths must stay inside runs/clip_probe")
    stage.mkdir()
    try:
        for name in FILES:
            shutil.copy2(run / name, stage / name)
        cfg.update(frozen_from=run.name, weights_drive_url=drive_url)
        (stage / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--drive-url", default="", help="URL of the exact head.pt on the team Drive")
    args = parser.parse_args()
    print(freeze(args.run, args.drive_url))


if __name__ == "__main__":
    main()
