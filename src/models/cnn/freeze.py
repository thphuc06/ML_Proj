"""Freeze a chosen ResNet-18 run (owner: R4): copy runs/cnn/<run>/ to runs/cnn/frozen/ (subset all) or
runs/cnn/frozen_main/ (subset main), as src/models/evaluate_test.py expects. Records the source run, the weights
md5 and the shared-Drive link of the weights in the frozen config.yaml. Run from the repo root:
  python src/models/cnn/freeze.py runs/cnn/<run> --drive-url <link to model.pt on the shared Drive> [--force]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import yaml

from models.cnn.model import file_md5
from models.data import split_md5
from models.runlog import RUNS

TARGET = {"all": "frozen", "main": "frozen_main"}
FILES = ["config.yaml", "metrics_val.json", "preds_val.csv", "history.csv", "learning_curves.pdf",
         "learning_curves_en.pdf", "pip_freeze.txt"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--drive-url", default="", help="link to the weights on the shared Drive")
    ap.add_argument("--force", action="store_true", help="replace an existing frozen directory")
    args = ap.parse_args()

    run = args.run.resolve()
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    if cfg.get("model") != "cnn" or "result" not in cfg:
        raise SystemExit(f"{run}: not a finished ResNet-18 run")
    if cfg.get("split_md5") != split_md5():
        raise SystemExit(f"{run}: trained on another split (md5 mismatch)")
    weights = run / cfg["result"]["weights"]
    if file_md5(weights) != cfg["result"]["weights_md5"]:
        raise SystemExit(f"{weights}: md5 differs from config.yaml")

    out = RUNS / "cnn" / TARGET[cfg["subset"]]
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; use --force to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES + [weights.name]:
        if (run / name).exists():
            shutil.copy2(run / name, out / name)
    cfg["frozen_from"] = run.name
    cfg["weights_drive_url"] = args.drive_url
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{run.name} -> {out} (subset {cfg['subset']}, weights md5 {cfg['result']['weights_md5']})")


if __name__ == "__main__":
    main()
