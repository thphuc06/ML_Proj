"""Freeze the modelling split: merge the two final label files, keep usable images (label 0/1, I is dropped)
and, by default, drop from train every image listed as train_item in dup_spatial_pairs_lt40m.csv (it lies
within 40 m of a val/test image).

Output: data/splits/split_v1.csv and split_v1.md5. Columns: item, file (relative to data/crops), split,
street_id, label, phase, stratum ("main" for every row of main_labels_v1.csv, pilot included),
is_main (phase main or pilot, False for train_extra).
Only labels and tables are read, no images. Run from the repo root:
  python src/models/make_split.py [--no-drop-near-crossing]
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import pandas as pd

from common import DATA, ROOT

LABEL_FILES = [DATA / "labels" / "main_labels_v1.csv", DATA / "labels" / "train_extra_labels_v2.csv"]
NEAR_PAIRS = ROOT / "docs" / "data_report" / "tables" / "dup_spatial_pairs_lt40m.csv"
OUT = DATA / "splits"
COLUMNS = ["item", "file", "split", "street_id", "label", "phase", "stratum", "is_main"]


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str)


def build(drop_near_crossing=True):
    """Return (split table, rows removed by the near-crossing rule)."""
    df = pd.concat([read(p) for p in LABEL_FILES], ignore_index=True)
    assert not df["item"].duplicated().any(), "duplicate items in the label files"
    df = df[df["label"].isin(["0", "1"])].copy()
    df["label"] = df["label"].astype(int)
    df["stratum"] = df["stratum"].fillna("main")
    df["is_main"] = df["phase"].isin(["main", "pilot"])

    removed = df.iloc[0:0]
    if drop_near_crossing:
        near = set(read(NEAR_PAIRS)["train_item"])
        mask = df["item"].isin(near)
        assert (df.loc[mask, "split"] == "train").all(), "a train_item of the pair table is not in train"
        df, removed = df[~mask], df[mask]

    assert not df["item"].duplicated().any(), "duplicate items"
    assert (df.groupby("street_id")["split"].nunique() == 1).all(), "a street is in two splits"
    assert (df.loc[df["phase"] == "train_extra", "split"] == "train").all(), "train_extra outside train"
    return df[COLUMNS].sort_values("item").reset_index(drop=True), removed


def summary(df):
    """Image counts per split x label x is_main."""
    return pd.crosstab([df["split"], df["is_main"]], df["label"], margins=True, margins_name="total")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drop-near-crossing", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    df, removed = build(args.drop_near_crossing)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "split_v1.csv"
    # LF line endings (see .gitattributes) so that the md5 is the same on every machine
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    (OUT / "split_v1.md5").write_text(f"{md5}  {path.name}\n", encoding="ascii", newline="\n")

    print(summary(df).to_string())
    print()
    print(df.groupby("split")["label"].agg(images="size", positives="sum").to_string())
    print(f"\nremoved near-crossing train images: {len(removed)} ({int(removed['label'].sum())} positives)")
    print(f"wrote {path.relative_to(ROOT).as_posix()}  md5 {md5}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
