"""Error analysis across the frozen models (owner: R1). Reads the saved predictions only; no model is run.

  python src/models/error_analysis.py --split val  [--variant all|main]   # runs/<model>/frozen*/preds_val.csv
  TEST_UNSEALED=1 python src/models/error_analysis.py --split test [...]   # runs/test/<model>/<variant>/preds_test.csv

The test split may only be analysed after the one-off test run (10/12), so --split test refuses to run while
the test set is sealed. The baseline is left out: it never predicts "Bị chặn".

Output in runs/error_analysis/<split>_<variant>/:
  items.csv            one row per image: label, score/pred/wrong per model, n_wrong, brightness, obstacles
  by_count.csv         images by how many models got them wrong, false positives and false negatives apart
  single_model.csv     images only one model got wrong, per model
  by_street.csv        images, blocked images, FP and FN per model, per street
  by_brightness.csv    the same per brightness quartile of the split, with macro-F1 per model
  by_obstacle.csv      blocked images per obstacle type (annotators' tags) and FN per model
  summary.md           the tables above in Markdown
  sheet_fn.jpg, sheet_fp.jpg  contact sheets of the errors (not committed: they hold val/test images)
Brightness is the mean grey level of the original crop (0-255), computed here from data/crops.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ holds common.py

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import f1_score

from common import DATA
from models import runlog
from models.data import CROPS, load_split, unsealed
from models.plots import MODEL_NAMES

VARIANT_DIRS = {"all": "frozen", "main": "frozen_main"}
SKIP = {"baseline", "test", "error_analysis"}
ANNOTATIONS = DATA / "labels" / "main_report" / "main_labels.csv"
OBSTACLE_EN = {"Xe máy đậu": "Parked motorbikes", "Hàng hóa / quầy hàng": "Goods / stalls",
               "Bàn ghế quán": "Café tables and chairs", "Ô tô đậu": "Parked cars",
               "Rào chắn / công trình": "Barriers / works", "Khác": "Other", "(không ghi)": "(not tagged)"}
CREDIT = "© Mapillary contributors, CC BY-SA 4.0"
SHORT = {"hog_svm": "HOG", "cnn": "ResNet", "clip_probe": "CLIP"}  # contact-sheet captions


def pred_paths(split, variant):
    """{model: preds file} for the models that have predictions for this split and variant."""
    runs = runlog.RUNS
    if split == "val":
        candidates = {d.name: d / VARIANT_DIRS[variant] / "preds_val.csv" for d in runs.iterdir() if d.is_dir()}
    else:
        test = runs / "test"
        candidates = {d.name: d / variant / "preds_test.csv" for d in test.iterdir() if d.is_dir()} if test.is_dir() else {}
    return {m: p for m, p in sorted(candidates.items()) if m not in SKIP and p.is_file()}


def combine(frame, preds):
    """One row per image of `frame` with score_<m>, pred_<m>, wrong_<m> per model and n_wrong."""
    out = frame[["item", "file", "street_id", "label"]].copy()
    out["label"] = out["label"].astype(int)
    for model, p in preds.items():
        if set(p["item"]) != set(out["item"]) or p["item"].duplicated().any():
            raise ValueError(f"{model}: predictions do not cover exactly the images of the split")
        p = p.set_index("item").loc[out["item"]]
        if not (p["label"].astype(int).to_numpy() == out["label"].to_numpy()).all():
            raise ValueError(f"{model}: labels differ from the split table")
        out[f"score_{model}"] = p["score"].to_numpy(float)
        out[f"pred_{model}"] = p["pred"].to_numpy(int)
        out[f"wrong_{model}"] = out[f"pred_{model}"] != out["label"]
    out["n_wrong"] = out[[f"wrong_{m}" for m in preds]].sum(axis=1)
    return out


def brightness(files, root=CROPS):
    """Mean grey level (0-255) of each image."""
    values = []
    for f in files:
        with Image.open(Path(root) / f) as img:
            values.append(float(np.asarray(img.convert("L"), dtype=np.float32).mean()))
    return np.array(values)


def obstacles(items):
    """Obstacle tags per item: union of the tags of annotators who said 1, else of any annotator."""
    a = pd.read_csv(ANNOTATIONS, encoding="utf-8-sig", dtype=str)
    a = a[a["item"].isin(set(items))].fillna({"obstacles": ""})

    def tags(rows):
        chosen = rows[rows["label"] == "1"] if (rows["label"] == "1").any() else rows
        found = sorted({t for s in chosen["obstacles"] for t in s.split("|") if t})
        return "|".join(found) or "(không ghi)"

    return a.groupby("item")[["label", "obstacles"]].apply(tags).reindex(items).fillna("(không ghi)").to_numpy()


def _errors(df, models):
    row = {"images": len(df), "blocked": int(df["label"].sum())}
    for m in models:
        row[f"fp_{m}"] = int((df[f"wrong_{m}"] & (df["label"] == 0)).sum())
        row[f"fn_{m}"] = int((df[f"wrong_{m}"] & (df["label"] == 1)).sum())
    return row


def tables(items, models):
    t = {}
    # n_wrong = k: the image is wrong for k models; for k > 0 a blocked image is a false negative of those models
    # and a passable image a false positive
    t["by_count"] = pd.DataFrame([{"n_wrong": k, "images": int((items["n_wrong"] == k).sum()),
                                   "blocked": int(((items["n_wrong"] == k) & (items["label"] == 1)).sum()),
                                   "passable": int(((items["n_wrong"] == k) & (items["label"] == 0)).sum())}
                                  for k in range(len(models) + 1)])
    single = items[items["n_wrong"] == 1]
    rows = []
    for m in models:
        e = _errors(single[single[f"wrong_{m}"]], [m])
        rows.append({"model": MODEL_NAMES.get(m, m), "images": e["images"], "fp": e[f"fp_{m}"], "fn": e[f"fn_{m}"]})
    t["single_model"] = pd.DataFrame(rows)
    t["by_street"] = pd.DataFrame([{"street_id": s, **_errors(g, models)} for s, g in items.groupby("street_id")])
    rows = []
    for q, g in items.groupby("brightness_group", observed=True):
        row = {"brightness_group": q, "range": f"{g['brightness'].min():.0f}-{g['brightness'].max():.0f}",
               **_errors(g, models)}
        for m in models:
            row[f"macro_f1_{m}"] = round(float(f1_score(g["label"], g[f"pred_{m}"], labels=[0, 1], average="macro",
                                                        zero_division=0)), 3)
        rows.append(row)
    t["by_brightness"] = pd.DataFrame(rows)
    blocked = items[items["label"] == 1].assign(obstacle=lambda d: d["obstacles"].str.split("|")).explode("obstacle")
    t["by_obstacle"] = pd.DataFrame([{"obstacle": o, "obstacle_en": OBSTACLE_EN.get(o, o), "blocked": len(g),
                                      **{f"fn_{m}": int(g[f"wrong_{m}"].sum()) for m in models}}
                                     for o, g in blocked.groupby("obstacle")]).sort_values("blocked", ascending=False)
    return t


def contact_sheet(items, models, out_jpg, label, n=24, cols=6, tile=256):
    """Errors on images with true label `label`: most models wrong first, then the most confident mistakes
    (score rank within the split, averaged over the models)."""
    ranks = pd.concat([items[f"score_{m}"].rank(pct=True) for m in models], axis=1).mean(axis=1)
    err = items.assign(rank=ranks)[(items["label"] == label) & (items["n_wrong"] > 0)]
    err = err.sort_values(["n_wrong", "rank"], ascending=[False, label == 1]).head(n)
    font = ImageFont.load_default(size=14)
    rows = max(1, -(-len(err) // cols))
    caption = 40
    sheet = Image.new("RGB", (cols * tile, rows * (tile + caption) + 28), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(err.itertuples()):
        x, y = (k % cols) * tile, (k // cols) * (tile + caption)
        with Image.open(CROPS / r.file) as img:
            sheet.paste(img.convert("RGB").resize((tile, tile)), (x, y))
        wrong = ", ".join(SHORT.get(m, m) for m in models if getattr(r, f"wrong_{m}"))
        draw.text((x + 4, y + tile + 2), f"{r.item}  label {label}  bright {r.brightness:.0f}", fill="black", font=font)
        draw.text((x + 4, y + tile + 20), f"wrong: {wrong}", fill="firebrick", font=font)
    draw.text((4, sheet.height - 22), f"{len(err)} images. {CREDIT}", fill="black", font=font)
    sheet.save(out_jpg, quality=90)
    return len(err)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--variant", choices=sorted(VARIANT_DIRS), default="all", help="train variant of the models")
    ap.add_argument("--sheet-size", type=int, default=24, help="images per contact sheet")
    args = ap.parse_args(argv)
    if args.split == "test" and not unsealed():
        sys.exit("Refusing to run: the test set is sealed (TEST_UNSEALED=1 is not set). Analyse test only after "
                 "the one-off test run.")

    paths = pred_paths(args.split, args.variant)
    if not paths:
        sys.exit(f"No predictions found for split {args.split}, variant {args.variant}.")
    models = list(paths)
    preds = {m: pd.read_csv(p, encoding="utf-8-sig", dtype={"item": str, "street_id": str}) for m, p in paths.items()}
    items = combine(load_split(args.split), preds)
    items["brightness"] = brightness(items["file"])
    items["brightness_group"] = pd.qcut(items["brightness"], 4, labels=["Q1 (darkest)", "Q2", "Q3", "Q4 (brightest)"])
    items["obstacles"] = obstacles(items["item"].tolist())

    out = runlog.RUNS / "error_analysis" / f"{args.split}_{args.variant}"
    out.mkdir(parents=True, exist_ok=True)
    items.drop(columns="file").to_csv(out / "items.csv", index=False, encoding="utf-8-sig")
    t = tables(items, models)
    md = [f"# Error analysis: {args.split}, train variant {args.variant}", "",
          "Models: " + ", ".join(f"{MODEL_NAMES.get(m, m)} ({paths[m].relative_to(runlog.RUNS).as_posix()})"
                                 for m in models), ""]
    for name, df in t.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        md += [f"## {name}", "", df.to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    n_fn = contact_sheet(items, models, out / "sheet_fn.jpg", 1, n=args.sheet_size)
    n_fp = contact_sheet(items, models, out / "sheet_fp.jpg", 0, n=args.sheet_size)
    print(f"{len(items)} images, {len(models)} models; sheets: {n_fn} false negatives, {n_fp} false positives -> {out}")
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
