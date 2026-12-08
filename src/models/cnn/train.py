"""Train ResNet-18 fine-tuning (owner: R4). Reads the config, loads train/val from the frozen split and logs one run
under runs/cnn/. Run from the repo root:
  python src/models/cnn/train.py [--config configs/models/cnn.yaml] [--subset {all,main}] [--set key=value ...]

One run = one setting. It writes config.yaml (with a training summary under `result`), pip_freeze.txt,
history.csv (one row per epoch), preds_val.csv, metrics_val.json, learning_curves.pdf (Vietnamese) and
learning_curves_en.pdf, model.pt (best epoch, not tracked by git), and one row of runs/cnn/tuning_log.csv.

Training: ImageNet ResNet-18, last layer replaced by one logit; BCEWithLogits with pos_weight = negatives/positives
of the train subset; AdamW with a lower learning rate for the backbone than for the head; cosine schedule over
`epochs`; early stopping on val macro-F1 at the threshold that is best on val (the rule used for the final model).
History rows: loss is the same weighted BCE that is optimised; accuracy and macro-F1 use threshold 0.5. Train
metrics are recomputed in eval mode at the end of each epoch, without augmentation.
"""
import argparse
import copy
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # src/ holds common.py

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from common import ROOT
from models.cnn.model import (AUGMENTATIONS, augmenter, build_model, count_parameters, file_md5, freeze,
                              normalize, resize_transform)
from models.data import ImageDataset, load_split
from models.eval import choose_threshold, compute_metrics
from models.plots import plot_learning_curves
from models.runlog import HistoryLogger, new_run

MODEL = "cnn"
NAME = "ResNet-18"
TUNED = ["image_size", "lr", "head_lr_mult", "weight_decay", "freeze_until", "augmentation", "dropout",
         "batch_size"]  # settings written to tuning_log.csv


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resized_images(df, image_size, workers=4):
    """uint8 tensor (N, 3, S, S) of the crops of df, in df order, resized like predict.py does."""
    loader = DataLoader(ImageDataset(df, resize_transform(image_size)), batch_size=64, num_workers=workers,
                        persistent_workers=False)
    return torch.cat([x for x, _, _ in loader])


@torch.no_grad()
def logits_of(model, images, device, batch_size=128):
    """Eval-mode logits (float32 on the CPU), no augmentation, full precision as in predict.py."""
    model.eval()
    out = [model(normalize(images[i:i + batch_size].to(device))).float().squeeze(1).cpu()
           for i in range(0, len(images), batch_size)]
    return torch.cat(out)


def summarise(logits, y, loss_fn):
    """(loss, accuracy, macro-F1 at 0.5, probabilities) for one split."""
    loss = float(loss_fn(logits, y.float()))
    prob = torch.sigmoid(logits).numpy().astype(float)
    m = compute_metrics(y.numpy(), prob, 0.5)
    return loss, m["accuracy"], m["macro_f1"], prob


def fit(cfg, train_df, val_df, run, cache=None):
    """Train on train_df and return one score per row of val_df (higher = Bị chặn): the val P(Bị chặn) of the
    best epoch, in val_df order. cache: optional dict reused across runs of one process (resized images)."""
    if cfg["augmentation"] not in AUGMENTATIONS:
        raise ValueError(f"unknown augmentation level {cfg['augmentation']!r}")
    if cfg.get("class_weight") != "balanced":
        raise ValueError("only class_weight: balanced is implemented")
    if cfg.get("optimizer") != "adamw":
        raise ValueError("only optimizer: adamw is implemented")
    if cfg.get("scheduler") != "cosine":
        raise ValueError("only scheduler: cosine is implemented")
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = cfg["image_size"]
    start = time.time()

    cache = {} if cache is None else cache
    for name, df in (("train", train_df), ("val", val_df)):
        key = (name, cfg["subset"] if name == "train" else "-", size)
        if key not in cache:
            cache[key] = resized_images(df, size, cfg.get("num_workers", 4))
    x_train = cache[("train", cfg["subset"], size)]
    x_val = cache[("val", "-", size)]
    y_train = torch.tensor(train_df["label"].to_numpy(), dtype=torch.long)
    y_val = torch.tensor(val_df["label"].to_numpy(), dtype=torch.long)
    assert len(x_train) == len(y_train) and len(x_val) == len(y_val)

    n_pos = int(y_train.sum())
    pos_weight = (len(y_train) - n_pos) / n_pos
    loss_cpu = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    loss_dev = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    model = build_model(cfg["pretrained"], cfg.get("dropout", 0.0))
    frozen = freeze(model, cfg.get("freeze_until"))
    model.to(device)
    n_total, n_trainable = count_parameters(model)
    head = [p for p in model.fc.parameters() if p.requires_grad]
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc.")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr"]},
                                   {"params": head, "lr": cfg["lr"] * cfg["head_lr_mult"]}],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    augment = augmenter(cfg["augmentation"], size)
    order = torch.Generator().manual_seed(cfg["seed"])

    history = HistoryLogger(run)
    best = {"score": -1.0, "epoch": 0, "state": None, "prob": None}
    stale = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for m in frozen:
            m.eval()
        lr = optimizer.param_groups[0]["lr"]
        perm = torch.randperm(len(x_train), generator=order)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:  # batch norm needs more than one image
                continue
            xb = x_train[idx].to(device, non_blocking=True)
            if augment is not None:
                xb = torch.stack([augment(x) for x in xb])
            xb, yb = normalize(xb), y_train[idx].to(device).float()
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_dev(model(xb).squeeze(1).float(), yb)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        tr_loss, tr_acc, tr_f1, _ = summarise(logits_of(model, x_train, device), y_train, loss_cpu)
        va_loss, va_acc, va_f1, va_prob = summarise(logits_of(model, x_val, device), y_val, loss_cpu)
        history.log(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, train_acc=tr_acc, val_acc=va_acc,
                    train_macro_f1=tr_f1, val_macro_f1=va_f1, lr=lr)
        y_np = y_val.numpy()
        score = compute_metrics(y_np, va_prob, choose_threshold(y_np, va_prob))["macro_f1"]
        print(f"epoch {epoch:2d}  train loss {tr_loss:.4f} f1@0.5 {tr_f1:.3f} | val loss {va_loss:.4f} "
              f"f1@0.5 {va_f1:.3f} f1@best-thr {score:.3f}", flush=True)
        if score > best["score"]:
            best = {"score": score, "epoch": epoch, "prob": va_prob,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            stale = 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break

    weights = run.dir / "model.pt"
    torch.save(best["state"], weights)
    cfg["result"] = {"best_epoch": best["epoch"], "epochs_run": epoch, "early_stop_val_macro_f1": best["score"],
                     "pos_weight": round(pos_weight, 6), "n_train": len(y_train), "n_train_pos": n_pos,
                     "params_total": n_total, "params_trainable": n_trainable,
                     "augmentation_params": copy.deepcopy(AUGMENTATIONS[cfg["augmentation"]]),
                     "weights": weights.name, "weights_md5": file_md5(weights),
                     "seconds": round(time.time() - start, 1), "device": str(device)}
    return best["prob"]


def run_config(cfg, cache=None):
    """Train one setting end to end; return (run, val metrics)."""
    train_df, val_df = load_split("train", cfg["subset"]), load_split("val")
    run = new_run(MODEL)
    run.save_config(cfg)
    score = fit(cfg, train_df, val_df, run, cache)
    run.save_config(cfg)  # again, now with the training summary under `result`
    metrics = run.save_val_results(val_df, score)
    run.log_tuning({"subset": cfg["subset"], **{k: cfg.get(k) for k in TUNED},
                    "best_epoch": cfg["result"]["best_epoch"], "threshold": metrics["threshold"],
                    "val_macro_f1": metrics["macro_f1"], "val_pr_auc": metrics["pr_auc"],
                    "val_recall_1": metrics["recall_1"], "val_precision_1": metrics["precision_1"]})
    history = run.dir / "history.csv"
    plot_learning_curves(history, run.dir / "learning_curves.pdf", model=NAME)
    plot_learning_curves(history, run.dir / "learning_curves_en.pdf", model=NAME, lang="en")
    print(f"{run.dir}: val macro-F1 {metrics['macro_f1']:.3f}, PR-AUC {metrics['pr_auc']:.3f}, "
          f"threshold {metrics['threshold']:.4f}, best epoch {cfg['result']['best_epoch']}")
    return run, metrics


def parse_set(pairs):
    """["lr=3e-4", "freeze_until=layer1"] -> {"lr": 0.0003, "freeze_until": "layer1"} (values parsed as YAML)."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def load_config(path, subset=None, overrides=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    unknown = set(overrides or {}) - set(cfg)
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    cfg.update(overrides or {})
    cfg["subset"] = subset or cfg["subset"]
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "models" / f"{MODEL}.yaml")
    ap.add_argument("--subset", choices=["all", "main"], help="overrides the config")
    ap.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config values, e.g. lr=3e-4")
    args = ap.parse_args()
    run_config(load_config(args.config, args.subset, parse_set(args.set)))


if __name__ == "__main__":
    main()
