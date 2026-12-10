"""Train a Logistic or MLP head on cached CLIP train/validation embeddings (R5)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from common import ROOT
from models.clip_probe.model import build_head, file_md5, trainval_embeddings
from models.data import load_split
from models.eval import choose_threshold
from models.plots import plot_learning_curves
from models.runlog import HistoryLogger, new_run

MODEL = "clip_probe"
CONFIG = ROOT / "configs" / "models" / f"{MODEL}.yaml"
HEAD_NAMES = {"logistic": "CLIP + Logistic", "mlp": "CLIP + MLP"}


def load_config(path, subset=None, head=None):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["subset"] = subset or cfg["subset"]
    cfg["head"] = head or cfg["head"]
    return cfg


def device_for(cfg):
    torch.set_num_threads(cfg["cpu_threads"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_config(cfg, embeddings, purpose="single"):
    train = load_split("train", cfg["subset"])
    val = load_split("val")
    embedding_items, vectors = embeddings
    device = device_for(cfg)
    train_index = embedding_items.get_indexer(train["item"])
    val_index = embedding_items.get_indexer(val["item"])
    if (train_index < 0).any() or (val_index < 0).any():
        raise ValueError("an item in the frozen train/validation split has no embedding")
    train_x, val_x = vectors[train_index].to(device), vectors[val_index].to(device)
    train_y = torch.tensor(train["label"].to_numpy(), dtype=torch.float32, device=device)
    val_y = torch.tensor(val["label"].to_numpy(), dtype=torch.float32, device=device)

    torch.manual_seed(cfg["seed"])
    head = build_head(cfg, train_x.shape[1]).to(device)
    optimiser = torch.optim.Adam(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    positives = int(train_y.sum().item())
    if not 0 < positives < len(train_y):
        raise ValueError("training requires both label classes")
    weight = (len(train_y) - positives) / positives
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    batches = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg["batch_size"], shuffle=True)
    train_labels, val_labels = train_y.cpu().numpy(), val_y.cpu().numpy()

    run = new_run(MODEL)
    logger = HistoryLogger(run)
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        head.train()
        for features, labels in batches:
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(head(features).squeeze(1), labels)
            loss.backward()
            optimiser.step()

        head.eval()
        with torch.inference_mode():
            train_logits = head(train_x).squeeze(1)
            val_logits = head(val_x).squeeze(1)
            train_score = train_logits.sigmoid().cpu().numpy().astype(float)
            val_score = val_logits.sigmoid().cpu().numpy().astype(float)
            train_loss = loss_fn(train_logits, train_y).item()
            val_loss = loss_fn(val_logits, val_y).item()
        threshold = choose_threshold(val_labels, val_score)
        train_pred, val_pred = train_score >= threshold, val_score >= threshold
        val_f1 = f1_score(val_labels, val_pred, average="macro")
        logger.log(epoch=epoch, lr=cfg["lr"], train_loss=train_loss, val_loss=val_loss,
                   train_acc=accuracy_score(train_labels, train_pred), val_acc=accuracy_score(val_labels, val_pred),
                   train_macro_f1=f1_score(train_labels, train_pred, average="macro"), val_macro_f1=val_f1)
        if val_f1 > best_f1:
            best_f1, best_epoch, best_threshold, best_score = val_f1, epoch, threshold, val_score
            torch.save(head.state_dict(), run.dir / "head.pt")
        if epoch - best_epoch >= cfg["patience"]:
            break

    metrics = run.save_val_results(val, best_score, threshold=best_threshold)
    result = {"best_epoch": best_epoch, "epochs_run": epoch, "train_count": len(train),
              "train_positives": positives, "pos_weight": weight, "embedding_dim": train_x.shape[1],
              "head_params": sum(param.numel() for param in head.parameters()),
              "weights": "head.pt", "weights_md5": file_md5(run.dir / "head.pt")}
    name = HEAD_NAMES[cfg["head"]]
    for lang, filename in (("vi", "learning_curves.pdf"), ("en", "learning_curves_en.pdf")):
        plot_learning_curves(logger.path, run.dir / filename, model=name, lang=lang)
    run.save_config({**cfg, "purpose": purpose, "result": result})
    run.log_tuning({"purpose": purpose, "subset": cfg["subset"], "head": cfg["head"], "seed": cfg["seed"],
                    "lr": cfg["lr"], "weight_decay": cfg["weight_decay"],
                    "hidden": cfg["mlp"]["hidden"] if cfg["head"] == "mlp" else None,
                    "dropout": cfg["mlp"]["dropout"] if cfg["head"] == "mlp" else None,
                    "best_epoch": best_epoch, "threshold": best_threshold,
                    "val_macro_f1": metrics["macro_f1"], "val_pr_auc": metrics["pr_auc"]})
    print(f"{run.dir.name} {cfg['subset']} {name}: val macro-F1 {metrics['macro_f1']:.3f}, "
          f"PR-AUC {metrics['pr_auc']:.3f} (epoch {best_epoch}/{epoch})", flush=True)
    return run, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--subset", choices=("all", "main"))
    parser.add_argument("--head", choices=HEAD_NAMES)
    parser.add_argument("--embed-only", action="store_true", help="prepare only the shared train/val embedding cache")
    args = parser.parse_args()
    cfg = load_config(args.config, args.subset, args.head)
    embeddings = trainval_embeddings(cfg, device_for(cfg))
    if not args.embed_only:
        run_config(cfg, embeddings)


if __name__ == "__main__":
    main()
