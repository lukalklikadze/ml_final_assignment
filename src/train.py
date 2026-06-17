"""Main training entry point.

Trains a single architecture defined by a YAML config (with optional CLI
overrides) and logs everything to Weights & Biases.  Each architecture gets its
own W&B *group* and each run is named so the dashboard mirrors an MLflow-style
layout: one experiment (project) -> grouped runs (architectures) -> individual
runs (hyper-parameter settings).

Example::

    python -m src.train --config configs/baseline_cnn.yaml \
        --data data/icml_face_data.csv --epochs 40
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime

import torch
import torch.nn as nn

from .data import CLASS_NAMES, build_dataloaders, compute_class_weights
from .engine import evaluate, train_one_epoch
from .models import build_model, count_parameters
from .utils import get_device, load_config, log_confusion_matrix, set_seed


def parse_args():
    ap = argparse.ArgumentParser(description="Train a FER2013 model with W&B logging.")
    ap.add_argument("--config", required=True, help="Path to a YAML config.")
    ap.add_argument("--data", required=True, help="Path to labeled CSV (icml_face_data.csv or train.csv).")
    # CLI overrides (take precedence over the YAML file).
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--weight_decay", type=float, default=None)
    ap.add_argument("--optimizer", type=str, default=None)
    ap.add_argument("--augment", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--label_smoothing", type=float, default=None)
    ap.add_argument("--use_class_weights", type=lambda s: s.lower() == "true", default=None)
    ap.add_argument("--scheduler", type=str, default=None, help="none | cosine | plateau")
    ap.add_argument("--grad_clip", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--wandb_project", type=str, default="fer2013-representation-learning")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--no_wandb", action="store_true", help="Disable W&B (offline debugging).")
    ap.add_argument("--out_dir", type=str, default="artifacts")
    return ap.parse_args()


def merge_config(cfg: dict, args) -> dict:
    """Apply CLI overrides on top of the YAML config."""
    overridable = [
        "epochs", "lr", "batch_size", "weight_decay", "optimizer", "augment",
        "dropout", "label_smoothing", "use_class_weights", "scheduler",
        "grad_clip", "seed",
    ]
    for key in overridable:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val
    # Defaults for anything still missing.
    cfg.setdefault("epochs", 40)
    cfg.setdefault("lr", 1e-3)
    cfg.setdefault("batch_size", 128)
    cfg.setdefault("weight_decay", 1e-4)
    cfg.setdefault("optimizer", "adam")
    cfg.setdefault("augment", True)
    cfg.setdefault("label_smoothing", 0.0)
    cfg.setdefault("use_class_weights", False)
    cfg.setdefault("scheduler", "cosine")
    cfg.setdefault("grad_clip", 5.0)
    cfg.setdefault("seed", 42)
    return cfg


def build_optimizer(name, params, lr, weight_decay):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unknown optimizer '{name}'")


def build_scheduler(name, optimizer, epochs):
    name = (name or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    return None


def main():
    args = parse_args()
    cfg = merge_config(load_config(args.config), args)
    set_seed(cfg["seed"])
    device = get_device()

    arch = cfg["model"]
    run_name = args.run_name or f"{arch}-lr{cfg['lr']}-bs{cfg['batch_size']}-{datetime.now():%H%M%S}"

    # ----- W&B init: project = experiment, group = architecture ------------- #
    use_wandb = not args.no_wandb
    wandb_run = None
    if use_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=arch,                 # all runs of an architecture grouped together
            job_type="train",
            name=run_name,
            config=cfg,
        )

    # ----- Data ------------------------------------------------------------- #
    train_loader, val_loader = build_dataloaders(
        args.data,
        batch_size=cfg["batch_size"],
        augment=cfg["augment"],
        seed=cfg["seed"],
    )

    # ----- Model ------------------------------------------------------------ #
    model = build_model(arch, dropout=cfg.get("dropout", 0.3)).to(device)
    n_params = count_parameters(model)
    print(f"{arch}: {n_params:,} trainable params on {device}")
    if use_wandb:
        wandb_run.summary["n_params"] = n_params
        wandb.watch(model, log="gradients", log_freq=100)  # backward inspection

    # ----- Loss / optim / sched -------------------------------------------- #
    class_weights = None
    if cfg["use_class_weights"]:
        class_weights = compute_class_weights(args.data).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg["label_smoothing"])
    optimizer = build_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
    scheduler = build_scheduler(cfg["scheduler"], optimizer, cfg["epochs"])

    os.makedirs(args.out_dir, exist_ok=True)
    best_acc, best_path = 0.0, os.path.join(args.out_dir, f"{run_name}_best.pt")

    # ----- Training loop ---------------------------------------------------- #
    for epoch in range(1, cfg["epochs"] + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, cfg["grad_clip"])
        ev = evaluate(model, val_loader, criterion, device)

        if scheduler is not None:
            if cfg["scheduler"].lower() == "plateau":
                scheduler.step(ev["val_acc"])
            else:
                scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # The train-minus-val gap is the headline number for the
        # under/over-fitting analysis.
        gen_gap = tr["train_acc"] - ev["val_acc"]

        print(
            f"epoch {epoch:3d} | train_loss {tr['train_loss']:.4f} acc {tr['train_acc']:.4f} "
            f"| val_loss {ev['val_loss']:.4f} acc {ev['val_acc']:.4f} f1 {ev['val_macro_f1']:.4f} "
            f"| gap {gen_gap:+.3f} | gnorm {tr['grad_norm']:.2f}"
        )

        if use_wandb:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "train_loss": tr["train_loss"],
                    "train_acc": tr["train_acc"],
                    "val_loss": ev["val_loss"],
                    "val_acc": ev["val_acc"],
                    "val_macro_f1": ev["val_macro_f1"],
                    "generalization_gap": gen_gap,
                    "grad_norm": tr["grad_norm"],
                    "lr": current_lr,
                },
                step=epoch,
            )

        if ev["val_acc"] > best_acc:
            best_acc = ev["val_acc"]
            torch.save({"model": model.state_dict(), "config": cfg, "val_acc": best_acc}, best_path)

    # ----- Final logging ---------------------------------------------------- #
    final_eval = evaluate(model, val_loader, criterion, device)
    if use_wandb:
        log_confusion_matrix(wandb_run, final_eval["confusion_matrix"], CLASS_NAMES)
        wandb_run.summary["best_val_acc"] = best_acc
        wandb_run.summary["final_val_macro_f1"] = final_eval["val_macro_f1"]
        # Save the best checkpoint as a versioned artifact.
        import wandb

        art = wandb.Artifact(f"{arch}-model", type="model")
        art.add_file(best_path)
        wandb_run.log_artifact(art)
        wandb_run.finish()

    print(f"\nBest val accuracy: {best_acc:.4f}  (checkpoint: {best_path})")


if __name__ == "__main__":
    main()
