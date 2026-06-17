"""W&B hyper-parameter sweep helper.

This builds a sweep config programmatically and starts an agent.  It reuses the
same training code path as ``src.train`` by importing and calling its pieces, so
sweep runs land in the same project and are grouped by architecture.

Typical usage (from a notebook or shell)::

    # 1. create the sweep
    python -m src.sweep --create --model baseline_cnn --data data/icml_face_data.csv
    # -> prints a SWEEP_ID

    # 2. run N trials
    python -m src.sweep --agent SWEEP_ID --data data/icml_face_data.csv --count 15
"""

from __future__ import annotations

import argparse
import sys


def build_sweep_config(model: str, project: str) -> dict:
    return {
        "method": "bayes",
        "metric": {"name": "val_acc", "goal": "maximize"},
        "name": f"sweep-{model}",
        "parameters": {
            "model": {"value": model},
            "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 5e-3},
            "batch_size": {"values": [64, 128, 256]},
            "weight_decay": {"distribution": "log_uniform_values", "min": 1e-6, "max": 1e-3},
            "optimizer": {"values": ["adam", "adamw", "sgd"]},
            "dropout": {"values": [0.2, 0.3, 0.4, 0.5]},
            "label_smoothing": {"values": [0.0, 0.05, 0.1]},
            "scheduler": {"values": ["cosine", "plateau"]},
            "augment": {"values": [True, False]},
            "epochs": {"value": 30},
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--agent", type=str, default=None, help="Sweep ID to run an agent for.")
    ap.add_argument("--model", default="baseline_cnn")
    ap.add_argument("--data", required=True)
    ap.add_argument("--project", default="fer2013-representation-learning")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--count", type=int, default=15)
    args = ap.parse_args()

    import wandb

    if args.create:
        sweep_id = wandb.sweep(build_sweep_config(args.model, args.project),
                               project=args.project, entity=args.entity)
        print(f"SWEEP_ID={sweep_id}")
        return

    if args.agent:
        from .train import build_optimizer, build_scheduler, merge_config  # noqa: F401

        def _trial():
            # Each agent trial: wandb provides the sampled config.
            import torch
            import torch.nn as nn

            from .data import CLASS_NAMES, build_dataloaders
            from .engine import evaluate, train_one_epoch
            from .models import build_model, count_parameters
            from .utils import get_device, set_seed

            # Group every trial under the architecture name so the sweep runs
            # line up with the §6 training runs (MLflow-style). group must be
            # passed at init time -- it is read-only afterwards.
            run = wandb.init(group=args.model)
            cfg = dict(run.config)
            cfg.setdefault("weight_decay", 1e-4)
            cfg.setdefault("grad_clip", 5.0)
            cfg.setdefault("seed", 42)
            set_seed(cfg["seed"])
            device = get_device()

            train_loader, val_loader = build_dataloaders(
                args.data, batch_size=cfg["batch_size"], augment=cfg["augment"], seed=cfg["seed"]
            )
            model = build_model(cfg["model"], dropout=cfg.get("dropout", 0.3)).to(device)
            run.summary["n_params"] = count_parameters(model)

            criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
            optimizer = build_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"], cfg["weight_decay"])
            scheduler = build_scheduler(cfg.get("scheduler", "cosine"), optimizer, cfg["epochs"])

            best = 0.0
            for epoch in range(1, cfg["epochs"] + 1):
                tr = train_one_epoch(model, train_loader, optimizer, criterion, device, cfg["grad_clip"])
                ev = evaluate(model, val_loader, criterion, device)
                if scheduler is not None:
                    scheduler.step(ev["val_acc"]) if cfg.get("scheduler") == "plateau" else scheduler.step()
                run.log({
                    "epoch": epoch,
                    "train_loss": tr["train_loss"], "train_acc": tr["train_acc"],
                    "val_loss": ev["val_loss"], "val_acc": ev["val_acc"],
                    "val_macro_f1": ev["val_macro_f1"],
                    "generalization_gap": tr["train_acc"] - ev["val_acc"],
                    "grad_norm": tr["grad_norm"],
                }, step=epoch)
                best = max(best, ev["val_acc"])
            run.summary["best_val_acc"] = best
            run.finish()

        wandb.agent(args.agent, function=_trial, count=args.count,
                    project=args.project, entity=args.entity)
        return

    ap.error("Pass either --create or --agent SWEEP_ID")


if __name__ == "__main__":
    sys.exit(main())
