"""Training / evaluation loops and metric helpers."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score


@torch.no_grad()
def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def train_one_epoch(model, loader, optimizer, criterion, device, grad_clip=None) -> Dict[str, float]:
    model.train()
    running_loss, running_acc, n = 0.0, 0.0, 0
    total_grad_norm = 0.0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()

        # Backward sanity signal: track the global gradient norm so we can spot
        # vanishing / exploding gradients on the W&B dashboard.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), grad_clip if grad_clip else float("inf")
        )
        total_grad_norm += grad_norm.item()

        optimizer.step()

        bs = images.size(0)
        running_loss += loss.item() * bs
        running_acc += _accuracy(logits, targets) * bs
        n += bs

    return {
        "train_loss": running_loss / n,
        "train_acc": running_acc / n,
        "grad_norm": total_grad_norm / len(loader),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> Dict[str, object]:
    model.eval()
    running_loss, n = 0.0, 0
    all_preds, all_targets = [], []

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_preds.append(logits.argmax(1).cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    acc = float((preds == targets).mean())
    macro_f1 = float(f1_score(targets, preds, average="macro"))
    cm = confusion_matrix(targets, preds)

    return {
        "val_loss": running_loss / n,
        "val_acc": acc,
        "val_macro_f1": macro_f1,
        "confusion_matrix": cm,
        "preds": preds,
        "targets": targets,
    }
