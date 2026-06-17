"""Forward / backward sanity checks discussed in the lectures.

Run these *before* committing GPU-hours to a full training run.  They catch the
most common silent bugs:

* **Forward shape check** -- the model maps ``(B,1,48,48) -> (B,7)``.
* **Initial-loss check**  -- a freshly initialised classifier should output a
  loss close to ``ln(num_classes) = ln(7) ~= 1.945``.  A wildly different value
  means the head or the loss is mis-wired.
* **Backward / gradient-flow check** -- after one ``loss.backward()`` every
  trainable parameter must have a finite, non-zero-ish gradient.  Dead layers
  (all-zero grads) or NaNs show up here.
* **Overfit-a-single-batch check** -- a correct model with enough capacity must
  drive the loss on one tiny batch to ~0.  If it cannot, the architecture or
  optimisation is broken, no amount of data will help.

Usage::

    python -m src.sanity --model baseline_cnn --data data/icml_face_data.csv
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn

from .data import NUM_CLASSES, build_dataloaders
from .models import build_model, count_parameters


def forward_shape_check(model, device) -> bool:
    model.eval()
    x = torch.randn(4, 1, 48, 48, device=device)
    with torch.no_grad():
        out = model(x)
    ok = tuple(out.shape) == (4, NUM_CLASSES)
    print(f"[forward]   output shape = {tuple(out.shape)} (expected (4, {NUM_CLASSES}))  -> {'OK' if ok else 'FAIL'}")
    return ok


def initial_loss_check(model, device, tol=0.5) -> bool:
    model.eval()
    x = torch.randn(256, 1, 48, 48, device=device)
    y = torch.randint(0, NUM_CLASSES, (256,), device=device)
    with torch.no_grad():
        loss = nn.CrossEntropyLoss()(model(x), y).item()
    expected = math.log(NUM_CLASSES)
    ok = abs(loss - expected) < tol
    print(f"[init-loss] loss = {loss:.4f} (expected ~= {expected:.4f})  -> {'OK' if ok else 'WARN'}")
    return ok


def gradient_flow_check(model, device) -> bool:
    model.train()
    x = torch.randn(16, 1, 48, 48, device=device)
    y = torch.randint(0, NUM_CLASSES, (16,), device=device)
    model.zero_grad()
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()

    dead, nan = [], []
    for name, p in model.named_parameters():
        if p.grad is None:
            dead.append(name)
        elif torch.isnan(p.grad).any():
            nan.append(name)
        elif p.grad.abs().sum().item() == 0.0:
            dead.append(name)
    ok = not dead and not nan
    if dead:
        print(f"[backward]  layers with no/zero gradient: {dead[:5]}{' ...' if len(dead) > 5 else ''}")
    if nan:
        print(f"[backward]  layers with NaN gradient: {nan[:5]}")
    print(f"[backward]  gradient flow over all params  -> {'OK' if ok else 'FAIL'}")
    return ok


def overfit_single_batch(model, loader, device, steps=200, target_loss=0.05) -> bool:
    """Try to memorise one batch. Loss should collapse toward ~0."""
    model.train()
    images, targets = next(iter(loader))
    images, targets = images[:32].to(device), targets[:32].to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    first, last = None, None
    for i in range(steps):
        opt.zero_grad()
        loss = crit(model(images), targets)
        loss.backward()
        opt.step()
        if i == 0:
            first = loss.item()
        last = loss.item()
    ok = last < target_loss
    print(f"[overfit]   loss {first:.4f} -> {last:.4f} over {steps} steps  -> {'OK' if ok else 'WARN (cannot memorise one batch)'}")
    return ok


def run_all(model_name: str, data_path: str | None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    model = build_model(model_name).to(device)
    print(f"Model: {model_name}  |  trainable params: {count_parameters(model):,}\n")

    results = {
        "forward": forward_shape_check(model, device),
        "init_loss": initial_loss_check(model, device),
        "backward": gradient_flow_check(model, device),
    }
    if data_path:
        loader, _ = build_dataloaders(data_path, batch_size=64, augment=False, num_workers=0)
        results["overfit"] = overfit_single_batch(model, loader, device)
    else:
        print("[overfit]   skipped (no --data given)")

    print("\nSummary:", {k: ("OK" if v else "CHECK") for k, v in results.items()})
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Forward/backward sanity checks.")
    ap.add_argument("--model", default="baseline_cnn")
    ap.add_argument("--data", default=None, help="Path to a labeled CSV for the overfit check.")
    args = ap.parse_args()
    run_all(args.model, args.data)
