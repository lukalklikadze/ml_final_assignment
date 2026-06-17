"""Generate a Kaggle submission CSV from a trained checkpoint.

Example::

    python -m src.predict --checkpoint artifacts/resnet_mini_best.pt \
        --test data/test.csv --out submission.csv
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import load_test_images
from .models import build_model
from .utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test", required=True, help="Path to the unlabeled test.csv.")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--tta", action="store_true", help="Average logits with a horizontal flip.")
    args = ap.parse_args()

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], dropout=cfg.get("dropout", 0.3)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = load_test_images(args.test)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    preds = []
    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            logits = model(images)
            if args.tta:
                logits = logits + model(torch.flip(images, dims=[3]))
            preds.append(logits.argmax(1).cpu())
    preds = torch.cat(preds).numpy()

    # example_submission.csv for this competition is a single "emotion" column
    # (header + one prediction per row, no ImageId). We match that exactly.
    submission = pd.DataFrame({"emotion": preds})
    submission.to_csv(args.out, index=False)
    print(f"Wrote {len(preds)} predictions to {args.out}")
    print("NOTE: open example_submission.csv once and confirm the column layout matches.")


if __name__ == "__main__":
    main()
