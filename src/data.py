"""Data loading for the FER2013 facial-expression dataset.

The Kaggle competition ships the data in a few forms:

* ``icml_face_data.csv`` -- columns ``emotion``, ``Usage`` (Training /
  PublicTest / PrivateTest) and ``pixels``.  This is the most convenient file
  because the official train/val/test split is already encoded in ``Usage``.
* ``train.csv``           -- columns ``emotion`` and ``pixels``.
* ``test.csv``            -- only ``pixels`` (the leaderboard inputs).

This module hides those differences behind :func:`build_dataloaders` so the
training code never has to care which file it was given.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_SIZE = 48
NUM_CLASSES = 7
CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# Mean / std of the FER2013 pixel intensities (computed on the training split,
# scaled to [0, 1]).  Hard-coding them keeps train / val / test consistent.
FER_MEAN = 0.5077
FER_STD = 0.2550


def _pixels_to_array(pixel_strings: pd.Series) -> np.ndarray:
    """Convert the space-separated ``pixels`` column into a ``(N, 48, 48)`` array."""
    arr = np.array(
        [np.fromstring(p, dtype=np.uint8, sep=" ") for p in pixel_strings],
        dtype=np.uint8,
    )
    return arr.reshape(-1, IMG_SIZE, IMG_SIZE)


class FERDataset(Dataset):
    """In-memory FER2013 dataset.

    Parameters
    ----------
    images:
        ``(N, 48, 48)`` uint8 array.
    labels:
        ``(N,)`` int array, or ``None`` for the unlabeled test set.
    transform:
        torchvision transform applied to each ``PIL``-like single-channel image.
    """

    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray], transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        # Shape (1, 48, 48) float tensor in [0, 1] before transforms.
        img = self.images[idx].astype(np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)
        if self.transform is not None:
            img = self.transform(img)
        if self.labels is None:
            return img
        return img, int(self.labels[idx])


def _build_transforms(augment: bool) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform).

    Augmentation is intentionally mild: random horizontal flips and small
    crops/rotations.  Faces are roughly centred, so aggressive geometric
    augmentation hurts more than it helps on FER2013.
    """
    normalize = transforms.Normalize(mean=[FER_MEAN], std=[FER_STD])

    eval_tf = transforms.Compose([normalize])

    if augment:
        train_tf = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.RandomResizedCrop(
                    IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True
                ),
                normalize,
            ]
        )
    else:
        train_tf = eval_tf
    return train_tf, eval_tf


def _load_raw(data_path: str):
    """Load whatever CSV we were given and return train/val/test frames.

    Returns a dict with keys ``train`` / ``val`` / ``test`` mapping to
    ``(images, labels)`` tuples.  ``labels`` is ``None`` for an unlabeled test
    set.  ``val`` and ``test`` may be ``None`` if the file does not contain them.
    """
    df = pd.read_csv(data_path)
    # Some versions of icml_face_data.csv ship column names with leading spaces
    # (e.g. " pixels", " Usage"). Strip + lowercase so lookups are robust.
    df.columns = [c.strip() for c in df.columns]
    cols = {c.lower(): c for c in df.columns}

    out = {"train": None, "val": None, "test": None}

    if "usage" in cols:
        # icml_face_data.csv -- has the official split.
        usage = cols["usage"]
        emo = cols["emotion"]
        pix = cols["pixels"]
        train_df = df[df[usage] == "Training"]
        val_df = df[df[usage] == "PublicTest"]
        test_df = df[df[usage] == "PrivateTest"]
        out["train"] = (_pixels_to_array(train_df[pix]), train_df[emo].to_numpy())
        out["val"] = (_pixels_to_array(val_df[pix]), val_df[emo].to_numpy())
        out["test"] = (_pixels_to_array(test_df[pix]), test_df[emo].to_numpy())
    elif "emotion" in cols:
        # train.csv -- labeled, but no split. Caller splits it.
        out["train"] = (_pixels_to_array(df[cols["pixels"]]), df[cols["emotion"]].to_numpy())
    else:
        # test.csv -- unlabeled leaderboard inputs.
        out["test"] = (_pixels_to_array(df[cols["pixels"]]), None)
    return out


def build_dataloaders(
    data_path: str,
    batch_size: int = 128,
    augment: bool = True,
    val_split: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
):
    """Build train / val dataloaders from a labeled CSV.

    Works with either ``icml_face_data.csv`` (uses the official PublicTest as
    validation) or ``train.csv`` (carves out ``val_split`` as validation).
    """
    raw = _load_raw(data_path)
    if raw["train"] is None:
        raise ValueError(f"{data_path} has no labeled training data.")

    train_tf, eval_tf = _build_transforms(augment)

    train_imgs, train_labels = raw["train"]

    if raw["val"] is not None:
        val_imgs, val_labels = raw["val"]
    else:
        # Deterministic stratified-ish split from the single training file.
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(train_imgs))
        n_val = int(len(idx) * val_split)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
        val_imgs, val_labels = train_imgs[val_idx], train_labels[val_idx]
        train_imgs, train_labels = train_imgs[train_idx], train_labels[train_idx]

    train_ds = FERDataset(train_imgs, train_labels, transform=train_tf)
    val_ds = FERDataset(val_imgs, val_labels, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def compute_class_weights(data_path: str) -> torch.Tensor:
    """Inverse-frequency class weights -- FER2013 is heavily imbalanced
    (Disgust has ~10x fewer samples than Happy)."""
    raw = _load_raw(data_path)
    _, labels = raw["train"]
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float32)
    weights = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


def load_test_images(data_path: str):
    """Load the unlabeled leaderboard ``test.csv`` images for prediction."""
    raw = _load_raw(data_path)
    if raw["test"] is None:
        raise ValueError(f"{data_path} contains no test images.")
    images, _ = raw["test"]
    _, eval_tf = _build_transforms(augment=False)
    return FERDataset(images, None, transform=eval_tf)
