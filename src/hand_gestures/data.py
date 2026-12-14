"""Loading the .npy files written by scripts/shard_creation_script.py."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset


def load_class_mapping(data_dir: Path) -> dict[str, int]:
    path = data_dir / "class_mapping.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run this command from the repository root and make sure the "
            "data exists (scripts/shard_creation_script.py creates it locally, "
            "colab_bundle.zip provides it on Colab)."
        )
    with open(path) as f:
        return json.load(f)


def load_split(
    data_dir: Path, split: str, depth_scale_mm: float, limit: int | None = None, seed: int = 0
) -> TensorDataset:
    """Return (images, labels) for one split, with images as float32 in [N, 1, H, W] order."""
    images = np.load(data_dir / f"{split}_data.npy")
    labels = np.load(data_dir / f"{split}_labels.npy")

    if limit is not None and limit < len(images):
        # Files are sorted by class, so taking the first N would return only one class.
        keep = np.random.default_rng(seed).permutation(len(images))[:limit]
        images, labels = images[keep], labels[keep]

    return TensorDataset(
        torch.from_numpy(images.astype(np.float32) / depth_scale_mm),
        torch.from_numpy(labels.astype(np.int64)),
    )
