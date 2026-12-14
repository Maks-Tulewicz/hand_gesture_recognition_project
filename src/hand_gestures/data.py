"""Loading the .npy files written by scripts/shard_creation_script.py."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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


def augment(images, max_angle=15.0, max_scale=0.15, max_shift=0.1, max_distance=0.15):
    """Randomly rotate, resize, shift and move closer or farther every image of a batch.

    The background stays 0. "Nearest" sampling never invents depth values on the hand edges.
    """
    n, device = images.shape[0], images.device

    def uniform(*shape):  # random numbers from -1 to 1
        return torch.rand(*shape, device=device) * 2 - 1

    angle = uniform(n) * math.radians(max_angle)
    scale = 1 + uniform(n) * max_scale
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle) * scale
    theta[:, 1, 0] = torch.sin(angle) * scale
    theta[:, 0, 1] = -theta[:, 1, 0]
    theta[:, :, 2] = uniform(n, 2) * max_shift * 2  # the image spans -1..1
    grid = F.affine_grid(theta, list(images.shape), align_corners=False)
    moved = F.grid_sample(images, grid, mode="nearest", align_corners=False)
    return moved * (1 + uniform(n, 1, 1, 1) * max_distance)
