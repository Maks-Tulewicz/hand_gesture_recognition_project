"""Quick checks on synthetic data, so they run anywhere without the real dataset."""

import json

import numpy as np
import pytest
import torch
import yaml

from hand_gestures.data import load_split
from hand_gestures.models import BaselineCNN
from hand_gestures.train import main

CLASSES = {"a": 0, "b": 1, "l": 2, "v": 3, "f": 4, "y": 5}


@pytest.fixture
def data_dir(tmp_path):
    """Files with the same layout and types as the real shards, sorted by class."""
    path = tmp_path / "shards"
    path.mkdir()
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        labels = np.repeat(np.arange(6, dtype=np.uint16), 4)
        images = rng.integers(0, 3300, (len(labels), 1, 128, 128), dtype=np.uint16)
        np.save(path / f"{split}_data.npy", images)
        np.save(path / f"{split}_labels.npy", labels)
    (path / "class_mapping.json").write_text(json.dumps(CLASSES))
    return path


def test_baseline_has_same_parameter_count_as_keras_model():
    model = BaselineCNN(num_classes=6)
    assert sum(p.numel() for p in model.parameters()) == 3_267_462
    assert model(torch.zeros(2, 1, 128, 128)).shape == (2, 6)


def test_load_split_scales_values(data_dir):
    images, labels = load_split(data_dir, "train", depth_scale_mm=4000.0).tensors
    assert images.dtype == torch.float32
    assert images.shape == (24, 1, 128, 128)
    assert 0.0 <= images.min() and images.max() <= 1.0
    assert labels.dtype == torch.int64


def test_limit_draws_from_more_than_one_class(data_dir):
    _, labels = load_split(data_dir, "train", 4000.0, limit=12, seed=1).tensors
    assert len(labels) == 12
    assert len(labels.unique()) > 1


def run_training(tmp_path, data_dir, *extra):
    config = {
        "run_name": "smoke",
        "data_dir": str(data_dir),
        "model": "baseline_cnn",
        "depth_scale_mm": 4000.0,
        "epochs": 2,
        "batch_size": 8,
        "learning_rate": 0.001,
        "seed": 42,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return main(
        ["--config", str(config_path), "--output-dir", str(tmp_path / "out"), "--device", "cpu"]
        + list(extra)
    )


def test_training_writes_all_results_without_touching_test_set(tmp_path, data_dir):
    run_dir = run_training(tmp_path, data_dir)
    for name in ("config.yaml", "history.csv", "curves.png", "best_model.pt", "metrics.json"):
        assert (run_dir / name).exists()

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert "test" not in metrics
    assert np.array(metrics["val"]["confusion_matrix"]).shape == (6, 6)

    checkpoint = torch.load(run_dir / "best_model.pt", weights_only=True)
    assert checkpoint["depth_scale_mm"] == 4000.0
    assert checkpoint["class_mapping"] == CLASSES


def test_test_set_is_scored_only_on_request(tmp_path, data_dir):
    run_dir = run_training(tmp_path, data_dir, "--test")
    assert "test" in json.loads((run_dir / "metrics.json").read_text())


def test_same_seed_gives_same_results(tmp_path, data_dir):
    def val_metrics(subdir):
        (tmp_path / subdir).mkdir()
        run_dir = run_training(tmp_path / subdir, data_dir)
        return json.loads((run_dir / "metrics.json").read_text())["val"]

    assert val_metrics("first") == val_metrics("second")
