import sys
from pathlib import Path

import numpy as np
import torch

from hand_gestures.data import augment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_combined import CLASSES, own_folds  # noqa: E402


def test_augment_keeps_shape_and_empty_background():
    torch.manual_seed(0)
    images = torch.zeros(4, 1, 128, 128)
    images[:, :, 44:84, 44:84] = 0.2
    out = augment(images)
    assert out.shape == images.shape
    assert out[:, :, 0, 0].max() == 0
    assert 0.15 < out.max() < 0.25


def test_own_folds_test_everyone_and_validate_on_a_person_with_none():
    with_none, without = CLASSES.index("none"), 0
    own = {p: (None, np.array([with_none])) for p in ("M", "R1", "R2")}
    own["P1"] = (None, np.array([without]))
    result = own_folds(own)
    assert [test for test, _ in result] == ["M", "P1", "R1", "R2"]
    assert all(test != val and val != "P1" for test, val in result)
