"""The live preprocessing must follow the training rule from scripts/shard_creation_script.py:
keep every pixel within SLAB_MM of the nearest point of the hand, nothing closer is dropped."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from live_kinect import SLAB_MM, preprocess


def synthetic_frame():
    """Wall at 1500 mm, an elliptic hand at 700-764 mm (rows 120-280, columns 270-370) with a
    forearm going from 760 mm down to 959 mm below it, a noise blob closer than the hand and a few
    invalid pixels."""
    frame = np.full((480, 640), 1500, np.uint16)
    yy, xx = np.mgrid[0:480, 0:640]
    hand = (xx - 320) ** 2 / 50**2 + (yy - 200) ** 2 / 80**2 <= 1
    frame[hand] = (700 + (yy[hand] - 120) * 0.4).astype(np.uint16)
    arm = (np.abs(xx - 320) < 30) & (yy >= 280)
    frame[arm] = (760 + (yy[arm] - 280)).astype(np.uint16)
    frame[10:13, 10:13] = 500
    frame[::97, ::89] = 0
    return frame


def test_slab_starts_at_the_nearest_point_of_the_hand():
    resized, (x, y, w, h), near = preprocess(synthetic_frame(), "stretch", 0.0)

    assert near == 700
    assert resized[resized > 0].min() == 700  # the fingertips are kept
    assert resized.max() <= 700 + SLAB_MM

    # Tight box around the hand: top of the ellipse (the median blur may eat one row), full width,
    # and the forearm only down to where its depth crosses 800 mm (row 320).
    assert abs(y - 120) <= 1
    assert abs(x - 270) <= 1 and abs(w - 101) <= 2
    assert y + h - 1 == 320

    # The noise blob at (10, 10) was ignored.
    assert x > 100


def test_no_hand_when_nothing_is_close():
    frame = np.full((480, 640), 1500, np.uint16)
    assert preprocess(frame, "stretch", 0.0) is None
