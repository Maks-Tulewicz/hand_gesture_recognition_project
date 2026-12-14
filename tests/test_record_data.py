import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from record_data import Frame  # noqa: E402


def test_frame_does_not_alias_input_buffers():
    depth = np.zeros((480, 640), np.uint16)
    color = np.zeros((480, 640, 3), np.uint8)
    f = Frame(depth, color, 1, 1)
    depth[:] = 7
    color[:] = 9
    assert f.depth.max() == 0 and f.color.max() == 0
