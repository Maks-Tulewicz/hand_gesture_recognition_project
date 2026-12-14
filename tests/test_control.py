import pytest

from hand_gestures.control import FRAME_W, ControlFrame, Controller, Smoother, Stabilizer


def test_frame_center_is_screen_center():
    frame = ControlFrame(center=(320, 240))
    assert frame.to_screen((320, 240)) == (0.5, 0.5)


def test_frame_corners_and_clamping():
    frame = ControlFrame(center=(320, 240), width=200, height=100)
    assert frame.to_screen((220, 190)) == (0.0, 0.0)
    assert frame.to_screen((420, 290)) == (1.0, 1.0)
    assert frame.to_screen((0, 999)) == (0.0, 1.0)


def test_smoother_moves_part_of_the_way():
    smoother = Smoother(alpha=0.25)
    assert smoother.update((0.0, 0.0)) == (0.0, 0.0)
    assert smoother.update((1.0, 0.5)) == pytest.approx((0.25, 0.125))
    smoother.reset()
    assert smoother.update((1.0, 1.0)) == (1.0, 1.0)


def test_stabilizer_needs_a_clear_majority():
    stabilizer = Stabilizer(size=5, needed=3)
    assert stabilizer.update("l") is None
    assert stabilizer.update("y") is None
    assert stabilizer.update("l") is None
    assert stabilizer.update("l") == "l"


def feed(controller, label, point, start, seconds):
    """Call update 10 times per second and return the last result."""
    result = None
    for i in range(int(seconds * 10) + 1):
        result = controller.update(label, point, start + i / 10)
    return result


def test_controller_activate_move_and_switch_off():
    controller = Controller()
    feed(controller, "y", (100, 100), start=0.0, seconds=0.5)
    assert not controller.active
    feed(controller, "y", (100, 100), start=0.6, seconds=1.0)
    assert controller.active

    assert feed(controller, "l", (320, 240), start=2.0, seconds=1.0) == (0.5, 0.5)
    x, y = feed(controller, "l", (380, 240), start=3.1, seconds=2.0)
    assert x == pytest.approx(0.5 + 60 / FRAME_W, abs=0.01)
    assert y == 0.5
    assert feed(controller, "a", (380, 240), start=6.0, seconds=1.0) is None

    feed(controller, None, None, start=7.1, seconds=1.0)
    assert controller.active
    feed(controller, None, None, start=8.2, seconds=1.0)
    assert not controller.active


def count_clicks(controller, label, start, seconds):
    """Like feed, but count the clicks."""
    clicks = 0
    for i in range(int(seconds * 10) + 1):
        controller.update(label, (320, 240), start + i / 10)
        clicks += controller.clicked
    return clicks


def test_d_after_l_clicks_once():
    controller = Controller()
    feed(controller, "y", (100, 100), start=0.0, seconds=2.0)
    count_clicks(controller, "l", start=2.1, seconds=1.0)
    assert count_clicks(controller, "d", start=3.2, seconds=2.0) == 1
    count_clicks(controller, "l", start=5.3, seconds=1.0)
    assert count_clicks(controller, "d", start=6.4, seconds=1.0) == 1


def test_d_without_l_does_not_click():
    controller = Controller()
    feed(controller, "y", (100, 100), start=0.0, seconds=2.0)
    assert count_clicks(controller, "d", start=2.1, seconds=2.0) == 0
