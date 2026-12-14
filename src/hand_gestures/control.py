"""Testing control logic without camera"""

from collections import Counter, deque

FRAME_W = 480
FRAME_H = 270
HOLD_Y_S = 1.0
LOST_HAND_S = 2.0
CLICK_WINDOW_S = 1.0


class ControlFrame:
    """Rectangle casted from camera image to screen"""

    def __init__(self, center, width=FRAME_W, height=FRAME_H):
        cx, cy = center
        self.width = width
        self.height = height
        self.left = cx - width / 2
        self.top = cy - height / 2

    def to_screen(self, point):
        x, y = point
        u = (x - self.left) / self.width
        v = (y - self.top) / self.height
        return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)


class Smoother:
    """Smothening of searched point so it is usable - cost is a bit of dealay"""

    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.value = None

    def update(self, point):
        if self.value is None:
            self.value = point
        else:
            x, y = point
            old_x, old_y = self.value
            self.value = (old_x + self.alpha * (x - old_x), old_y + self.alpha * (y - old_y))

        return self.value

    def reset(self):
        self.value = None


class Stabilizer:
    """Accepts gesture only if last copule of frames were the same"""

    def __init__(self, size=7, needed=5):
        self.history = deque(maxlen=size)
        self.needed = needed

    def update(self, label):
        self.history.append(label)
        best, count = Counter(self.history).most_common(1)[0]
        if count >= self.needed:
            return best
        return None

    def reset(self):
        self.history.clear()


class Controller:
    """Does nothing until Y emerges, then looks for L and stops when Y appears or hand disappears"""

    def __init__(self):
        self.stabilizer = Stabilizer()
        self.smoother = Smoother()
        self.active = False
        self.frame = None
        self.y_since = None
        self.seen_at = None
        self.l_at = None
        self.clicked = False

    def update(self, label, point, now):
        """Return current cursor position (0-1),(0-1) or None if u got nothing"""
        self.clicked = False
        if label is None:
            self.stabilizer.reset()
            self.y_since = None
            if self.active and now - self.seen_at >= LOST_HAND_S:
                self.deactivate()
            return None

        self.seen_at = now
        stable = self.stabilizer.update(label)
        if not self.active:
            self.wait_for_y(stable, now)
            return None
        if stable == "d":
            self.check_click(now)
        if stable != "l" or label != "l":
            return None
        self.l_at = now
        if self.frame is None:
            self.frame = ControlFrame(center=point)
        return self.smoother.update(self.frame.to_screen(point))

    def wait_for_y(self, stable, now):
        if stable != "y":
            self.y_since = None
        elif self.y_since is None:
            self.y_since = now
        elif now - self.y_since >= HOLD_Y_S:
            self.active = True

    def deactivate(self):
        self.active = False
        self.frame = None
        self.y_since = None
        self.l_at = None
        self.smoother.reset()

    def check_click(self, now):
        """D shortly after L is one click. The next click needs L again."""
        if self.l_at is not None and now - self.l_at <= CLICK_WINDOW_S:
            self.clicked = True
            self.l_at = None
