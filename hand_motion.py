"""Time-based gestures. Coordinates refer to the mirrored camera view."""

from collections import deque


class UndoSwipe:
    """Track one hand. Require a mostly horizontal leftward sweep in a V pose."""

    def __init__(self):
        self.samples = deque()
        self.locked = False
        self.release_frames = 0

    def update(self, now: float, center, width: int) -> bool:
        # A missing V pose breaks the trajectory. Tolerate a brief pose
        # glitch after firing so one long swipe cannot undo several strokes.
        if center is None:
            self.samples.clear()
            self.release_frames += 1
            if self.release_frames >= 3:
                self.locked = False
            return False
        self.release_frames = 0
        if self.locked:
            return False

        x, y = center
        if self.samples:
            last_time, last_x, _ = self.samples[-1]
            if now - last_time > 0.20 or abs(x - last_x) > 0.14 * width:
                self.samples.clear()
        while self.samples and now - self.samples[0][0] > 0.55:
            self.samples.popleft()
        self.samples.append((now, x, y))
        if len(self.samples) < 4:
            return False

        start, x0, _ = self.samples[0]
        distance = x0 - x
        if now - start < 0.10 or distance < 0.18 * width:
            return False
        heights = [s[2] for s in self.samples]
        if max(heights) - min(heights) > 0.45 * distance:
            return False

        self.locked = True
        self.samples.clear()
        return True
