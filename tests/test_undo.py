import unittest

import numpy as np

from hand_motion import UndoSwipe
from hand_tracking import DrawingCanvas


class SwipeTests(unittest.TestCase):
    def test_left_once_per_pose_at_different_frame_rates(self):
        for fps in (15, 30, 60):
            for width in (640, 1280):
                swipe = UndoSwipe()
                for attempt in range(2):
                    start = 2 * attempt
                    events = [swipe.update(start + i / fps, (width * (.9 - .7 * i / fps), 200), width)
                              for i in range(fps)]
                    self.assertEqual(sum(events), 1)
                    for i in range(3):
                        swipe.update(start + 1 + i / fps, None, width)

    def test_reject_other_movements(self):
        for dx, dy in [(0, 0), (12, 0), (-12, 12), (-3, 0), (0, 20)]:
            swipe = UndoSwipe()
            self.assertFalse(any(swipe.update(i / 30, (400 + dx*i, 150 + dy*i), 640)
                                 for i in range(20)))

    def test_pose_loss_gap_and_teleport_break_motion(self):
        for middle, delay in [(None, 0), ((340, 150), .3), ((160, 150), 0)]:
            swipe = UndoSwipe()
            for i, point in enumerate([(400, 150), (380, 150), (360, 150), middle,
                                       (300, 150), (280, 150), (260, 150)]):
                self.assertFalse(swipe.update(i / 30 + (delay if i >= 3 else 0), point, 640))


class UndoTests(unittest.TestCase):
    def test_restore_stroke_eraser_and_clear(self):
        canvas = DrawingCanvas(160, 100)
        canvas.stroke_to("a", (10, 30))
        canvas.stroke_to("a", (140, 30))
        canvas.reset_hand("a")
        drawn = canvas.canvas.copy()
        canvas.erase_to("a", (50, 30))
        erased = canvas.canvas.copy()
        self.assertFalse(erased[30, 50].any())
        canvas.clear()
        self.assertFalse(canvas.canvas.any())
        for expected in [erased, drawn, np.zeros_like(drawn)]:
            self.assertTrue(canvas.undo())
            np.testing.assert_array_equal(canvas.canvas, expected)
        self.assertFalse(canvas.undo())

    def test_empty_eraser_does_not_consume_undo(self):
        canvas = DrawingCanvas(160, 100)
        canvas.stroke_to("a", (10, 30))
        canvas.reset_hand("a")
        canvas.erase_to("a", (100, 30))
        self.assertTrue(canvas.undo())
        self.assertFalse(canvas.canvas.any())

    def test_history_is_bounded(self):
        canvas = DrawingCanvas(500, 60)
        for i in range(25):
            canvas.stroke_to("a", (10 + 16*i, 30))
            canvas.reset_hand("a")
        self.assertEqual(sum(canvas.undo() for _ in range(25)), 20)
        self.assertTrue(canvas.canvas.any())
