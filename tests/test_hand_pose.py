import json
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from hand_pose import finger_states
from hand_tracking import (
    DWPoseTracker, DrawingCanvas, GestureStabilizer, HandAssociator, HandReading,
    HandTracker, OpenPoseBridge,
)


def pose(extended):
    """A synthetic hand with bends at individual finger joints."""
    points = np.zeros((21, 3))
    points[1:4, :2] = [(-19, 20), (-36, 34), (-54, 46)]
    points[4, :2] = (-72, 57) if 0 in extended else (-32, 54)
    for i, x in enumerate((-30, -10, 10, 30), 1):
        base = 1 + 4 * i
        points[base:base + 2, :2] = [(x, 80), (x, 110)]
        if i in extended:
            points[base + 2:base + 4, :2] = [(x, 130), (x, 145)]
        else:
            points[base + 2:base + 4, :2] = [(x + 5, 90), (x + 7, 75)]
    return points


class FingerTests(unittest.TestCase):
    def test_all_combinations_under_rotation_scale_and_reflection(self):
        rng = np.random.default_rng(42)
        for mask in range(32):
            expected = [bool(mask & (1 << i)) for i in range(5)]
            points = pose([i for i in range(5) if expected[i]])
            for dim in (2, 3):
                for sign in (-1, 1):
                    for _ in range(6):
                        rotation, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
                        rotation[:, 0] *= sign
                        transformed = points[:, :dim] @ rotation * rng.uniform(.001, 4) + 10
                        self.assertEqual(finger_states(transformed, np.ones(21, bool)), expected)

    def test_mediapipe_uses_depth_for_a_hand_pointing_at_camera(self):
        xyz = pose([1])[:, [0, 2, 1]]
        landmarks = [SimpleNamespace(x=x / 640, y=y / 480, z=z / 640) for x, y, z in xyz]
        result = SimpleNamespace(
            multi_hand_landmarks=[SimpleNamespace(landmark=landmarks)],
            multi_handedness=[SimpleNamespace(classification=[SimpleNamespace(label="Right", score=.9)])],
        )
        tracker = HandTracker.__new__(HandTracker)
        tracker._hands = SimpleNamespace(process=lambda frame: result)
        hand, = tracker.process(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(hand.single_finger_gesture, 1)

    def test_straight_thumb_across_palm(self):
        points = pose([])
        points[1:5, :2] = [(-35, 38), (-20, 42), (-5, 46), (10, 50)]
        self.assertFalse(finger_states(points, np.ones(21, bool))[0])

    def test_2d_adapters_use_the_same_gesture_on_a_sideways_hand(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        xy = pose([3])[:, [1, 0]] + 160
        dw = DWPoseTracker.__new__(DWPoseTracker)
        points = np.zeros((1, 133, 2))
        scores = np.zeros((1, 133))
        points[0, 91:112] = xy
        scores[0, 91:112] = .9
        dw._wholebody = lambda image: (points, scores)

        op = OpenPoseBridge.__new__(OpenPoseBridge)
        op._connection = Mock()
        data = np.column_stack((xy, np.full(21, .9)))
        payload = json.dumps({"hands": [{"label": "Left", "points": data.tolist()}]}).encode()
        op._connection.recv.side_effect = [struct.pack("!I", len(payload)), payload]
        for tracker in (dw, op):
            hand, = tracker.process(frame)
            self.assertEqual(hand.single_finger_gesture, 3)
            self.assertEqual(hand.label, "Left")
        self.assertFalse(frame.any())  # Rendering is independent of model inference.

    def test_missing_finger_cannot_turn_victory_into_drawing(self):
        scores = np.ones(21)
        scores[12] = .01
        for threshold in (.04, .20):
            hand = HandReading.from_points("Left", .9, pose([1, 2])[:, :2], scores, threshold)
            self.assertIsNone(hand.fingers_up[2])
            self.assertIsNone(hand.single_finger_gesture)
            self.assertFalse(hand.is_open_palm)

    def test_collapsed_points(self):
        hand = HandReading.from_points("Right", .9, np.zeros((21, 2)))
        self.assertIsNone(hand.single_finger_gesture)
        self.assertFalse(hand.is_open_palm)


class MotionTests(unittest.TestCase):
    def test_reordered_detections_keep_identity_even_with_same_label(self):
        tracker = HandAssociator()
        a = HandReading.from_points("Right", .9, pose([1])[:, :2] + 100)
        b = HandReading.from_points("Right", .9, pose([0])[:, :2] + 300)
        before = tracker.match([a, b])
        after = tracker.match([b, a])
        self.assertEqual(before.keys(), after.keys())
        for key in before:
            self.assertIs(before[key], after[key])
        self.assertEqual(tracker.match([]), {})

    def test_ignore_single_frame_and_avoid_erasing_across_tool_change(self):
        stabilizer = GestureStabilizer()
        self.assertEqual([stabilizer.tool(g) for g in (0, 1, 1, 0, 0)], [None, None, 1, None, 0])
        canvas = DrawingCanvas(160, 100)
        canvas.select_tool("a", 1)
        canvas.stroke_to("a", canvas.smooth_point("a", (30, 50)))
        canvas.select_tool("a", 0)
        canvas.erase_to("a", canvas.smooth_point("a", (100, 50)))
        self.assertTrue(canvas.canvas[50, 30].any())


if __name__ == "__main__":
    unittest.main()
