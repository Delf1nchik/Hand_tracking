from __future__ import annotations

import math
import os
import time
import json
import socket
import struct
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp


# ============================================================
# CONFIGURATION
# ============================================================

CAM_INDEX = 0

# OpenPose is distributed with a Python 3.7 binding. The main
# application can continue using its normal Python environment.
OPENPOSE_ROOT = r"C:\OpenPose\openpose"
OPENPOSE_PYTHON = r"C:\Users\Artem\AppData\Local\Programs\Python\Python37\python.exe"
OPENPOSE_HELPER = "openpose_worker.py"

# 640 x 480 gives better real time responsiveness on weaker
# laptops than 1280 x 720.
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

MAX_HANDS = 2

DETECTION_CONFIDENCE = 0.8
TRACKING_CONFIDENCE = 0.8

# Main smoothing value.
# Smaller values are smoother but introduce more latency.
SMOOTHING_ALPHA = 0.30

# Maximum movement allowed between consecutive frames before
# treating the movement as tracking noise.
MAX_JUMP_DISTANCE = 100

# Speed at which adaptive smoothing becomes more responsive.
FAST_MOVEMENT_SPEED = 35.0

COLOR_BG = (18, 18, 18)
COLOR_ACCENT = (0, 210, 255)
COLOR_TEXT = (235, 235, 235)
COLOR_LEFT = (255, 140, 0)
COLOR_RIGHT = (0, 200, 120)
COLOR_PINCH = (60, 60, 255)

BRUSH_COLORS = [
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 255),
]

DEFAULT_BRUSH_SIZE = 6
MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 40


# ============================================================
# LANDMARK INDICES
# ============================================================

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]

THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8


# ============================================================
# FPS COUNTER
# ============================================================

@dataclass
class FPSCounter:

    _prev_time: float = field(default_factory=time.time)
    _fps: float = 0.0
    smoothing: float = 0.9

    def tick(self) -> float:

        now = time.time()
        dt = now - self._prev_time

        self._prev_time = now

        if dt > 0:

            instant_fps = 1.0 / dt

            self._fps = (
                self._fps * self.smoothing
                + instant_fps * (1.0 - self.smoothing)
            )

        return self._fps


# ============================================================
# HAND READING
# ============================================================

@dataclass
class HandReading:

    label: str
    confidence: float
    landmarks_px: List[Tuple[int, int]]
    fingers_up: List[bool]

    @property
    def total_fingers(self) -> int:

        return sum(self.fingers_up)

    @property
    def index_tip(self) -> Tuple[int, int]:

        return self.landmarks_px[INDEX_TIP_IDX]

    @property
    def thumb_tip(self) -> Tuple[int, int]:

        return self.landmarks_px[THUMB_TIP_IDX]

    @property
    def is_pointer_gesture(self) -> bool:

        return self.fingers_up == [
            False,
            True,
            False,
            False,
            False,
        ]

    @property
    def is_open_palm(self) -> bool:

        return all(self.fingers_up)

    @property
    def single_finger_gesture(self) -> Optional[int]:

        """Return the raised finger index when exactly one finger is up.

        0 = thumb, 1 = index, 2 = middle, 3 = ring, 4 = pinky.
        """

        if sum(self.fingers_up) != 1:
            return None

        return self.fingers_up.index(True)

    def pinch_distance(self) -> float:

        x1, y1 = self.thumb_tip
        x2, y2 = self.index_tip

        return math.hypot(
            x2 - x1,
            y2 - y1,
        )


# ============================================================
# HAND TRACKER
# ============================================================

class HandTracker:

    def __init__(
        self,
        max_hands: int = MAX_HANDS,
        detection_confidence: float = DETECTION_CONFIDENCE,
        tracking_confidence: float = TRACKING_CONFIDENCE,
    ) -> None:

        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=1,
        )

    def process(self, frame_bgr) -> List[HandReading]:

        frame_rgb = cv2.cvtColor(
            frame_bgr,
            cv2.COLOR_BGR2RGB,
        )

        frame_rgb.flags.writeable = False

        results = self._hands.process(frame_rgb)

        frame_rgb.flags.writeable = True

        readings: List[HandReading] = []

        if not results.multi_hand_landmarks:

            return readings

        h, w = frame_bgr.shape[:2]

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness,
        ):

            label = handedness.classification[0].label

            confidence = handedness.classification[0].score

            points_px = [
                (
                    int(lm.x * w),
                    int(lm.y * h),
                )
                for lm in hand_landmarks.landmark
            ]

            fingers_up = self._fingers_up(
                hand_landmarks.landmark,
                label,
            )

            readings.append(
                HandReading(
                    label=label,
                    confidence=confidence,
                    landmarks_px=points_px,
                    fingers_up=fingers_up,
                )
            )

            self._draw_landmarks(
                frame_bgr,
                hand_landmarks,
            )

        return readings

    def _draw_landmarks(
        self,
        frame_bgr,
        hand_landmarks,
    ) -> None:

        self._mp_draw.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )

    @staticmethod
    def _fingers_up(
        landmarks,
        label: str,
    ) -> List[bool]:

        fingers = []

        thumb_tip_x = landmarks[FINGER_TIPS[0]].x
        thumb_pip_x = landmarks[FINGER_PIPS[0]].x

        if label == "Right":

            fingers.append(
                thumb_tip_x < thumb_pip_x
            )

        else:

            fingers.append(
                thumb_tip_x > thumb_pip_x
            )

        for tip_idx, pip_idx in zip(
            FINGER_TIPS[1:],
            FINGER_PIPS[1:],
        ):

            fingers.append(
                landmarks[tip_idx].y
                < landmarks[pip_idx].y
            )

        return fingers

    def close(self) -> None:

        self._hands.close()


class OpenPoseBridge:
    """Communicate with the Python 3.7 OpenPose worker over localhost."""

    def __init__(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(1)
        self._server.settimeout(35)

        port = self._server.getsockname()[1]
        helper_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            OPENPOSE_HELPER,
        )

        if not os.path.isfile(OPENPOSE_PYTHON):
            self._server.close()
            raise FileNotFoundError(
                f"Python 3.7 not found: {OPENPOSE_PYTHON}"
            )
        if not os.path.isfile(helper_path):
            self._server.close()
            raise FileNotFoundError(
                f"OpenPose helper not found: {helper_path}"
            )

        env = os.environ.copy()
        env["PATH"] = (
            os.path.join(OPENPOSE_ROOT, "bin")
            + os.pathsep
            + os.path.join(OPENPOSE_ROOT, "bin", "x64", "Release")
            + os.pathsep
            + env.get("PATH", "")
        )

        self._process = subprocess.Popen(
            [OPENPOSE_PYTHON, helper_path, str(port), OPENPOSE_ROOT],
            cwd=OPENPOSE_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        try:
            self._connection, _ = self._server.accept()
            self._connection.settimeout(5)
        except Exception:
            self._process.terminate()
            self._process.wait(timeout=5)
            self._server.close()
            raise RuntimeError(
                "OpenPose worker could not start. Check the OpenPose installation."
            )
        finally:
            self._server.close()

    @staticmethod
    def _receive_exact(connection, size: int) -> bytes:
        chunks = []
        remaining = size
        while remaining:
            chunk = connection.recv(remaining)
            if not chunk:
                raise ConnectionError("OpenPose worker disconnected.")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    @staticmethod
    def _fingers_up(points, label: str) -> List[bool]:
        # Compare finger extension relative to the wrist, not image Y.
        # This is less sensitive to a tilted or rotated hand.
        wrist = points[0]

        def visible(index):
            return points[index][2] >= 0.10

        def wrist_distance(index):
            return math.hypot(
                points[index][0] - wrist[0],
                points[index][1] - wrist[1],
            )

        thumb_up = (
            visible(0) and visible(3) and visible(4)
            and wrist_distance(4) > wrist_distance(3) * 1.12
        )

        fingers = [thumb_up]
        for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
            extended = (
                visible(0) and visible(tip_idx) and visible(pip_idx)
                and wrist_distance(tip_idx) > wrist_distance(pip_idx) * 1.12
            )
            fingers.append(extended)

        return fingers

    @staticmethod
    def _draw_hand(frame, points) -> None:
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        for a, b in connections:
            if points[a][2] >= 0.10 and points[b][2] >= 0.10:
                cv2.line(
                    frame,
                    (int(points[a][0]), int(points[a][1])),
                    (int(points[b][0]), int(points[b][1])),
                    (80, 220, 120),
                    2,
                    cv2.LINE_AA,
                )
        for x, y, confidence in points:
            if confidence >= 0.10:
                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    3,
                    (0, 180, 255),
                    -1,
                    cv2.LINE_AA,
                )

    def process(self, frame_bgr) -> List[HandReading]:
        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        if not encoded_ok:
            return []

        payload = encoded.tobytes()
        self._connection.sendall(struct.pack("!I", len(payload)) + payload)

        response_size = struct.unpack(
            "!I",
            self._receive_exact(self._connection, 4),
        )[0]
        if response_size == 0:
            return []

        response = json.loads(
            self._receive_exact(self._connection, response_size).decode("utf-8")
        )

        readings: List[HandReading] = []
        for hand in response.get("hands", []):
            points = hand["points"]
            if len(points) != 21:
                continue

            label = hand["label"]
            points_px = [
                (int(point[0]), int(point[1]))
                for point in points
            ]
            confidence = sum(point[2] for point in points) / 21.0

            readings.append(
                HandReading(
                    label=label,
                    confidence=confidence,
                    landmarks_px=points_px,
                    fingers_up=self._fingers_up(points, label),
                )
            )
            self._draw_hand(frame_bgr, points)

        return readings

    def close(self) -> None:
        connection = getattr(self, "_connection", None)
        if connection is not None:
            try:
                connection.sendall(struct.pack("!I", 0))
            except OSError:
                pass
            try:
                connection.close()
            except OSError:
                pass

        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()

# ============================================================
# DRAWING CANVAS
# ============================================================

class DrawingCanvas:

    def __init__(
        self,
        width: int,
        height: int,
    ) -> None:

        self.canvas = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        # Previous point actually used for drawing.
        self._last_points: Dict[
            str,
            Optional[Tuple[int, int]]
        ] = {}

        # Previous smoothed point.
        self._smooth_points: Dict[
            str,
            Optional[Tuple[int, int]]
        ] = {}

        self._previous_raw_points: Dict[
            str,
            Optional[Tuple[int, int]]
        ] = {}

        self._speeds: Dict[str, float] = {}

        self.brush_color = BRUSH_COLORS[0]

        self.brush_size = DEFAULT_BRUSH_SIZE

    # --------------------------------------------------------
    # SMOOTHING
    # --------------------------------------------------------

    def smooth_point(
        self,
        hand_key: str,
        point: Tuple[int, int],
    ) -> Tuple[int, int]:

        previous = self._smooth_points.get(hand_key)

        previous_raw = self._previous_raw_points.get(
            hand_key
        )

        # First point
        if previous is None:

            self._smooth_points[hand_key] = point

            self._previous_raw_points[hand_key] = point

            self._speeds[hand_key] = 0.0

            return point

        # ----------------------------------------------------
        # Calculate raw movement speed
        # ----------------------------------------------------

        if previous_raw is not None:

            dx = point[0] - previous_raw[0]
            dy = point[1] - previous_raw[1]

            speed = math.hypot(dx, dy)

        else:

            speed = 0.0

        self._speeds[hand_key] = speed

        self._previous_raw_points[hand_key] = point

        # ----------------------------------------------------
        # Reject impossible tracking jumps
        # ----------------------------------------------------

        raw_jump = math.hypot(
            point[0] - previous[0],
            point[1] - previous[1],
        )

        if raw_jump > MAX_JUMP_DISTANCE:

            return previous

        # ----------------------------------------------------
        # Adaptive smoothing
        # ----------------------------------------------------
        #
        # Slow movement:
        #       stronger smoothing
        #
        # Fast movement:
        #       weaker smoothing
        #
        # This prevents the cursor from feeling sluggish.
        # ----------------------------------------------------

        if speed < FAST_MOVEMENT_SPEED:

            alpha = SMOOTHING_ALPHA

        else:

            alpha = min(
                0.75,
                SMOOTHING_ALPHA
                + (speed / 150.0),
            )

        x = int(
            previous[0]
            + alpha * (point[0] - previous[0])
        )

        y = int(
            previous[1]
            + alpha * (point[1] - previous[1])
        )

        smoothed = (x, y)

        self._smooth_points[hand_key] = smoothed

        return smoothed

    # --------------------------------------------------------
    # DRAW
    # --------------------------------------------------------

    def stroke_to(
        self,
        hand_key: str,
        point: Tuple[int, int],
    ) -> None:

        last = self._last_points.get(hand_key)

        if last is not None:

            distance = math.hypot(
                point[0] - last[0],
                point[1] - last[1],
            )

            # Prevent accidental giant lines.
            if distance <= MAX_JUMP_DISTANCE:

                cv2.line(
                    self.canvas,
                    last,
                    point,
                    self.brush_color,
                    self.brush_size,
                    cv2.LINE_AA,
                )

        else:

            cv2.circle(
                self.canvas,
                point,
                max(1, self.brush_size // 2),
                self.brush_color,
                -1,
                cv2.LINE_AA,
            )

        self._last_points[hand_key] = point

    # --------------------------------------------------------
    # ERASE
    # --------------------------------------------------------

    def erase_to(
        self,
        hand_key: str,
        point: Tuple[int, int],
    ) -> None:

        """Erase the canvas under the fingertip."""

        last = self._last_points.get(hand_key)
        eraser_size = max(self.brush_size * 3, 18)

        if last is not None:

            distance = math.hypot(
                point[0] - last[0],
                point[1] - last[1],
            )

            if distance <= MAX_JUMP_DISTANCE:

                cv2.line(
                    self.canvas,
                    last,
                    point,
                    (0, 0, 0),
                    eraser_size,
                    cv2.LINE_AA,
                )

        else:

            cv2.circle(
                self.canvas,
                point,
                max(1, eraser_size // 2),
                (0, 0, 0),
                -1,
                cv2.LINE_AA,
            )

        self._last_points[hand_key] = point

    # --------------------------------------------------------
    # RELEASE
    # --------------------------------------------------------

    def release(
        self,
        hand_key: str,
    ) -> None:

        self._last_points[hand_key] = None

    # --------------------------------------------------------
    # ACTIVE HANDS
    # --------------------------------------------------------

    def active_keys(self):

        return list(
            self._last_points.keys()
        )

    # --------------------------------------------------------
    # CLEAR
    # --------------------------------------------------------

    def clear(self) -> None:

        self.canvas[:] = 0

        self._last_points.clear()

        self._smooth_points.clear()

        self._previous_raw_points.clear()

        self._speeds.clear()

    # --------------------------------------------------------
    # RESET HAND
    # --------------------------------------------------------

    def reset_hand(
        self,
        hand_key: str,
    ) -> None:

        self._last_points[hand_key] = None

        self._smooth_points[hand_key] = None

        self._previous_raw_points[hand_key] = None

        self._speeds[hand_key] = 0.0

    # --------------------------------------------------------
    # COMPOSITE
    # --------------------------------------------------------

    def composite_onto(
        self,
        frame,
    ) -> None:

        mask = (
            cv2.cvtColor(
                self.canvas,
                cv2.COLOR_BGR2GRAY,
            )
            > 0
        )

        if not np.any(mask):

            return

        blended = cv2.addWeighted(
            frame,
            0.25,
            self.canvas,
            0.9,
            0,
        )

        frame[mask] = blended[mask]

    # --------------------------------------------------------
    # COLOR
    # --------------------------------------------------------

    def cycle_color(
        self,
        index: int,
    ) -> None:

        if 0 <= index < len(BRUSH_COLORS):

            self.brush_color = BRUSH_COLORS[index]

    # --------------------------------------------------------
    # BRUSH SIZE
    # --------------------------------------------------------

    def resize_brush(
        self,
        delta: int,
    ) -> None:

        self.brush_size = max(
            MIN_BRUSH_SIZE,
            min(
                MAX_BRUSH_SIZE,
                self.brush_size + delta,
            ),
        )


# ============================================================
# HUD
# ============================================================

def draw_hud(
    frame,
    fps: float,
    readings: List[HandReading],
    canvas: DrawingCanvas,
    model_name: str = "MediaPipe",
) -> None:

    h, w = frame.shape[:2]

    panel_h = 134 + 34 * max(
        len(readings),
        1,
    )

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (0, 0),
        (380, panel_h),
        COLOR_BG,
        thickness=-1,
    )

    cv2.addWeighted(
        overlay,
        0.55,
        frame,
        0.45,
        0,
        frame,
    )

    cv2.putText(
        frame,
        f"FPS: {fps:4.1f}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        COLOR_ACCENT,
        2,
        cv2.LINE_AA,
    )

    cv2.circle(
        frame,
        (320, 27),
        canvas.brush_size,
        canvas.brush_color,
        -1,
        cv2.LINE_AA,
    )

    cv2.circle(
        frame,
        (320, 27),
        canvas.brush_size,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Model: {model_name}  (1/2 to switch)",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )

    y = 100

    if not readings:

        cv2.putText(
            frame,
            "No hand detected",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_TEXT,
            1,
            cv2.LINE_AA,
        )

        y += 34

    for reading in readings:

        if reading.label == "Left":

            color = COLOR_LEFT

        else:

            color = COLOR_RIGHT

        finger_gesture = reading.single_finger_gesture

        if reading.is_open_palm:

            gesture = "CLEAR"

        elif finger_gesture == 0:

            gesture = "ERASER"

        elif finger_gesture == 1:

            gesture = "DRAWING"

        elif finger_gesture == 2:

            gesture = "COLOR"

        elif finger_gesture == 3:

            gesture = "BRUSH +"

        elif finger_gesture == 4:

            gesture = "BRUSH -"

        else:

            gesture = ""

        text = (
            f"{reading.label}: "
            f"{reading.total_fingers} finger(s) "
            f"{gesture}"
        )

        cv2.putText(
            frame,
            text,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        y += 34

    if readings:

        dist = readings[0].pinch_distance()

        cv2.putText(
            frame,
            f"Pinch dist: {dist:5.0f}px",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_PINCH,
            2,
            cv2.LINE_AA,
        )


# ============================================================
# PINCH INDICATOR
# ============================================================

def draw_pinch_indicator(
    frame,
    reading: HandReading,
) -> None:

    p1 = reading.thumb_tip
    p2 = reading.index_tip

    mid = (
        (p1[0] + p2[0]) // 2,
        (p1[1] + p2[1]) // 2,
    )

    cv2.line(
        frame,
        p1,
        p2,
        COLOR_PINCH,
        2,
        cv2.LINE_AA,
    )

    cv2.circle(
        frame,
        p1,
        6,
        COLOR_PINCH,
        -1,
        cv2.LINE_AA,
    )

    cv2.circle(
        frame,
        p2,
        6,
        COLOR_PINCH,
        -1,
        cv2.LINE_AA,
    )

    cv2.circle(
        frame,
        mid,
        4,
        (255, 255, 255),
        -1,
        cv2.LINE_AA,
    )


# ============================================================
# FOOTER
# ============================================================

def draw_footer(frame) -> None:

    h, w = frame.shape[:2]

    text = (
        "Thumb: erase   Index: draw   Middle: color   "
        "Ring: brush +   Pinky: brush -   Open palm: clear"
    )

    cv2.putText(
        frame,
        text,
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (150, 150, 150),
        1,
        cv2.LINE_AA,
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    cap = cv2.VideoCapture(
        CAM_INDEX,
        cv2.CAP_DSHOW,
    )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH,
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT,
    )

    # Request a reasonable webcam FPS.
    cap.set(
        cv2.CAP_PROP_FPS,
        30,
    )

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open webcam at index {CAM_INDEX}. "
            "Check that it is connected and not in use by another app."
        )

    actual_w = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    ) or FRAME_WIDTH

    actual_h = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    ) or FRAME_HEIGHT

    tracker = HandTracker()
    openpose_tracker = None
    active_model = "MediaPipe"

    canvas = DrawingCanvas(
        actual_w,
        actual_h,
    )

    fps_counter = FPSCounter()

    # Remember the previous gesture for each detected hand.
    # This prevents color/brush actions from repeating every frame.
    previous_gestures: Dict[str, Optional[int]] = {}

    screenshot_dir = os.path.join(
        os.path.dirname(
            os.path.abspath(__file__)
        ),
        "screenshots",
    )

    window_name = "Hand Tracking and Air Drawing"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    print()
    print("Hand tracking started.")
    print()
    print("Thumb: erase.")
    print("Index finger: draw.")
    print("Middle finger: change brush color.")
    print("Ring finger: increase brush size.")
    print("Pinky: decrease brush size.")
    print("Open palm: clear the canvas.")
    print("Press 1 for MediaPipe, 2 for OpenPose.")
    print("Press q to quit, s to save a screenshot, c to clear.")
    print()

    try:

        while True:

            success, frame = cap.read()

            if not success:

                print(
                    "Failed to read frame from webcam."
                )

                break

            # Mirror the camera.
            frame = cv2.flip(
                frame,
                1,
            )

            # Process hand tracking with the selected model.
            if active_model == "MediaPipe":
                readings = tracker.process(frame)
            else:
                try:
                    readings = openpose_tracker.process(frame)
                except (OSError, ConnectionError, ValueError, json.JSONDecodeError) as error:
                    print(f"OpenPose communication error: {error}")
                    openpose_tracker.close()
                    openpose_tracker = None
                    active_model = "MediaPipe"
                    readings = tracker.process(frame)
                    previous_gestures.clear()

            fps = fps_counter.tick()

            active_hand_keys = set()

            should_clear = False

            # ------------------------------------------------
            # Process every detected hand
            # ------------------------------------------------

            for i, reading in enumerate(
                readings
            ):

                hand_key = (
                    f"{reading.label}_{i}"
                )

                active_hand_keys.add(
                    hand_key
                )

                finger_gesture = reading.single_finger_gesture
                previous_gesture = previous_gestures.get(hand_key)

                # --------------------------------------------
                # Thumb: erase continuously
                # --------------------------------------------

                if finger_gesture == 0:

                    smooth_point = canvas.smooth_point(
                        hand_key,
                        reading.thumb_tip,
                    )

                    canvas.erase_to(
                        hand_key,
                        smooth_point,
                    )

                    cv2.circle(
                        frame,
                        smooth_point,
                        max(canvas.brush_size * 2, 12),
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                # --------------------------------------------
                # Index finger: draw continuously
                # --------------------------------------------

                elif finger_gesture == 1:

                    smooth_point = canvas.smooth_point(
                        hand_key,
                        reading.index_tip,
                    )

                    canvas.stroke_to(
                        hand_key,
                        smooth_point,
                    )

                    cv2.circle(
                        frame,
                        smooth_point,
                        canvas.brush_size + 5,
                        canvas.brush_color,
                        2,
                        cv2.LINE_AA,
                    )

                    cv2.circle(
                        frame,
                        smooth_point,
                        3,
                        canvas.brush_color,
                        -1,
                        cv2.LINE_AA,
                    )

                else:

                    canvas.release(hand_key)

                # --------------------------------------------
                # Middle, ring and pinky: one action per pose
                # --------------------------------------------

                if finger_gesture is not None and finger_gesture != previous_gesture:

                    if finger_gesture == 2:

                        current_color = BRUSH_COLORS.index(canvas.brush_color)
                        next_color = (current_color + 1) % len(BRUSH_COLORS)
                        canvas.cycle_color(next_color)

                    elif finger_gesture == 3:

                        canvas.resize_brush(2)

                    elif finger_gesture == 4:

                        canvas.resize_brush(-2)

                previous_gestures[hand_key] = finger_gesture

                # --------------------------------------------
                # Open palm clears the canvas
                # --------------------------------------------

                if reading.is_open_palm:

                    should_clear = True

                # --------------------------------------------
                # Pinch indicator
                # --------------------------------------------

                draw_pinch_indicator(
                    frame,
                    reading,
                )

            # ------------------------------------------------
            # Release hands that disappeared
            # ------------------------------------------------

            for key in canvas.active_keys():

                if key not in active_hand_keys:

                    canvas.reset_hand(
                        key
                    )

            for key in list(previous_gestures.keys()):

                if key not in active_hand_keys:

                    previous_gestures.pop(key, None)

            # ------------------------------------------------
            # Clear canvas
            # ------------------------------------------------

            if should_clear:

                canvas.clear()

            # ------------------------------------------------
            # Draw persistent canvas
            # ------------------------------------------------

            canvas.composite_onto(
                frame
            )

            # ------------------------------------------------
            # UI
            # ------------------------------------------------

            draw_hud(
                frame,
                fps,
                readings,
                canvas,
                active_model,
            )

            draw_footer(
                frame
            )

            # ------------------------------------------------
            # Show
            # ------------------------------------------------

            cv2.imshow(
                window_name,
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            # Model switching
            if key == ord("1"):
                if active_model != "MediaPipe":
                    if openpose_tracker is not None:
                        openpose_tracker.close()
                        openpose_tracker = None
                    active_model = "MediaPipe"
                    previous_gestures.clear()
                    for hand_key in canvas.active_keys():
                        canvas.reset_hand(hand_key)
                    print("Selected model: MediaPipe")

            elif key == ord("2"):
                if active_model != "OpenPose":
                    print("Starting OpenPose... please wait.")
                    try:
                        openpose_tracker = OpenPoseBridge()
                        active_model = "OpenPose"
                        previous_gestures.clear()
                        for hand_key in canvas.active_keys():
                            canvas.reset_hand(hand_key)
                        print("Selected model: OpenPose")
                    except Exception as error:
                        openpose_tracker = None
                        active_model = "MediaPipe"
                        print(f"Could not start OpenPose: {error}")

            # Quit
            elif key == ord("q"):

                break

            # Screenshot
            elif key == ord("s"):

                os.makedirs(
                    screenshot_dir,
                    exist_ok=True,
                )

                filename = os.path.join(
                    screenshot_dir,
                    f"capture_{int(time.time())}.png",
                )

                cv2.imwrite(
                    filename,
                    frame,
                )

                print(
                    f"Saved screenshot: {filename}"
                )

            # Clear
            elif key == ord("c"):

                canvas.clear()


    finally:

        tracker.close()

        if openpose_tracker is not None:
            openpose_tracker.close()

        cap.release()

        cv2.destroyAllWindows()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()