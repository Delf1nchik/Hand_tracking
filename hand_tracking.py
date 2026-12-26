from __future__ import annotations

import math
import os
import site
import time
import json
import socket
import struct
import subprocess
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import mediapipe as mp

from hand_pose import finger_states
from hand_motion import UndoSwipe


def _register_nvidia_dlls() -> None:
    """Подключает каталоги с CUDA/cuDNN DLL из пакетов nvidia-* до импорта onnxruntime."""
    if os.name != "nt":
        return

    candidate_dirs: List[str] = []
    for sp in site.getsitepackages():
        candidate_dirs.append(os.path.join(sp, "nvidia", "cu13", "bin", "x86_64"))
        candidate_dirs.append(os.path.join(sp, "nvidia", "cudnn", "bin"))

    existing_dirs = [d for d in candidate_dirs if os.path.isdir(d)]
    if not existing_dirs:
        return

    for d in existing_dirs:
        try:
            os.add_dll_directory(d)
        except (AttributeError, OSError):
            pass

    current_path = os.environ.get("PATH", "")
    prefix = os.pathsep.join(existing_dirs)
    if prefix not in current_path:
        os.environ["PATH"] = prefix + os.pathsep + current_path


# ============================================================
# CONFIGURATION
# ============================================================

CAM_INDEX = 0

OPENPOSE_ROOT = r"C:\OpenPose\openpose"
OPENPOSE_PYTHON = r"C:\Users\Artem\AppData\Local\Programs\Python\Python37\python.exe"
OPENPOSE_HELPER = "openpose_worker.py"

# Настройки DWPose (rtmlib)
# Варианты mode: 'performance' (точнее, 384x288), 'balanced' (быстрее, 256x192), 'lightweight'
DWPOSE_MODE = "balanced"
DWPOSE_DEVICE = "cuda"          # 'cuda' для RTX 4070 Super (при отсутствии CUDA откатится на 'cpu')
DWPOSE_MIN_CONFIDENCE = 0.25    # Минимальная средняя уверенность точек кисти

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

MAX_HANDS = 2

DETECTION_CONFIDENCE = 0.75
TRACKING_CONFIDENCE = 0.75

# Плавность курсора
SMOOTHING_ALPHA = 0.35
FAST_MOVEMENT_SPEED = 35.0
MAX_JUMP_DISTANCE = 140

# Антидребезг для разовых жестов (средний, безымянный, мизинец)
GESTURE_HOLD_FRAMES = 4
GESTURE_RELEASE_FRAMES = 4
GESTURE_COOLDOWN_SEC = 0.55

# Удержание рисования при 1-2 кадрах мигания пальца
DRAW_RELEASE_GRACE_FRAMES = 2

COLOR_BG = (18, 18, 18)
COLOR_TEXT = (235, 235, 235)
COLOR_LEFT = (255, 200, 100)
COLOR_RIGHT = (176, 244, 94)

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

THUMB_TIP_IDX = 4
INDEX_TIP_IDX = 8

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (2, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


# ============================================================
# FPS COUNTER
# ============================================================

@dataclass
class FPSCounter:
    _prev_time: float = field(default_factory=time.time)
    _fps: float = 0.0
    smoothing: float = 0.85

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
# GESTURE DEBOUNCER
# ============================================================

@dataclass
class GestureStabilizer:
    """Фильтрует дребезг пальцев: разовое действие срабатывает строго 1 раз за показ жеста."""
    candidate_gesture: Optional[int] = None
    candidate_frames: int = 0
    neutral_frames: int = 0
    locked_until_neutral: bool = False
    last_trigger_time: float = 0.0
    previous_gesture: Optional[int] = None
    undo_swipe: UndoSwipe = field(default_factory=UndoSwipe)

    def tool(self, gesture: Optional[int]) -> Optional[int]:
        # A one-frame transition through a pointing pose should leave no mark.
        confirmed = gesture in (0, 1) and gesture == self.previous_gesture
        self.previous_gesture = gesture
        return gesture if confirmed else None

    def update(self, raw_gesture: Optional[int]) -> Optional[int]:
        now = time.time()

        if self.locked_until_neutral:
            if raw_gesture is None or raw_gesture == 1:
                self.neutral_frames += 1
                if self.neutral_frames >= GESTURE_RELEASE_FRAMES:
                    self.locked_until_neutral = False
                    self.candidate_gesture = None
                    self.candidate_frames = 0
            else:
                self.neutral_frames = 0
            return None

        if raw_gesture in (2, 3, 4):
            if raw_gesture == self.candidate_gesture:
                self.candidate_frames += 1
            else:
                self.candidate_gesture = raw_gesture
                self.candidate_frames = 1

            if (
                self.candidate_frames >= GESTURE_HOLD_FRAMES
                and (now - self.last_trigger_time) >= GESTURE_COOLDOWN_SEC
            ):
                self.locked_until_neutral = True
                self.neutral_frames = 0
                self.last_trigger_time = now
                return raw_gesture
        else:
            self.candidate_gesture = None
            self.candidate_frames = 0

        return None


# ============================================================
# HAND READING
# ============================================================

@dataclass
class HandReading:
    label: str
    confidence: float
    landmarks_px: List[Tuple[int, int]]
    fingers_up: List[Optional[bool]]
    visible: np.ndarray

    @classmethod
    def from_points(cls, label, confidence, xy, scores=None, threshold=0.0, depth=None) -> HandReading:
        xy = np.asarray(xy, dtype=float)
        visible = np.isfinite(xy).all(axis=1)
        if scores is not None:
            visible &= np.asarray(scores) >= threshold
        geometry = xy if depth is None else np.column_stack((xy, depth))
        visible &= np.isfinite(geometry).all(axis=1)
        pixels = [(int(x), int(y)) if ok else (0, 0)
                  for (x, y), ok in zip(xy, visible)]
        return cls(label, confidence, pixels, finger_states(geometry, visible), visible)

    @property
    def total_fingers(self) -> int:
        return self.fingers_up.count(True)

    @property
    def index_tip(self) -> Tuple[int, int]:
        return self.landmarks_px[INDEX_TIP_IDX]

    @property
    def thumb_tip(self) -> Tuple[int, int]:
        return self.landmarks_px[THUMB_TIP_IDX]

    @property
    def is_open_palm(self) -> bool:
        return all(self.fingers_up)

    @property
    def is_v_pose(self) -> bool:
        return self.fingers_up == [False, True, True, False, False]

    @property
    def palm_center(self) -> Tuple[float, float]:
        # Fingertips can wiggle while the palm stays still.
        xs, ys = zip(*(self.landmarks_px[i] for i in (0, 5, 9, 13, 17)))
        return sum(xs) / len(xs), sum(ys) / len(ys)

    @property
    def single_finger_gesture(self) -> Optional[int]:
        if None in self.fingers_up or self.total_fingers != 1:
            return None
        return self.fingers_up.index(True)

    @property
    def pinch_visible(self) -> bool:
        return bool(self.visible[4] and self.visible[8])

    def pinch_distance(self) -> float:
        x1, y1 = self.thumb_tip
        x2, y2 = self.index_tip
        return math.hypot(x2 - x1, y2 - y1)


# ============================================================
# 1. MEDIAPIPE TRACKER
# ============================================================

class HandTracker:
    def __init__(
        self,
        max_hands: int = MAX_HANDS,
        detection_confidence: float = DETECTION_CONFIDENCE,
        tracking_confidence: float = TRACKING_CONFIDENCE,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
            model_complexity=1,
        )

    def process(self, frame_bgr) -> List[HandReading]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        readings: List[HandReading] = []
        if not results.multi_hand_landmarks:
            return readings

        h, w = frame_bgr.shape[:2]

        for hand, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            side = handedness.classification[0]
            xy = [(lm.x * w, lm.y * h) for lm in hand.landmark]
            # MediaPipe image depth uses the same scale as normalized x.
            depth = [lm.z * w for lm in hand.landmark]
            readings.append(HandReading.from_points(side.label, side.score, xy, depth=depth))

        return readings

    def close(self) -> None:
        self._hands.close()


# ============================================================
# 2. OPENPOSE BRIDGE
# ============================================================

class OpenPoseBridge:
    """Communicate with the Python 3.7 OpenPose worker over localhost."""

    def __init__(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(1)
        self._server.settimeout(45)

        port = self._server.getsockname()[1]
        helper_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            OPENPOSE_HELPER,
        )

        if not os.path.isfile(OPENPOSE_PYTHON):
            self._server.close()
            raise FileNotFoundError(f"Python 3.7 not found: {OPENPOSE_PYTHON}")
        if not os.path.isfile(helper_path):
            self._server.close()
            raise FileNotFoundError(f"OpenPose helper not found: {helper_path}")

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
            self._connection.settimeout(10)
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

    def process(self, frame_bgr) -> List[HandReading]:
        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            frame_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        if not encoded_ok:
            return []

        payload = encoded.tobytes()
        self._connection.sendall(struct.pack("!I", len(payload)) + payload)

        response_size = struct.unpack("!I", self._receive_exact(self._connection, 4))[0]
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

            data = np.asarray(points, dtype=float)
            scores = data[:, 2]
            readings.append(HandReading.from_points(
                hand["label"], float(scores.mean()), data[:, :2], scores, 0.04
            ))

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
# 3. DWPOSE TRACKER (rtmlib Wholebody 133 keypoints)
# ============================================================

class DWPoseTracker:
    """DWPose / RTMW Wholebody tracker via rtmlib (ONNXRuntime CUDA/CPU)."""

    # В формате COCO-WholeBody (133 точки):
    # 0..16   - тело (17)
    # 17..22  - стопы (6)
    # 23..90  - лицо (68)
    # 91..111 - левая кисть (21 точка, порядок совпадает с MediaPipe/OpenPose)
    # 112..132 - правая кисть (21 точка)
    LEFT_HAND_SLICE = slice(91, 112)
    RIGHT_HAND_SLICE = slice(112, 133)

    def __init__(
        self,
        mode: str = DWPOSE_MODE,
        device: str = DWPOSE_DEVICE,
    ) -> None:
        _register_nvidia_dlls()

        try:
            from rtmlib import Wholebody
        except ImportError as exc:
            raise RuntimeError(
                "Библиотека rtmlib не установлена. Выполните: pip install rtmlib onnxruntime-gpu"
            ) from exc

        try:
            self._wholebody = Wholebody(
                to_openpose=False,
                mode=mode,
                backend="onnxruntime",
                device=device,
            )
            self.active_device = device
        except Exception:
            # Автоматический откат на CPU, если CUDA provider недоступен
            self._wholebody = Wholebody(
                to_openpose=False,
                mode=mode,
                backend="onnxruntime",
                device="cpu",
            )
            self.active_device = "cpu"

    def process(self, frame_bgr) -> List[HandReading]:
        keypoints, scores = self._wholebody(frame_bgr)
        readings: List[HandReading] = []

        if keypoints is None or len(keypoints) == 0:
            return readings

        # Берём первого обнаруженного человека (как и в OpenPose worker)
        person_kpts = np.asarray(keypoints[0])
        person_scores = np.asarray(scores[0])

        if person_kpts.shape[0] < 133:
            return readings

        hand_groups = [
            ("Left", self.LEFT_HAND_SLICE),
            ("Right", self.RIGHT_HAND_SLICE),
        ]

        for label, hand_slice in hand_groups:
            hand_xy = person_kpts[hand_slice]
            hand_conf = person_scores[hand_slice]

            mean_conf = float(np.mean(hand_conf))
            visible_count = int(np.sum(hand_conf >= 0.20))

            if mean_conf < DWPOSE_MIN_CONFIDENCE or visible_count < 6:
                continue

            readings.append(HandReading.from_points(
                label, mean_conf, hand_xy[:, :2], hand_conf, 0.20
            ))

        return readings

    def close(self) -> None:
        self._wholebody = None


# ============================================================
# HAND ASSOCIATION
# ============================================================

class HandAssociator:
    """Match up to two hands to the previous frame, regardless of detection order."""

    def __init__(self) -> None:
        self.previous: Dict[str, HandReading] = {}

    def match(self, readings: List[HandReading]) -> Dict[str, HandReading]:
        # A side label can briefly flip. Prefer nearby wrists in that case.
        candidates = []
        for i, hand in enumerate(readings):
            for key, old in self.previous.items():
                if hand.visible[0] and old.visible[0]:
                    distance = math.dist(hand.landmarks_px[0], old.landmarks_px[0])
                    if distance <= MAX_JUMP_DISTANCE:
                        penalty = 50 if hand.label != old.label else 0
                        candidates.append((distance + penalty, i, key))

        matched = {}
        used = set()
        for _, i, key in sorted(candidates):
            if key not in matched and i not in used:
                matched[key] = readings[i]
                used.add(i)

        for i, hand in enumerate(readings):
            if i not in used:
                # Do not reuse an old slot until its gesture state is released.
                slot = next(str(n) for n in range(2 * MAX_HANDS)
                            if str(n) not in self.previous and str(n) not in matched)
                matched[slot] = hand
        self.previous = matched
        return matched


# ============================================================
# DRAWING CANVAS
# ============================================================

class DrawingCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self._history = deque(maxlen=20)
        self._last_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._smooth_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._previous_raw_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._tools: Dict[str, int] = {}
        self._release_grace: Dict[str, int] = {}

        self.brush_color = BRUSH_COLORS[0]
        self.brush_size = DEFAULT_BRUSH_SIZE

    def smooth_point(
        self,
        hand_key: str,
        point: Tuple[int, int],
    ) -> Tuple[int, int]:
        previous = self._smooth_points.get(hand_key)
        previous_raw = self._previous_raw_points.get(hand_key)
        self._release_grace[hand_key] = 0

        if previous is None:
            self._smooth_points[hand_key] = point
            self._previous_raw_points[hand_key] = point
            return point

        if previous_raw is not None:
            dx = point[0] - previous_raw[0]
            dy = point[1] - previous_raw[1]
            speed = math.hypot(dx, dy)
        else:
            speed = 0.0

        self._previous_raw_points[hand_key] = point

        raw_jump = math.hypot(point[0] - previous[0], point[1] - previous[1])
        if raw_jump > MAX_JUMP_DISTANCE:
            self._last_points[hand_key] = None
            self._smooth_points[hand_key] = point
            return point

        if speed < FAST_MOVEMENT_SPEED:
            alpha = SMOOTHING_ALPHA
        else:
            alpha = min(0.75, SMOOTHING_ALPHA + (speed / 140.0))

        x = int(previous[0] + alpha * (point[0] - previous[0]))
        y = int(previous[1] + alpha * (point[1] - previous[1]))
        smoothed = (x, y)
        self._smooth_points[hand_key] = smoothed
        return smoothed

    def stroke_to(self, hand_key: str, point: Tuple[int, int]) -> None:
        self._begin_stroke()
        last = self._last_points.get(hand_key)
        if last is not None:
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

    def erase_to(self, hand_key: str, point: Tuple[int, int]) -> None:
        self._begin_stroke()
        last = self._last_points.get(hand_key)
        eraser_size = max(self.brush_size * 3, 18)
        if last is not None:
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

    def soft_release(self, hand_key: str) -> None:
        if hand_key not in self._last_points:
            return
        grace = self._release_grace.get(hand_key, 0) + 1
        self._release_grace[hand_key] = grace
        if grace > DRAW_RELEASE_GRACE_FRAMES:
            self.reset_hand(hand_key)

    def select_tool(self, hand_key: str, tool: int) -> None:
        if self._tools.get(hand_key) != tool:
            self.reset_hand(hand_key)
            self._tools[hand_key] = tool

    def active_keys(self):
        return list(self._smooth_points.keys())

    def _begin_stroke(self) -> None:
        # Simultaneous strokes share a checkpoint until both hands release.
        if not any(point is not None for point in self._last_points.values()):
            self._checkpoint()

    def _checkpoint(self) -> None:
        if not self._history or not np.array_equal(self.canvas, self._history[-1]):
            self._history.append(self.canvas.copy())

    def undo(self) -> bool:
        # Erasing empty space should not consume an undo.
        while self._history:
            previous = self._history.pop()
            if not np.array_equal(previous, self.canvas):
                self.canvas[:] = previous
                self._end_strokes()
                return True
        return False

    def clear(self) -> None:
        if self.canvas.any():
            self._checkpoint()
            self.canvas[:] = 0
        self._end_strokes()

    def _end_strokes(self) -> None:
        self._last_points.clear()
        self._smooth_points.clear()
        self._previous_raw_points.clear()
        self._tools.clear()
        self._release_grace.clear()

    def reset_hand(self, hand_key: str) -> None:
        self._last_points.pop(hand_key, None)
        self._smooth_points.pop(hand_key, None)
        self._previous_raw_points.pop(hand_key, None)
        self._tools.pop(hand_key, None)
        self._release_grace.pop(hand_key, None)

    def composite_onto(self, frame) -> None:
        mask = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY) > 0
        if not np.any(mask):
            return
        blended = cv2.addWeighted(frame, 0.25, self.canvas, 0.9, 0)
        frame[mask] = blended[mask]

    def cycle_color(self, index: int) -> None:
        if 0 <= index < len(BRUSH_COLORS):
            self.brush_color = BRUSH_COLORS[index]

    def resize_brush(self, delta: int) -> None:
        self.brush_size = max(
            MIN_BRUSH_SIZE,
            min(MAX_BRUSH_SIZE, self.brush_size + delta),
        )


# ============================================================
# HUD & UI HELPERS
# ============================================================

def draw_hud(
    frame,
    fps: float,
    inference_ms: float,
    readings: List[HandReading],
    canvas: DrawingCanvas,
    model_name: str = "MediaPipe",
) -> None:
    # Keep the camera view clear, even with both hands in frame.
    font = cv2.FONT_HERSHEY_SIMPLEX
    height = 38 + 22 * max(1, len(readings))
    panel = frame[8:8 + height, 8:342]
    cv2.addWeighted(panel, 0.39, np.full_like(panel, COLOR_BG), 0.61, 0, panel)
    title = f"{model_name}   {fps:.0f} FPS   {inference_ms:.1f} ms"
    cv2.putText(frame, title, (18, 30), font, 0.46, COLOR_TEXT, 1, cv2.LINE_AA)
    cv2.circle(frame, (300, 25), 5, canvas.brush_color, -1, cv2.LINE_AA)
    cv2.putText(frame, str(canvas.brush_size), (312, 30), font, 0.43, COLOR_TEXT, 1, cv2.LINE_AA)

    if not readings:
        cv2.putText(frame, "No hand detected", (18, 55), font, 0.44, COLOR_TEXT, 1, cv2.LINE_AA)
    actions = {0: "Erase", 1: "Draw", 2: "Color", 3: "Brush +", 4: "Brush -"}
    for i, reading in enumerate(readings):
        color = COLOR_LEFT if reading.label == "Left" else COLOR_RIGHT
        action = "Clear" if reading.is_open_palm else actions.get(reading.single_finger_gesture, "")
        if reading.is_v_pose:
            action = "<- Undo"
        count = "?" if None in reading.fingers_up else str(reading.total_fingers)
        text = f"{reading.label}  {reading.confidence:.0%}    {count} up   {action}"
        y = 55 + i * 22
        cv2.putText(frame, text, (18, y), font, 0.44, color, 1, cv2.LINE_AA)
        if reading.pinch_visible:
            pinch = f"{reading.pinch_distance():.0f} px"
            cv2.putText(frame, pinch, (266, y), font, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)


def draw_hands(frame, readings: List[HandReading]) -> None:
    if not readings:
        return
    overlay = frame.copy()
    for hand in readings:
        color = COLOR_LEFT if hand.label == "Left" else COLOR_RIGHT
        points = hand.landmarks_px
        for a, b in HAND_CONNECTIONS:
            if hand.visible[a] and hand.visible[b]:
                cv2.line(overlay, points[a], points[b], color, 1, cv2.LINE_AA)
        for i, point in enumerate(points):
            if not hand.visible[i]:
                continue
            if i in FINGER_TIPS:
                cv2.circle(overlay, point, 3, color, 1, cv2.LINE_AA)
                cv2.circle(overlay, point, 1, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(overlay, point, 1, COLOR_TEXT, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)


def draw_footer(frame) -> None:
    h, w = frame.shape[:2]
    text = "1 MP   2 OpenPose   3 DWPose    H HUD   L Landmarks   Z Undo   S Save   C Clear   Q Quit"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(0.43, (w - 32) / cv2.getTextSize(text, font, 1, 1)[0][0])
    panel = frame[h - 32:h - 6, 8:w - 8]
    cv2.addWeighted(panel, 0.4, np.full_like(panel, COLOR_BG), 0.6, 0, panel)
    cv2.putText(frame, text, (16, h - 14), font, scale, COLOR_TEXT, 1, cv2.LINE_AA)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {CAM_INDEX}. "
            "Check that it is connected and not in use by another app."
        )

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or FRAME_WIDTH
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or FRAME_HEIGHT

    mp_tracker = HandTracker()
    openpose_tracker: Optional[OpenPoseBridge] = None
    dwpose_tracker: Optional[DWPoseTracker] = None
    active_model = "MediaPipe"
    show_hud = True
    show_landmarks = True

    canvas = DrawingCanvas(actual_w, actual_h)
    notice = ""
    notice_until = 0.0

    def undo_action() -> None:
        nonlocal notice, notice_until
        notice = "Undone" if canvas.undo() else "Nothing to undo"
        notice_until = time.monotonic() + 1.0

    fps_counter = FPSCounter()
    hands = HandAssociator()
    stabilizers: Dict[str, GestureStabilizer] = {}
    palm_hold_frames: Dict[str, int] = {}

    def reset_tracking() -> None:
        hands.previous.clear()
        stabilizers.clear()
        palm_hold_frames.clear()
        for hand_key in canvas.active_keys():
            canvas.reset_hand(hand_key)

    screenshot_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "screenshots",
    )
    window_name = "Hand Tracking and Air Drawing"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("Hand tracking started.")
    print("Press 1: MediaPipe | 2: OpenPose | 3: DWPose | q: quit | s: screenshot | c: clear")

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)

            t_start = time.perf_counter()
            if active_model == "MediaPipe":
                readings = mp_tracker.process(frame)
            elif active_model == "OpenPose":
                try:
                    readings = openpose_tracker.process(frame)
                except (OSError, ConnectionError, ValueError, json.JSONDecodeError) as error:
                    print(f"OpenPose communication error: {error}")
                    openpose_tracker.close()
                    openpose_tracker = None
                    active_model = "MediaPipe"
                    readings = mp_tracker.process(frame)
                    reset_tracking()
            elif active_model.startswith("DWPose"):
                readings = dwpose_tracker.process(frame)
            else:
                readings = []
            inference_ms = (time.perf_counter() - t_start) * 1000.0

            fps = fps_counter.tick()
            active_hands = hands.match(readings)
            should_clear = False
            should_undo = False
            now = time.monotonic()
            if show_landmarks:
                draw_hands(frame, readings)

            for hand_key, reading in active_hands.items():
                if hand_key not in stabilizers:
                    stabilizers[hand_key] = GestureStabilizer()

                center = reading.palm_center if reading.is_v_pose else None
                if stabilizers[hand_key].undo_swipe.update(now, center, actual_w):
                    should_undo = True

                finger_gesture = reading.single_finger_gesture
                tool = stabilizers[hand_key].tool(finger_gesture)
                if tool is not None:
                    canvas.select_tool(hand_key, tool)

                if tool == 0:
                    smooth_point = canvas.smooth_point(hand_key, reading.thumb_tip)
                    canvas.erase_to(hand_key, smooth_point)
                    cv2.circle(frame, smooth_point, max(canvas.brush_size * 3 // 2, 9),
                               COLOR_TEXT, 1, cv2.LINE_AA)

                elif tool == 1:
                    smooth_point = canvas.smooth_point(hand_key, reading.index_tip)
                    canvas.stroke_to(hand_key, smooth_point)
                    cv2.circle(frame, smooth_point, canvas.brush_size // 2 + 3,
                               canvas.brush_color, 1, cv2.LINE_AA)
                else:
                    canvas.soft_release(hand_key)

                # Разовые действия
                triggered_action = stabilizers[hand_key].update(finger_gesture)
                if triggered_action == 2:
                    current_color = BRUSH_COLORS.index(canvas.brush_color)
                    next_color = (current_color + 1) % len(BRUSH_COLORS)
                    canvas.cycle_color(next_color)
                elif triggered_action == 3:
                    canvas.resize_brush(2)
                elif triggered_action == 4:
                    canvas.resize_brush(-2)

                # Очистка холста при удержании открытой ладони 5 кадров подряд
                if reading.is_open_palm:
                    palm_hold_frames[hand_key] = palm_hold_frames.get(hand_key, 0) + 1
                    if palm_hold_frames[hand_key] == 5:
                        should_clear = True
                else:
                    palm_hold_frames[hand_key] = 0

            for key in canvas.active_keys():
                if key not in active_hands:
                    canvas.reset_hand(key)

            for key in list(stabilizers.keys()):
                if key not in active_hands:
                    stabilizers.pop(key, None)
                    palm_hold_frames.pop(key, None)

            if should_clear:
                canvas.clear()
            elif should_undo:
                undo_action()

            canvas.composite_onto(frame)
            if show_hud:
                ordered = [active_hands[key] for key in sorted(active_hands)]
                draw_hud(frame, fps, inference_ms, ordered, canvas, active_model)
                draw_footer(frame)
                if now < notice_until:
                    pos = (actual_w - 155, 30)
                    cv2.putText(frame, notice, pos, cv2.FONT_HERSHEY_SIMPLEX, .5, COLOR_BG, 3, cv2.LINE_AA)
                    cv2.putText(frame, notice, pos, cv2.FONT_HERSHEY_SIMPLEX, .5, COLOR_TEXT, 1, cv2.LINE_AA)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("1"):
                if active_model != "MediaPipe":
                    if openpose_tracker is not None:
                        openpose_tracker.close()
                        openpose_tracker = None
                    active_model = "MediaPipe"
                    reset_tracking()
                    print("Selected model: MediaPipe")

            elif key == ord("2"):
                if active_model != "OpenPose":
                    print("Starting OpenPose... please wait.")
                    try:
                        openpose_tracker = OpenPoseBridge()
                        active_model = "OpenPose"
                        reset_tracking()
                        print("Selected model: OpenPose")
                    except Exception as error:
                        openpose_tracker = None
                        active_model = "MediaPipe"
                        reset_tracking()
                        print(f"Could not start OpenPose: {error}")

            elif key == ord("3"):
                if not active_model.startswith("DWPose"):
                    print("Loading DWPose (rtmlib)... please wait (first run downloads ONNX weights).")
                    try:
                        if openpose_tracker is not None:
                            openpose_tracker.close()
                            openpose_tracker = None
                        if dwpose_tracker is None:
                            dwpose_tracker = DWPoseTracker()
                        active_model = f"DWPose ({dwpose_tracker.active_device})"
                        reset_tracking()
                        print(f"Selected model: {active_model}")
                    except Exception as error:
                        active_model = "MediaPipe"
                        reset_tracking()
                        print(f"Could not start DWPose: {error}")

            elif key == ord("z"):
                undo_action()
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("l"):
                show_landmarks = not show_landmarks
            elif key == ord("q"):
                break

            elif key == ord("s"):
                os.makedirs(screenshot_dir, exist_ok=True)
                filename = os.path.join(
                    screenshot_dir,
                    f"capture_{int(time.time())}.png",
                )
                cv2.imwrite(filename, frame)
                print(f"Saved screenshot: {filename}")

            elif key == ord("c"):
                canvas.clear()

    finally:
        mp_tracker.close()
        if openpose_tracker is not None:
            openpose_tracker.close()
        if dwpose_tracker is not None:
            dwpose_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
