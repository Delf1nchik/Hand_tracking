from __future__ import annotations

import math
import os
import site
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

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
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
    def is_open_palm(self) -> bool:
        return all(self.fingers_up)

    @property
    def single_finger_gesture(self) -> Optional[int]:
        if sum(self.fingers_up) != 1:
            return None
        return self.fingers_up.index(True)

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
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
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
                (int(lm.x * w), int(lm.y * h))
                for lm in hand_landmarks.landmark
            ]
            fingers_up = self._fingers_up(hand_landmarks.landmark, label)

            readings.append(
                HandReading(
                    label=label,
                    confidence=confidence,
                    landmarks_px=points_px,
                    fingers_up=fingers_up,
                )
            )
            self._draw_landmarks(frame_bgr, hand_landmarks)

        return readings

    def _draw_landmarks(self, frame_bgr, hand_landmarks) -> None:
        self._mp_draw.draw_landmarks(
            frame_bgr,
            hand_landmarks,
            self._mp_hands.HAND_CONNECTIONS,
            self._mp_styles.get_default_hand_landmarks_style(),
            self._mp_styles.get_default_hand_connections_style(),
        )

    @staticmethod
    def _fingers_up(landmarks, label: str) -> List[bool]:
        fingers = []
        thumb_tip_x = landmarks[FINGER_TIPS[0]].x
        thumb_pip_x = landmarks[FINGER_PIPS[0]].x

        if label == "Right":
            fingers.append(thumb_tip_x < thumb_pip_x - 0.02)
        else:
            fingers.append(thumb_tip_x > thumb_pip_x + 0.02)

        for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
            fingers.append(landmarks[tip_idx].y < landmarks[pip_idx].y - 0.015) #по y сравнивает координаты. Чем выше точка на экране, тем меньше её y

        return fingers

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

    @staticmethod
    def _fingers_up(points) -> List[bool]:
        wrist = points[0]

        def visible(index: int) -> bool:
            return points[index][2] >= 0.04

        def wrist_distance(index: int) -> float:
            return math.hypot(
                points[index][0] - wrist[0],
                points[index][1] - wrist[1],
            )

        thumb_up = (
            visible(0)
            and visible(3)
            and visible(4)
            and wrist_distance(4) > wrist_distance(3) * 1.10
        )

        fingers = [thumb_up]
        for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
            extended = (
                visible(0)
                and visible(tip_idx)
                and visible(pip_idx)
                and wrist_distance(tip_idx) > wrist_distance(pip_idx) * 1.10
            )
            fingers.append(extended)

        return fingers

    @staticmethod
    def _draw_hand(frame, points_px: List[Tuple[int, int]], confidences: List[float]) -> None:
        for a, b in HAND_CONNECTIONS:
            if confidences[a] >= 0.04 and confidences[b] >= 0.04:
                cv2.line(frame, points_px[a], points_px[b], (80, 220, 120), 2, cv2.LINE_AA)
        for pt, conf in zip(points_px, confidences):
            if conf >= 0.04:
                cv2.circle(frame, pt, 3, (0, 180, 255), -1, cv2.LINE_AA)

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

            label = hand["label"]
            points_px = [(int(pt[0]), int(pt[1])) for pt in points]
            confidences = [pt[2] for pt in points]
            confidence = sum(confidences) / 21.0

            readings.append(
                HandReading(
                    label=label,
                    confidence=confidence,
                    landmarks_px=points_px,
                    fingers_up=self._fingers_up(points),
                )
            )
            self._draw_hand(frame_bgr, points_px, confidences)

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

    @staticmethod
    def _fingers_up(points_xy: np.ndarray, scores: np.ndarray) -> List[bool]:
        wrist = points_xy[0]

        def visible(index: int) -> bool:
            return float(scores[index]) >= 0.20

        def wrist_distance(index: int) -> float:
            return math.hypot(
                float(points_xy[index][0] - wrist[0]),
                float(points_xy[index][1] - wrist[1]),
            )

        thumb_up = (
            visible(0)
            and visible(3)
            and visible(4)
            and wrist_distance(4) > wrist_distance(3) * 1.10
        )

        fingers = [thumb_up]
        for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
            extended = (
                visible(0)
                and visible(tip_idx)
                and visible(pip_idx)
                and wrist_distance(tip_idx) > wrist_distance(pip_idx) * 1.10
            )
            fingers.append(extended)

        return fingers

    @staticmethod
    def _draw_hand(
        frame,
        points_px: List[Tuple[int, int]],
        scores: np.ndarray,
        label: str,
    ) -> None:
        line_color = (255, 170, 40) if label == "Left" else (80, 230, 140)
        for a, b in HAND_CONNECTIONS:
            if scores[a] >= 0.20 and scores[b] >= 0.20:
                cv2.line(frame, points_px[a], points_px[b], line_color, 2, cv2.LINE_AA)
        for pt, conf in zip(points_px, scores):
            if conf >= 0.20:
                cv2.circle(frame, pt, 3, (0, 210, 255), -1, cv2.LINE_AA)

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

            points_px = [(int(pt[0]), int(pt[1])) for pt in hand_xy]
            fingers_up = self._fingers_up(hand_xy, hand_conf)

            readings.append(
                HandReading(
                    label=label,
                    confidence=mean_conf,
                    landmarks_px=points_px,
                    fingers_up=fingers_up,
                )
            )
            self._draw_hand(frame_bgr, points_px, hand_conf, label)

        return readings

    def close(self) -> None:
        self._wholebody = None


# ============================================================
# DRAWING CANVAS
# ============================================================

class DrawingCanvas:
    def __init__(self, width: int, height: int) -> None:
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self._last_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._smooth_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._previous_raw_points: Dict[str, Optional[Tuple[int, int]]] = {}
        self._speeds: Dict[str, float] = {}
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
            self._speeds[hand_key] = 0.0
            return point

        if previous_raw is not None:
            dx = point[0] - previous_raw[0]
            dy = point[1] - previous_raw[1]
            speed = math.hypot(dx, dy)
        else:
            speed = 0.0

        self._speeds[hand_key] = speed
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
        grace = self._release_grace.get(hand_key, 0) + 1
        self._release_grace[hand_key] = grace
        if grace > DRAW_RELEASE_GRACE_FRAMES:
            self._last_points[hand_key] = None

    def active_keys(self):
        return list(self._smooth_points.keys())

    def clear(self) -> None:
        self.canvas[:] = 0
        self._last_points.clear()
        self._smooth_points.clear()
        self._previous_raw_points.clear()
        self._speeds.clear()
        self._release_grace.clear()

    def reset_hand(self, hand_key: str) -> None:
        self._last_points[hand_key] = None
        self._smooth_points[hand_key] = None
        self._previous_raw_points[hand_key] = None
        self._speeds[hand_key] = 0.0
        self._release_grace[hand_key] = 0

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
    panel_h = 160 + 34 * max(len(readings), 1)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (430, panel_h), COLOR_BG, thickness=-1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:4.1f}  |  Infer: {inference_ms:5.1f} ms",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        COLOR_ACCENT,
        2,
        cv2.LINE_AA,
    )

    cv2.circle(frame, (385, 27), canvas.brush_size, canvas.brush_color, -1, cv2.LINE_AA)
    cv2.circle(frame, (385, 27), canvas.brush_size, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Model: {model_name}  (1: MP | 2: OpenPose | 3: DWPose)",
        (16, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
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

    gesture_names = {
        0: "ERASER",
        1: "DRAWING",
        2: "COLOR",
        3: "BRUSH +",
        4: "BRUSH -",
    }

    for reading in readings:
        color = COLOR_LEFT if reading.label == "Left" else COLOR_RIGHT
        finger_gesture = reading.single_finger_gesture
        gesture = "CLEAR" if reading.is_open_palm else gesture_names.get(finger_gesture, "")

        text = (
            f"{reading.label}: {reading.total_fingers} finger(s) "
            f"(conf {reading.confidence:.2f}) {gesture}"
        )
        cv2.putText(frame, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        y += 34

    if readings:
        dist = readings[0].pinch_distance()
        cv2.putText(
            frame,
            f"Pinch dist: {dist:5.0f}px",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_PINCH,
            2,
            cv2.LINE_AA,
        )


def draw_pinch_indicator(frame, reading: HandReading) -> None:
    p1 = reading.thumb_tip
    p2 = reading.index_tip
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)

    cv2.line(frame, p1, p2, COLOR_PINCH, 2, cv2.LINE_AA)
    cv2.circle(frame, p1, 6, COLOR_PINCH, -1, cv2.LINE_AA)
    cv2.circle(frame, p2, 6, COLOR_PINCH, -1, cv2.LINE_AA)
    cv2.circle(frame, mid, 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_footer(frame) -> None:
    h, _ = frame.shape[:2]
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

    canvas = DrawingCanvas(actual_w, actual_h)
    fps_counter = FPSCounter()
    stabilizers: Dict[str, GestureStabilizer] = {}
    palm_hold_frames: Dict[str, int] = {}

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
                    stabilizers.clear()
            elif active_model.startswith("DWPose"):
                readings = dwpose_tracker.process(frame)
            else:
                readings = []
            inference_ms = (time.perf_counter() - t_start) * 1000.0

            fps = fps_counter.tick()
            active_hand_keys = set()
            should_clear = False

            for i, reading in enumerate(readings):
                hand_key = f"{reading.label}_{i}"
                active_hand_keys.add(hand_key)

                if hand_key not in stabilizers:
                    stabilizers[hand_key] = GestureStabilizer()

                finger_gesture = reading.single_finger_gesture

                # 1. Ластик (большой палец)
                if finger_gesture == 0:
                    smooth_point = canvas.smooth_point(hand_key, reading.thumb_tip)
                    canvas.erase_to(hand_key, smooth_point)
                    cv2.circle(
                        frame,
                        smooth_point,
                        max(canvas.brush_size * 2, 12),
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                # 2. Рисование (указательный палец)
                elif finger_gesture == 1:
                    smooth_point = canvas.smooth_point(hand_key, reading.index_tip)
                    canvas.stroke_to(hand_key, smooth_point)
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
                    canvas.soft_release(hand_key)

                # 3. Разовые действия (строго 1 раз за показ жеста)
                triggered_action = stabilizers[hand_key].update(finger_gesture)
                if triggered_action == 2:
                    current_color = BRUSH_COLORS.index(canvas.brush_color)
                    next_color = (current_color + 1) % len(BRUSH_COLORS)
                    canvas.cycle_color(next_color)
                elif triggered_action == 3:
                    canvas.resize_brush(2)
                elif triggered_action == 4:
                    canvas.resize_brush(-2)

                # 4. Очистка холста при удержании открытой ладони 5 кадров подряд
                if reading.is_open_palm:
                    palm_hold_frames[hand_key] = palm_hold_frames.get(hand_key, 0) + 1
                    if palm_hold_frames[hand_key] == 5:
                        should_clear = True
                else:
                    palm_hold_frames[hand_key] = 0

                draw_pinch_indicator(frame, reading)

            for key in canvas.active_keys():
                if key not in active_hand_keys:
                    canvas.reset_hand(key)

            for key in list(stabilizers.keys()):
                if key not in active_hand_keys:
                    stabilizers.pop(key, None)
                    palm_hold_frames.pop(key, None)

            if should_clear:
                canvas.clear()

            canvas.composite_onto(frame)
            draw_hud(frame, fps, inference_ms, readings, canvas, active_model)
            draw_footer(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("1"):
                if active_model != "MediaPipe":
                    if openpose_tracker is not None:
                        openpose_tracker.close()
                        openpose_tracker = None
                    active_model = "MediaPipe"
                    stabilizers.clear()
                    for hand_key in canvas.active_keys():
                        canvas.reset_hand(hand_key)
                    print("Selected model: MediaPipe")

            elif key == ord("2"):
                if active_model != "OpenPose":
                    print("Starting OpenPose... please wait.")
                    try:
                        openpose_tracker = OpenPoseBridge()
                        active_model = "OpenPose"
                        stabilizers.clear()
                        for hand_key in canvas.active_keys():
                            canvas.reset_hand(hand_key)
                        print("Selected model: OpenPose")
                    except Exception as error:
                        openpose_tracker = None
                        active_model = "MediaPipe"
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
                        stabilizers.clear()
                        for hand_key in canvas.active_keys():
                            canvas.reset_hand(hand_key)
                        print(f"Selected model: {active_model}")
                    except Exception as error:
                        active_model = "MediaPipe"
                        print(f"Could not start DWPose: {error}")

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