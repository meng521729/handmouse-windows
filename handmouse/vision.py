"""Run the official Hand Landmarker on an unmirrored BGR input."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

import cv2
import mediapipe as mp
import numpy as np


DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task"
PALM = (0, 1, 5, 9, 13, 17, 0)
FINGERS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
TIPS = frozenset((4, 8, 12, 16, 20))
RGB_IMAGE = mp.ImageFormat.SRGB


@dataclass(frozen=True)
class Observation:
    timestamp_ms: int
    inference_ms: float
    landmarks: tuple[tuple[float, float, float], ...]
    handedness: str | None
    handedness_score: float | None

    @property
    def has_hand(self) -> bool:
        return bool(self.landmarks)


class HandTracker:
    """Explicit CPU delegate and synchronous IMAGE or VIDEO inference."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, *, video: bool = False, num_hands: int = 1):
        if num_hands not in (1, 2):
            raise ValueError("HandTracker supports one or two hand candidates")
        self._video = video
        self._num_hands = num_hands
        self._previous_timestamp_ms = -1
        self._task = None
        self._model_path = Path(model_path)

    def __enter__(self):
        try:
            model = self._model_path.read_bytes()
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Model missing: {self._model_path}. Run python -m tools.fetch_model."
            ) from error

        vision = mp.tasks.vision
        base_options = mp.tasks.BaseOptions(
            model_asset_buffer=model, delegate=mp.tasks.BaseOptions.Delegate.CPU
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO if self._video else vision.RunningMode.IMAGE,
            num_hands=self._num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._previous_timestamp_ms = -1
        self._task = vision.HandLandmarker.create_from_options(options)
        return self

    def __exit__(self, *_exc):
        task, self._task = self._task, None
        if task is not None:
            task.close()

    def detect(self, bgr: np.ndarray, timestamp_ms: int | None = None) -> Observation:
        """Keep the Stage 1 single-observation API, including empty-frame timing."""
        timestamp_ms, inference_ms, candidates = self._detect(bgr, timestamp_ms)
        return candidates[0] if candidates else Observation(timestamp_ms, inference_ms, (), None, None)

    def detect_candidates(
        self, bgr: np.ndarray, timestamp_ms: int | None = None,
    ) -> tuple[Observation, ...]:
        """Candidate observations from one inference on the same source frame."""
        return self._detect(bgr, timestamp_ms)[2]

    def _detect(self, bgr: np.ndarray, timestamp_ms: int | None):
        if self._task is None:
            raise RuntimeError("Use HandTracker as a context manager before calling detect().")
        if timestamp_ms is None:
            timestamp_ms = perf_counter_ns() // 1_000_000
        if self._video:
            timestamp_ms = max(timestamp_ms, self._previous_timestamp_ms + 1)
            self._previous_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=RGB_IMAGE, data=rgb)
        start = perf_counter_ns()
        if self._video:
            result = self._task.detect_for_video(image, timestamp_ms)
        else:
            result = self._task.detect(image)
        inference_ms = (perf_counter_ns() - start) / 1_000_000

        candidates = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = tuple((point.x, point.y, point.z) for point in landmarks)
            if len(points) != 21 or not all(isfinite(value) for point in points for value in point):
                continue
            categories = result.handedness[index] if index < len(result.handedness) else ()
            category = categories[0] if categories else None
            handedness = category.category_name if category else None
            score = category.score if category and isfinite(category.score) else None
            candidates.append(Observation(timestamp_ms, inference_ms, points, handedness, score))
        return timestamp_ms, inference_ms, tuple(candidates)


def read_image(path: Path) -> np.ndarray:
    data = Path(path).read_bytes()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def write_image(path: Path, bgr: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, bgr)
    if not ok:
        raise OSError(f"Could not encode image: {path}")
    path.write_bytes(encoded.tobytes())


def draw_landmarks(bgr: np.ndarray, observation: Observation, *, mirror: bool = False) -> np.ndarray:
    display = cv2.flip(bgr, 1) if mirror else bgr.copy()
    if not observation.has_hand:
        return display

    height, width = display.shape[:2]
    pixels = []
    for x, y, _ in observation.landmarks:
        px = min(max(int(x * width), 0), width - 1)
        py = min(max(int(y * height), 0), height - 1)
        pixels.append((width - 1 - px if mirror else px, py))

    thickness = max(2, min(width, height) // 225)
    green = (65, 235, 40)
    orange = (30, 150, 255)
    for chain in (PALM, *FINGERS):
        for start, end in zip(chain, chain[1:]):
            cv2.line(display, pixels[start], pixels[end], green, thickness, cv2.LINE_AA)
    for index, pixel in enumerate(pixels):
        is_tip = index in TIPS
        color = orange if is_tip else (255, 255, 255)
        radius = thickness + (3 if is_tip else 1)
        cv2.circle(display, pixel, radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(display, pixel, radius, color, -1, cv2.LINE_AA)
    return display
