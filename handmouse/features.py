"""Image-plane hand geometry and the calibrated physical pointer mapping."""

from dataclasses import asdict, dataclass
from functools import cache
import json
from math import cos, dist, hypot, isfinite, radians
from pathlib import Path
from typing import Mapping, Sequence, TypeVar


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.json"
Point = tuple[float, float]
Pixel = tuple[int, int]
Coordinate = TypeVar("Coordinate", int, float)
TIPS = (8, 12, 16, 20)
PALM_POINTS = (0, 5, 9, 13, 17)
HAND_LABELS = ("Left", "Right")


def load_config(path=DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@cache
def default_geometry() -> Mapping[str, float]:
    return load_config()["geometry"]


@dataclass(frozen=True, slots=True)
class Screen:
    left: int
    top: int
    width: int
    height: int
    dpi_x: int
    dpi_y: int

    def __post_init__(self) -> None:
        if not all(type(value) is int for value in asdict(self).values()):
            raise ValueError("screen coordinates, size and DPI must be integers")
        if min(self.width, self.height) < 2 or min(self.dpi_x, self.dpi_y) <= 0:
            raise ValueError("invalid physical screen size or DPI")


def display_point(raw_xy: Point, mirror: bool) -> Point:
    x, y = raw_xy
    return (1.0 - x if mirror else x), y


@dataclass(frozen=True, slots=True)
class Calibration:
    capture_size: tuple[int, int]
    screen: Screen
    handedness: str
    dominant_hand: str
    mirror: bool
    bounds: tuple[float, float, float, float]
    center: Point

    def __post_init__(self) -> None:
        width, height = self.capture_size
        if any(type(value) is not int or value <= 0 for value in (width, height)):
            raise ValueError("calibration needs a positive integer capture size")
        if self.handedness not in HAND_LABELS or self.dominant_hand not in HAND_LABELS:
            raise ValueError("calibration needs a physical hand and a native model hand label")
        if type(self.mirror) is not bool:
            raise ValueError("calibration mirror must be a boolean")
        left, top, right, bottom = self.bounds
        center_x, center_y = self.center
        if not (0 <= left < center_x < right <= 1 and 0 <= top < center_y < bottom <= 1):
            raise ValueError("the center must lie strictly inside the normalized comfort rectangle")

    @classmethod
    def load(cls, path) -> "Calibration":
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if values.get("version") != 1:
            raise ValueError("unsupported calibration version")
        return cls(
            capture_size=tuple(values["capture_size"]),
            screen=Screen(**values["screen"]),
            handedness=values["handedness"],
            dominant_hand=values["dominant_hand"],
            mirror=values["mirror"],
            bounds=tuple(values["bounds"]),
            center=tuple(values["center"]),
        )

    def as_record(self) -> dict:
        return {"version": 1, **asdict(self)}

    def clamp_pointer(
        self, point: tuple[Coordinate, Coordinate],
    ) -> tuple[Coordinate, Coordinate]:
        x, y = point
        screen = self.screen
        return (
            min(max(x, screen.left), screen.left + screen.width - 1),
            min(max(y, screen.top), screen.top + screen.height - 1),
        )

    def map_pointer_unclamped(self, raw_xy: Point) -> Point:
        x, y = display_point(raw_xy, self.mirror)
        left, top, right, bottom = self.bounds
        screen = self.screen
        return (
            screen.left + (x - left) / (right - left) * (screen.width - 1),
            screen.top + (y - top) / (bottom - top) * (screen.height - 1),
        )

    def map_pointer_float(self, raw_xy: Point) -> Point:
        return self.clamp_pointer(self.map_pointer_unclamped(raw_xy))

    def map_pointer(self, raw_xy: Point) -> Pixel:
        x, y = self.map_pointer_unclamped(raw_xy)
        return self.clamp_pointer((round(x), round(y)))


@dataclass(frozen=True, slots=True)
class GripGeometry:
    finger_span: float
    shortest_finger_span: float
    index_reach: float
    thumb_reach: float
    thumb_lift: float
    thumb_rise: float
    thumb_upward: float


@dataclass(frozen=True, slots=True)
class HandFeatures:
    handedness: str
    palm: Point
    scale: float
    pointer: Point
    thumb_distances: dict[int, float]
    extended: tuple[bool, bool, bool, bool]
    v_gap: float
    scroll_center: Point
    palm_spread: float
    thumb_extended: bool
    mode_label: str | None = None
    grip: GripGeometry | None = None
    palm_label: str | None = None


def _straight(a: Point, joint: Point, b: Point, cosine_limit: float) -> bool:
    first_x, first_y = a[0] - joint[0], a[1] - joint[1]
    last_x, last_y = b[0] - joint[0], b[1] - joint[1]
    lengths = hypot(first_x, first_y) * hypot(last_x, last_y)
    return lengths > 0 and first_x * last_x + first_y * last_y <= cosine_limit * lengths


def hand_features(
    landmarks: Sequence[Sequence[float]], handedness: str | None, width: int, height: int,
    geometry: Mapping[str, float] | None = None,
) -> HandFeatures | None:
    if (
        handedness not in HAND_LABELS or min(width, height) <= 0 or len(landmarks) != 21
        or any(
            len(point) != 3 or not all(isfinite(value) for value in point)
            or not all(-0.35 <= value <= 1.35 for value in point[:2])
            for point in landmarks
        )
    ):
        return None
    if geometry is None:
        geometry = default_geometry()
    points = tuple((point[0] * width, point[1] * height) for point in landmarks)
    scale = (dist(points[0], points[9]) + dist(points[5], points[17])) / 2
    if scale < geometry["min_palm_scale_px"]:
        return None
    palm = (
        sum(points[index][0] for index in PALM_POINTS) / len(PALM_POINTS),
        sum(points[index][1] for index in PALM_POINTS) / len(PALM_POINTS),
    )
    finger_limit = cos(radians(geometry["finger_angle_deg"]))
    thumb_limit = cos(radians(geometry["thumb_angle_deg"]))
    span = geometry["finger_span_scales"] * scale
    extended = tuple(
        dist(points[tip - 3], points[tip]) >= span
        and _straight(*points[tip - 3:tip], finger_limit)
        and _straight(*points[tip - 2:tip + 1], finger_limit)
        for tip in TIPS
    )
    gaps = tuple(dist(points[a], points[b]) / scale for a, b in zip(TIPS, TIPS[1:]))
    finger_spans = tuple(dist(points[tip - 3], points[tip]) / scale for tip in TIPS)
    thumb_rise = points[2][1] - points[4][1]
    thumb_span = dist(points[2], points[4])
    return HandFeatures(
        handedness=handedness,
        palm=palm,
        scale=scale,
        pointer=tuple(landmarks[8][:2]),
        thumb_distances={tip: dist(points[4], points[tip]) / scale for tip in TIPS},
        extended=extended,
        v_gap=gaps[0],
        scroll_center=((points[8][0] + points[12][0]) / 2, (points[8][1] + points[12][1]) / 2),
        palm_spread=min(gaps),
        thumb_extended=_straight(*points[1:4], thumb_limit) and _straight(*points[2:5], thumb_limit),
        grip=GripGeometry(
            max(finger_spans), min(finger_spans),
            dist(points[8], palm) / scale, dist(points[4], palm) / scale,
            (palm[1] - points[4][1]) / scale, thumb_rise / scale,
            thumb_rise / thumb_span if thumb_span else 0.,
        ),
    )
