"""Causal pointer filters for the direct mouse policy."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import expm1, hypot, isfinite, tau

from handmouse.features import Calibration, HandFeatures, Point


@dataclass(frozen=True, slots=True)
class PalmSettings:
    palm_smoothing_ms: float = 110
    local_smoothing_ms: float = 220
    dead_zone_px: float = 0
    translation_filter: str = "ema"

    @classmethod
    def from_config(cls, values: Mapping) -> "PalmSettings":
        if not isinstance(values, Mapping):
            raise ValueError("pointer palm settings must be an object")
        defaults = cls()
        return cls(values.get("palm_smoothing_ms", defaults.palm_smoothing_ms),
                   values.get("local_smoothing_ms", defaults.local_smoothing_ms),
                   values.get("dead_zone_px", defaults.dead_zone_px),
                   values.get("translation_filter", defaults.translation_filter))

    def __post_init__(self) -> None:
        if self.translation_filter not in ("ema", "adaptive"):
            raise ValueError("palm translation_filter must be ema or adaptive")
        for name in ("palm_smoothing_ms", "local_smoothing_ms"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"invalid palm pointer setting {name}")
        radius = self.dead_zone_px
        if type(radius) not in (int, float) or not isfinite(radius) or radius < 0:
            raise ValueError("invalid palm pointer setting dead_zone_px")


class PalmPointer:
    """Filter palm translation and tip-relative motion in camera pixels."""

    def __init__(self, settings: PalmSettings, calibration: Calibration,
                 adaptive_settings: "AdaptiveSettings | None" = None) -> None:
        self.settings = settings
        self.calibration = calibration
        self._adaptive = None
        if settings.translation_filter == "adaptive":
            self._adaptive = AdaptivePointer(adaptive_settings or AdaptiveSettings())
            left, top, right, bottom = calibration.bounds
            width, height = calibration.capture_size
            # Convert displacements to screen pixels without clipping off-screen palms.
            self._gain_x = max(1, calibration.screen.width - 1) / ((right - left) * width)
            self._gain_y = max(1, calibration.screen.height - 1) / ((bottom - top) * height)
        self.reset()

    def reset(self) -> None:
        if self._adaptive is not None:
            self._adaptive.reset()
        self._palm = None
        self._offset = None
        self._captured_ns = None

    @staticmethod
    def _blend(previous: Point, current: Point, weight: float) -> Point:
        x, y = previous
        return x + weight * (current[0] - x), y + weight * (current[1] - y)

    def update(self, hand: HandFeatures, captured_ns: int) -> Point:
        width, height = self.calibration.capture_size
        palm = hand.palm
        offset = hand.pointer[0] * width - palm[0], hand.pointer[1] * height - palm[1]
        if self._adaptive is not None:
            scaled = palm[0] * self._gain_x, palm[1] * self._gain_y
            x, y = self._adaptive.update(scaled, captured_ns)
            self._palm = x / self._gain_x, y / self._gain_y
        if self._captured_ns is None:
            if self._adaptive is None:
                self._palm = palm
            self._offset = offset
            self._captured_ns = captured_ns
        elif captured_ns > self._captured_ns:
            dt_ms = (captured_ns - self._captured_ns) / 1_000_000
            if self._adaptive is None:
                self._palm = self._blend(self._palm, palm, -expm1(-dt_ms / self.settings.palm_smoothing_ms))
            self._offset = self._blend(self._offset, offset, -expm1(-dt_ms / self.settings.local_smoothing_ms))
            self._captured_ns = captured_ns
        x = (self._palm[0] + self._offset[0]) / width
        y = (self._palm[1] + self._offset[1]) / height
        return self.calibration.map_pointer_float((x, y))

    def reanchor(self, point: Point, captured_ns: int) -> None:
        """Resume from the last output when a held pointer was rebased."""
        if self._palm is None:
            return
        screen = self.calibration.screen
        width, height = self.calibration.capture_size
        left, top, right, bottom = self.calibration.bounds
        x = left + (point[0] - screen.left) * (right - left) / (screen.width - 1)
        y = top + (point[1] - screen.top) * (bottom - top) / (screen.height - 1)
        camera_x = (1 - x if self.calibration.mirror else x) * width
        self._offset = camera_x - self._palm[0], y * height - self._palm[1]
        self._captured_ns = captured_ns


@dataclass(frozen=True, slots=True)
class AdaptiveSettings:
    min_cutoff_hz: float = 0.60
    beta_per_px: float = 0.0075
    derivative_cutoff_hz: float = 1.30
    max_cutoff_hz: float = 7.0

    @classmethod
    def from_config(cls, values: Mapping) -> "AdaptiveSettings":
        if not isinstance(values, Mapping):
            raise ValueError("pointer adaptive settings must be an object")
        defaults = cls()
        parameters = {name: values.get(name, getattr(defaults, name)) for name in (
            "min_cutoff_hz", "beta_per_px", "derivative_cutoff_hz", "max_cutoff_hz",
        )}
        return cls(**parameters)

    def __post_init__(self) -> None:
        for name in ("min_cutoff_hz", "beta_per_px", "derivative_cutoff_hz", "max_cutoff_hz"):
            value = getattr(self, name)
            if (type(value) not in (int, float) or not isfinite(value)
                    or value < 0 or (name != "beta_per_px" and value == 0)):
                raise ValueError(f"invalid adaptive pointer setting {name}")
        if self.max_cutoff_hz < self.min_cutoff_hz:
            raise ValueError("adaptive max_cutoff_hz must be at least min_cutoff_hz")


class AdaptivePointer:
    def __init__(self, settings: AdaptiveSettings) -> None:
        self.settings = settings
        self.reset()

    def reset(self, point: Point | None = None, captured_ns: int | None = None) -> None:
        self.point = point
        self._raw_point = point
        self._captured_ns = captured_ns
        self._raw_velocity = (0.0, 0.0)
        self._velocity = (0.0, 0.0)
        self.speed_px_s = 0.0
        self.cutoff_hz = self.settings.min_cutoff_hz

    def update(self, point: Point, captured_ns: int) -> Point:
        if self._captured_ns is None:
            self.reset(point, captured_ns)
            return point
        if captured_ns <= self._captured_ns:
            return self.point

        dt = (captured_ns - self._captured_ns) / 1_000_000_000
        vx = (point[0] - self._raw_point[0]) / dt
        vy = (point[1] - self._raw_point[1]) / dt
        speed = hypot(vx, vy)
        confirmed_fraction = 0.0
        if speed:
            previous_x, previous_y = self._raw_velocity
            # Only adjacent steps in a consistent direction can turn up the cutoff.
            # Project the preceding step onto this direction and use the weaker speed.
            projected_speed = previous_x * (vx / speed) + previous_y * (vy / speed)
            confirmed_fraction = min(1.0, max(0.0, projected_speed / speed))
        velocity_weight = -expm1(-tau * self.settings.derivative_cutoff_hz * dt)
        old_vx, old_vy = self._velocity
        self._velocity = (
            old_vx + velocity_weight * (confirmed_fraction * vx - old_vx),
            old_vy + velocity_weight * (confirmed_fraction * vy - old_vy),
        )
        self.speed_px_s = hypot(*self._velocity)
        self.cutoff_hz = min(self.settings.max_cutoff_hz,
                             self.settings.min_cutoff_hz + self.settings.beta_per_px * self.speed_px_s)
        weight = -expm1(-tau * self.cutoff_hz * dt)
        x, y = self.point
        self.point = (x + weight * (point[0] - x), y + weight * (point[1] - y))
        self._raw_point = point
        self._raw_velocity = (vx, vy)
        self._captured_ns = captured_ns
        return self.point
