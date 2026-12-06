"""The left-button lock point and palm-to-drag handoff."""

from collections import deque
from dataclasses import dataclass
from math import dist
from statistics import median

from handmouse.features import Calibration, Pixel, Point


MS = 1_000_000


@dataclass(frozen=True, slots=True)
class AnchorSettings:
    prepare_threshold: float = .50
    prepare_ms: int = 180
    history_ms: int = 120
    stable_ms: int = 60
    stable_radius_px: float = 4
    max_distance_px: float = 48
    drag_min_px: float = 8
    drag_confirm_ms: int = 50
    drag_ramp_ms: int = 75
    release_ramp_ms: int = 100


class AnchorAim:
    def __init__(self, calibration: Calibration, drag_rectangle_px: tuple[int, int], *, prefreeze=False):
        if len(drag_rectangle_px) != 2 or min(drag_rectangle_px) <= 0:
            raise ValueError("anchor requires a positive Windows drag rectangle")
        self.calibration = calibration
        self.drag_rectangle = drag_rectangle_px
        self.prefreeze = prefreeze
        self.settings = AnchorSettings()
        self.history = deque()
        self.reset()

    def reset(self):
        self.clear_aim()
        self.lock = self.origin = self.drag_at = self.drag_since = None
        self.dragging = False
        self.lock_age_ms = None
        self.lock_reason = None

    def clear_aim(self):
        self.history.clear()
        self.prepare_since = self.prepared = self.offset_since = self.offset = None
        self.frozen_point = None
        self._prepare_ready = False

    def _prune(self, now):
        while self.history and now - self.history[0][0] > self.settings.history_ms * MS:
            self.history.popleft()

    def prepare(self, distance, now):
        if self.prefreeze:
            if distance > self.settings.prepare_threshold:
                self.prepare_since = None
                self._prepare_ready = True
            elif self._prepare_ready:
                self.prepare_since = now
                self._prepare_ready = False
            return
        self._prune(now)
        if distance > self.settings.prepare_threshold:
            self.prepare_since = self.prepared = None
        elif self.prepare_since is None:
            self.prepare_since = now
            if not self.history:
                return
            latest, previous = self.history[-1]
            window = [(stamp, point) for stamp, point in self.history
                      if latest - stamp <= self.settings.stable_ms * MS]
            center = tuple(round(median(axis)) for axis in zip(*(point for _, point in window)))
            stable = (len(window) >= 3 and latest - window[0][0] >= self.settings.stable_ms * MS / 2
                      and max(dist(point, center) for _, point in window) <= self.settings.stable_radius_px)
            self.prepared = latest, center if stable else previous, "stable" if stable else "last_display"

    def interrupt_prepare(self):
        if self.prefreeze:
            self.prepare_since = None
            self._prepare_ready = False
        else:
            self.clear_aim()

    def observe(self, now, point):
        if not self.prefreeze and self.prepare_since is None:
            self._prune(now)
            self.history.append((now, point))

    def begin(self, now, current: Pixel, palm: Point, *, snapped: Pixel | None = None) -> Pixel:
        point, age, reason = current, None, "no_history"
        if self.prefreeze:
            if self.prepare_since is not None:
                age = (now - self.prepare_since) / MS
            reason = "prefrozen" if self.frozen_point is not None else "prefreeze_follow"
        elif self.prepare_since is not None and now - self.prepare_since > self.settings.prepare_ms * MS:
            reason = "prepare_expired"
        elif self.prepared is not None:
            stamp, saved, reason = self.prepared
            age = (now - stamp) / MS
            if age > self.settings.prepare_ms:
                reason = "anchor_too_old"
            elif dist(saved, current) > self.settings.max_distance_px:
                reason = "anchor_too_far"
            else:
                point = saved
        if snapped is not None:
            point, reason = snapped, "button_snap"
        self.reset()
        self.lock, self.origin = point, self._palm(palm)
        self.lock_age_ms, self.lock_reason = age, reason
        return point

    def _palm(self, palm):
        return self.calibration.map_pointer_unclamped(tuple(x / s for x, s in zip(palm, self.calibration.capture_size)))

    def cancel_drag_candidate(self):
        self.drag_since = None

    def resume(self, point, palm, now):
        self.lock, self.origin = point, self._palm(palm)
        self.drag_since = None
        self.drag_at = now if self.dragging else None

    def held_point(self, palm: Point, now) -> Pixel:
        here = self._palm(palm)
        dx, dy = (x - y for x, y in zip(here, self.origin))
        if not self.dragging:
            width, height = self.drag_rectangle
            if dist(here, self.origin) < self.settings.drag_min_px or (2 * abs(dx) < width and 2 * abs(dy) < height):
                self.drag_since = None
            elif self.drag_since is None:
                self.drag_since = now
            elif now - self.drag_since >= self.settings.drag_confirm_ms * MS:
                self.dragging = True
                self.origin, self.drag_at = here, now
            return self.lock
        weight = min(1, (now - self.drag_at) / (self.settings.drag_ramp_ms * MS))
        return self.calibration.clamp_pointer((round(self.lock[0] + weight * dx), round(self.lock[1] + weight * dy)))

    def release(self, now, held_output, absolute_point):
        self.reset()
        self._start_return(now, held_output, absolute_point)

    def _start_return(self, now, displayed, point):
        self.offset_since = now
        self.offset = tuple(x - y for x, y in zip(displayed, point))

    def return_to_aim(self, point, now, displayed=None):
        if self.prefreeze:
            if self.prepare_since is not None and now - self.prepare_since < self.settings.prepare_ms * MS:
                if self.frozen_point is None:
                    self.frozen_point = displayed
                if self.frozen_point is not None:
                    return self.frozen_point
            if self.frozen_point is not None:
                self._start_return(now, self.frozen_point, point)
                self.frozen_point = None
        if self.offset_since is None:
            return point
        remaining = 1 - (now - self.offset_since) / (self.settings.release_ramp_ms * MS)
        if remaining <= 0:
            self.offset_since = self.offset = None
            return point
        return self.calibration.clamp_pointer(tuple(round(x + remaining * d) for x, d in zip(point, self.offset)))
