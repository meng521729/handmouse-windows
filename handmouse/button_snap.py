"""Button attraction and palm departure, independent of mouse button ownership."""

from dataclasses import dataclass
from math import dist, hypot

from handmouse.features import Calibration, Pixel


MS = 1_000_000


@dataclass(frozen=True, slots=True)
class SnapSettings:
    enter_px: int = 16
    ambiguity_px: int = 8
    speed_px_s: int = 100
    dwell_ms: int = 120
    exit_palm_px: int = 40
    exit_hold_ms: int = 90
    rearm_px: int = 28
    return_ms: int = 120


@dataclass(frozen=True, slots=True)
class Target:
    key: tuple[int, ...]
    bounds: tuple[int, int, int, int]
    point: Pixel
    hwnd: int
    hit_hwnd: int

    def distance(self, point):
        left, top, right, bottom = self.bounds
        x, y = point
        return hypot(max(left - x, 0, x - (right - 1)), max(top - y, 0, y - (bottom - 1)))


class ButtonSnap:
    def __init__(self, calibration: Calibration, discovery, settings=SnapSettings()):
        self.calibration = calibration
        self.discovery = discovery
        self.settings = settings
        self.reset()

    def reset(self):
        self.target = self.blocked = None
        self._candidate = self._previous = self._palm_origin = self._exit = self._return = None
        self.reason = "free"
        self.palm_delta = None
        self.jump_px = None

    @property
    def phase(self):
        if self.target:
            return "attached"
        if self._return:
            return "return"
        return "free"

    def palm_pixels(self, palm):
        return self.calibration.map_pointer_unclamped(
            tuple(value / size for value, size in zip(palm, self.calibration.capture_size)))

    def _depart(self, free, displayed, now, reason):
        self.blocked, self.target = self.target, None
        self._exit = self._candidate = None
        self.return_from(free, displayed, now)
        self.reason = reason

    def return_from(self, free, displayed, now):
        self._return = now, tuple(a - b for a, b in zip(displayed, free))
        self.jump_px = 0.0

    def drag(self, previous, point):
        if self.target:
            self.blocked = self.target
        self.target = self._candidate = self._exit = self._return = self._previous = None
        self.reason = "drag_takeover"
        self.jump_px = dist(previous, point)

    def held(self, palm):
        self.reason = "attached"
        self.palm_delta = tuple(a - b for a, b in zip(self.palm_pixels(palm), self._palm_origin))
        targets = self.discovery.targets(refresh=False, keep=self.target)
        if self.target and self.target not in targets:
            self.blocked, self.target = self.target, None
            self._exit = None
            self.reason = "held_target_unavailable"

    def aim(self, free, raw, palm, displayed, now, *, eligible, preparing=False):
        s = self.settings
        targets = self.discovery.targets(refresh=eligible or (preparing and self.target is not None),
                                         near=(free, s.enter_px + s.ambiguity_px), keep=self.target)
        self.reason = "attached" if self.target else "free"
        self.jump_px = None
        speed = float("inf")
        if self._previous:
            stamp, previous_free, previous_raw = self._previous
            speed = max(dist(previous_free, free), dist(previous_raw, raw)) * 1e9 / (now - stamp)
        self._previous = now, free, raw
        if self.target:
            if self.target not in targets or not (eligible or preparing):
                reason = "target_unavailable" if self.target not in targets else "mode_changed"
                self._depart(free, displayed, now, reason)
            else:
                here = self.palm_pixels(palm)
                dx, dy = self.palm_delta = tuple(a - b for a, b in zip(here, self._palm_origin))
                radius = hypot(dx, dy)
                if preparing or radius < s.exit_palm_px:
                    self._exit = None
                elif self._exit is None:
                    self._exit = now, (dx / radius, dy / radius)
                else:
                    since, (ux, uy) = self._exit
                    if dx * ux + dy * uy < s.exit_palm_px:
                        self._exit = now, (dx / radius, dy / radius)
                    elif now - since >= s.exit_hold_ms * MS:
                        self._depart(free, displayed, now, "palm_exit")
                if self.target:
                    return self.target.point
        if self.blocked and self.blocked.distance(free) > s.rearm_px:
            self.blocked = None
        if self._return:
            since, offset = self._return
            remaining = 1 - (now - since) / (s.return_ms * MS)
            if remaining > 0:
                return self.calibration.clamp_pointer(
                    tuple(round(x + remaining * d) for x, d in zip(free, offset)))
            self._return = None
        self.palm_delta = None
        nearby = sorted(((item.distance(free), item) for item in targets), key=lambda pair: pair[0])
        if (not eligible or speed > s.speed_px_s or not nearby
                or nearby[0][0] > s.enter_px
                or (self.blocked and nearby[0][1].key == self.blocked.key)
                or (len(nearby) > 1 and nearby[1][0] - nearby[0][0] <= s.ambiguity_px)):
            self._candidate = None
            return free
        candidate = nearby[0][1]
        if self._candidate is None or self._candidate[0] != candidate:
            self._candidate = candidate, now
        elif now - self._candidate[1] >= s.dwell_ms * MS:
            self.target = candidate
            self._palm_origin = self.palm_pixels(palm)
            self.palm_delta = (0.0, 0.0)
            self.reason = "acquired"
            return candidate.point
        return free
