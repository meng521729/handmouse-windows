"""Deterministic mouse policies. The caller owns Win32 and serializes this FSM."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import dist, expm1, hypot, isfinite, trunc

from handmouse.aim import AnchorAim
from handmouse.button_snap import ButtonSnap
from handmouse.events import Button, Kind
from handmouse.features import Calibration, HandFeatures
from handmouse.gestures import bindings, mode_candidates
from handmouse.pointer_filter import AdaptivePointer, AdaptiveSettings, PalmPointer, PalmSettings


Pixel = tuple[int, int]
Point = tuple[float, float]
TIMINGS = (
    "close_ms", "open_ms", "rearm_ms", "max_frame_gap_ms", "loss_grace_ms",
    "v_enter_ms", "v_exit_ms", "palm_dwell_ms", "scroll_idle_ms",
)
GEOMETRY = (
    "pinch_close", "pinch_open", "pinch_ambiguity", "hand_max_jump_scales",
    "hand_min_scale_ratio", "hand_max_scale_ratio", "hand_identity_margin_scales",
    "palm_max_speed_scales_s", "scroll_step_scales", "scroll_dead_zone_scales",
    "scroll_axis_ratio", "scroll_max_steps",
)


@dataclass(frozen=True, slots=True)
class FSMSettings:
    geometry: Mapping[str, float]
    timing_ns: Mapping[str, int]
    pointer_smoothing_ns: int = 0
    hover_dwell_ns: int = 600_000_000
    hover_radius_px: float = 18
    hover_lock_ns: int = 1_000_000_000
    adaptive: AdaptiveSettings = AdaptiveSettings()
    palm: PalmSettings = PalmSettings()

    @classmethod
    def from_config(cls, config: Mapping) -> "FSMSettings":
        geometry = dict(config["geometry"])
        timing = config["timing"]
        for section, keys in ((geometry, GEOMETRY), (timing, TIMINGS)):
            for key in keys:
                value = section[key]
                if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                    raise ValueError(f"{key} must be a positive finite number")
        if geometry["pinch_close"] >= geometry["pinch_open"]:
            raise ValueError("pinch_close must be smaller than pinch_open")
        if not geometry["hand_min_scale_ratio"] <= 1 <= geometry["hand_max_scale_ratio"]:
            raise ValueError("hand scale ratio bounds must contain 1")
        steps = geometry["scroll_max_steps"]
        if type(steps) is not int or steps > 273:
            raise ValueError("scroll_max_steps must be an integer from 1 through 273")
        if geometry["scroll_axis_ratio"] < 1:
            raise ValueError("scroll_axis_ratio must be at least 1")
        if timing["max_frame_gap_ms"] >= timing["loss_grace_ms"]:
            raise ValueError("max_frame_gap_ms must be smaller than loss_grace_ms")
        timing_ns = {key: round(timing[key] * 1_000_000) for key in TIMINGS}
        if min(timing_ns.values()) <= 0:
            raise ValueError("all timings must be at least one nanosecond")
        pointer = config.get("pointer", {})
        smoothing_ms = pointer.get("smoothing_ms", 0)
        if type(smoothing_ms) not in (int, float) or not isfinite(smoothing_ms) or smoothing_ms < 0:
            raise ValueError("pointer smoothing_ms must be a nonnegative finite number")
        hover = {name: pointer.get(name, default) for name, default in (
            ("hover_dwell_ms", 600), ("hover_radius_px", 18), ("hover_lock_ms", 1000),
        )}
        for name, value in hover.items():
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"pointer {name} must be a positive finite number")
        return cls(geometry, timing_ns, round(smoothing_ms * 1_000_000),
                   round(hover["hover_dwell_ms"] * 1_000_000), hover["hover_radius_px"],
                   round(hover["hover_lock_ms"] * 1_000_000),
                   AdaptiveSettings.from_config(pointer.get("adaptive", {})),
                   PalmSettings.from_config(pointer.get("palm", {})))


@dataclass(frozen=True, slots=True)
class Action:
    kind: Kind
    x: int
    y: int
    button: Button | None = None
    delta: int | None = None
    reason: str = ""


class DirectFSM:
    """Map one preferred hand to action intents using capture and wall clocks.

    Capture time measures uninterrupted gestures. Wall time expires stale evidence
    and outstanding holds even when the camera or inference thread stops producing.
    """

    def __init__(
        self, settings: FSMSettings, preferred_hand: str,
        map_pointer: Callable[[Point], Pixel], *,
        clamp_pointer: Callable[[Pixel], Pixel] | None = None, mirror: bool = True,
        hover_lock: bool = False, pointer_filter: str = "ema",
        map_pointer_float: Callable[[Point], Point] | None = None,
        palm_calibration: Calibration | None = None,
        anchor: AnchorAim | None = None,
        button_snap: ButtonSnap | None = None,
        snap_drag_aim: AnchorAim | None = None,
    ) -> None:
        if preferred_hand not in ("Left", "Right"):
            raise ValueError("preferred_hand must be Left or Right")
        if pointer_filter not in ("ema", "adaptive", "palm"):
            raise ValueError("pointer_filter must be ema, adaptive or palm")
        if pointer_filter == "adaptive" and map_pointer_float is None:
            raise ValueError("adaptive filtering requires a floating point pointer mapping")
        if pointer_filter == "palm" and palm_calibration is None:
            raise ValueError("palm filtering requires a calibration")
        if anchor is not None and hover_lock:
            raise ValueError("anchor and hover lock cannot be combined")
        if button_snap is not None and (hover_lock or (anchor is None and snap_drag_aim is None)):
            raise ValueError("button snap needs a drag aim and cannot be combined with hover lock")
        self.anchor = anchor
        self.button_snap = button_snap
        self._snap_drag_aim = snap_drag_aim
        self._snap_hold = None
        self.geometry = settings.geometry
        self.timing = settings.timing_ns
        self._smoothing_ns = settings.pointer_smoothing_ns
        self.pointer_filter = pointer_filter
        self._adaptive = AdaptivePointer(settings.adaptive) if pointer_filter == "adaptive" else None
        self._palm_pointer = PalmPointer(settings.palm, palm_calibration, settings.adaptive) if pointer_filter == "palm" else None
        self._dead_zone_px = settings.palm.dead_zone_px if self._palm_pointer is not None else 0
        self._hover_enabled = hover_lock
        self._hover_dwell_ns = settings.hover_dwell_ns
        self._hover_radius_px = settings.hover_radius_px
        self._hover_lock_ns = settings.hover_lock_ns
        if hover_lock and min(self._hover_dwell_ns, self._hover_lock_ns, self._hover_radius_px) <= 0:
            raise ValueError("hover durations and radius must be positive")
        self.preferred_hand = preferred_hand
        self.map_pointer = map_pointer
        self._map_follow_pointer = map_pointer_float if self._adaptive is not None else map_pointer
        self.clamp_pointer = clamp_pointer if clamp_pointer is not None else lambda point: point
        self._scroll_x_sign = -1 if mirror else 1
        self.layer = "normal"
        self.frame_id = None
        self.pointer = None
        self._captured_ns = None
        self._now_ns = 0
        self._armed_at_ns = None
        self.reset(0, reason="startup")

    def reset(self, now_ns: int, *, stopped: bool = False, reason: str = "pause") -> None:
        """Forget all gesture state after the output safety layer owns cleanup."""
        self._now_ns = max(self._now_ns, now_ns)
        self.state = "STOP" if stopped else "PAUSED"
        self.reason = reason
        self.held = None
        self._held_tip = None
        self._held_offset = (0, 0)
        self.close_started_ns = None
        if self.anchor is not None:
            self.anchor.reset()
        if self.button_snap is not None:
            self.button_snap.reset()
        self._snap_hold = None
        self._tracked = None
        self.selected = None
        self.selected_index = None
        self.selection_reason = None
        self.last_valid_ns = None
        self.fresh_for_heartbeat = False
        self.loss_deadline_ns = None
        self.loss_reason = None
        self._pending = None
        self._pending_since_ns = None
        self.dwell_progress = 0.0
        self._filtered_point = None
        self._filter_ns = None
        self.filter_input = None
        self._reset_pointer_tracking()
        self._reset_scroll()
        self._reset_hover()

    def arm(self, now_ns: int) -> None:
        if self.state == "STOP":
            return
        self.reset(now_ns, reason="armed_wait_neutral")
        self.layer = "normal"
        self._armed_at_ns = now_ns
        self.pointer = None
        self.state = "REARM"

    def _clear_pending(self) -> None:
        self._pending = None
        self._pending_since_ns = None
        self.dwell_progress = 0.0

    def _confirmed(self, candidate: str | int, captured_ns: int, duration_ns: int) -> bool:
        if self._pending != candidate:
            self._pending = candidate
            self._pending_since_ns = captured_ns
            self.dwell_progress = 0.0
            return False
        self.dwell_progress = min(1.0, (captured_ns - self._pending_since_ns) / duration_ns)
        return self.dwell_progress == 1.0

    def _reset_scroll(self, center: Point | None = None) -> None:
        self._scroll_center = center
        self._scroll_axis = None
        self._scroll_remainder = 0.0
        self._scroll_last_motion_ns = None

    @property
    def hover_remaining_ms(self) -> int:
        if self._hover_deadline_ns is None:
            return 0
        return (self._hover_deadline_ns - self._now_ns + 999_999) // 1_000_000

    def _reset_hover(self) -> None:
        self._hover_deadline_ns = None
        self._hover_origin = None
        self._hover_started_ns = None
        self._hover_spent_point = None

    def _observe_hover(self, point: Pixel, captured_ns: int) -> None:
        if self._hover_spent_point is not None:
            if dist(point, self._hover_spent_point) <= self._hover_radius_px:
                return
            self._hover_spent_point = None
        if self._hover_origin is None or dist(point, self._hover_origin) > self._hover_radius_px:
            self._hover_origin, self._hover_started_ns = point, captured_ns
        elif captured_ns - self._hover_started_ns >= self._hover_dwell_ns:
            self._hover_deadline_ns = self._now_ns + self._hover_lock_ns
            self._hover_spent_point = point
            self._hover_origin = None
            self._hover_started_ns = None
            self.reason = "hover_locked"

    def _action(self, kind: Kind, reason: str, *, button=None, delta=None) -> Action:
        return Action(kind, *self.pointer, button=button, delta=delta, reason=reason)

    def _move(self, point: Pixel, reason: str, *, force=False) -> tuple[Action, ...]:
        if point == self.pointer:
            return ()
        if not force and self._dead_zone_px and self.pointer is not None and dist(point, self.pointer) <= self._dead_zone_px:
            return ()
        self.pointer = point
        return (self._action(Kind.MOVE, reason),)

    @property
    def filtered_point(self) -> Point | None:
        return self._adaptive.point if self._adaptive is not None else self._filtered_point

    @property
    def filter_updated(self) -> bool:
        return self.filter_input is not None

    @property
    def filter_speed_px_s(self) -> float | None:
        if self._adaptive is not None and self._adaptive.point is not None:
            return self._adaptive.speed_px_s
        return None

    @property
    def filter_cutoff_hz(self) -> float | None:
        if self._adaptive is not None and self._adaptive.point is not None:
            return self._adaptive.cutoff_hz
        return None

    def _reset_pointer_tracking(self) -> None:
        if self._adaptive is not None:
            self._adaptive.reset()
        if self._palm_pointer is not None:
            self._palm_pointer.reset()

    def _hand_pointer(self, hand: HandFeatures, captured_ns: int) -> Point:
        if self._palm_pointer is not None:
            return self._palm_pointer.update(hand, captured_ns)
        return self._map_follow_pointer(hand.pointer)

    def _rounded_pointer(self, point: Point) -> Pixel:
        return self.clamp_pointer((round(point[0]), round(point[1])))

    def _seed_pointer(self, point: Point, captured_ns: int) -> None:
        self.filter_input = point
        if self._adaptive is not None:
            self._adaptive.reset(point, captured_ns)
            return
        self._filtered_point = point
        self._filter_ns = captured_ns

    def _reanchor_pointer(self, captured_ns: int) -> None:
        self._seed_pointer(self.pointer, captured_ns)
        if self._palm_pointer is not None:
            self._palm_pointer.reanchor(self.pointer, captured_ns)

    def _filtered(self, point: Point, captured_ns: int) -> Pixel:
        self.filter_input = point
        if self._adaptive is not None:
            return self._rounded_pointer(self._adaptive.update(point, captured_ns))
        if self._palm_pointer is not None:
            self._filtered_point = point
            return self._rounded_pointer(point)
        if not self._smoothing_ns:
            self._filtered_point = point
            return point
        if self._filter_ns is None:
            self._seed_pointer(point, captured_ns)
        elif captured_ns > self._filter_ns:
            weight = -expm1(-(captured_ns - self._filter_ns) / self._smoothing_ns)
            x, y = self._filtered_point
            self._filtered_point = (x + weight * (point[0] - x), y + weight * (point[1] - y))
            self._filter_ns = captured_ns
        return self._rounded_pointer(self._filtered_point)

    def _follow(self, point: Point, captured_ns: int, reason: str) -> tuple[Action, ...]:
        if self.button_snap is not None and reason == "aim_follow":
            return self._aim_follow(point, captured_ns, released=False, snap_mode=False)
        pixel = self._filtered(point, captured_ns)
        if self.anchor is not None and reason == "aim_follow":
            pixel = self.anchor.return_to_aim(pixel, captured_ns, self.pointer)
        return self._move(pixel, reason)

    def _snap_point(self, free, captured_ns, *, eligible, preparing=False):
        snap = self.button_snap
        snapped = snap.aim(free, self.map_pointer(self.selected.pointer), self.selected.palm,
                           self.pointer, captured_ns, eligible=eligible, preparing=preparing)
        if snap.reason in ("palm_exit", "target_unavailable", "mode_changed") and self.anchor is not None:
            self.anchor.clear_aim()
        return snapped

    def _aim_follow(self, point: Point, captured_ns: int, *, released: bool, snap_mode=True) -> tuple[Action, ...]:
        if self.button_snap is not None:
            free = self._filtered(point, captured_ns)
            anchor = self.anchor
            preparing = snap_mode and (not released or (anchor is not None and anchor.prepare_since is not None))
            shown = self._snap_point(free, captured_ns, preparing=preparing,
                                     eligible=snap_mode and not preparing
                                     and (anchor is None or anchor.offset_since is None))
            snap = self.button_snap
            if snap.reason == "target_unavailable" and preparing:
                self.state, self.reason = "REARM", "snap_target_lost_wait_neutral"
                self._clear_pending()
            if snap.phase == "free" and anchor is not None and snap.reason != "target_unavailable":
                shown = anchor.return_to_aim(shown, captured_ns, self.pointer)
            return self._move(shown, "button_snap" if snap.target else "aim_follow",
                              force=snap.phase != "free")
        if not self._hover_enabled:
            return self._follow(point, captured_ns, "aim_follow")
        if not released:
            self._hover_origin = None
            self._hover_started_ns = None
        if self._hover_deadline_ns is not None:
            if released:
                self.reason = "hover_locked"
            return ()
        point = self._filtered(point, captured_ns)
        if released:
            self._observe_hover(point, captured_ns)
        return self._move(point, "aim_follow")

    def _rebase_held_pointer(self, point: Point, captured_ns: int) -> None:
        x, y = self.pointer
        self._held_offset = (x - point[0], y - point[1])
        self._seed_pointer(self.pointer, captured_ns)

    def _lose(self, reason: str) -> None:
        self.selected = None
        self.selected_index = None
        if self.state != "LOST":
            self.state = "LOST"
            self.loss_reason = reason
            if self.held is not None:
                self.loss_deadline_ns = self.last_valid_ns + self.timing["loss_grace_ms"]
            self._reset_pointer_tracking()
            self._reset_scroll()
            self._reset_hover()
            if self.button_snap is not None:
                self.button_snap.reset()
            aim = self.anchor or self._snap_hold
            if aim is not None:
                aim.clear_aim()
                aim.cancel_drag_candidate()
        self._clear_pending()
        self.reason = reason

    def _release(self, reason: str, *, rearm: bool, hand: HandFeatures | None = None) -> tuple[Action, ...]:
        action = self._action(Kind.UP, reason, button=self.held)
        aim = self.anchor or self._snap_hold
        if aim is not None and self.held == Button.L:
            if rearm or (self.button_snap is not None and self.button_snap.target is not None):
                aim.reset()
            else:
                point = self._hand_pointer(hand, self._captured_ns)
                self._seed_pointer(point, self._captured_ns)
                if aim is self._snap_hold:
                    self.button_snap.return_from(point, self.pointer, self._captured_ns)
                else:
                    aim.release(self._captured_ns, self.pointer, point)
        elif not rearm:
            self._reanchor_pointer(self._captured_ns)
        self._snap_hold = None
        self.held = None
        self._held_tip = None
        self._held_offset = (0, 0)
        self.state = "REARM" if rearm else "AIM"
        self.reason = reason
        self.loss_deadline_ns = None
        self._clear_pending()
        return (action,)

    def tick(self, now_ns: int) -> tuple[Action, ...]:
        """Age the FSM without supplying gesture evidence or refreshing a hold."""
        self._now_ns = max(self._now_ns, now_ns)
        self.fresh_for_heartbeat = False
        if self.state in ("PAUSED", "STOP"):
            return ()
        if self._hover_deadline_ns is not None and self._now_ns >= self._hover_deadline_ns:
            self._hover_deadline_ns = None
            self._reanchor_pointer(self._captured_ns)
            if self.state == "CLOSING":
                self.state = "REARM"
                self.reason = "hover_expired_wait_neutral"
                self._clear_pending()
            else:
                self.reason = "hover_expired"
        if self.last_valid_ns is not None:
            age = self._now_ns - self.last_valid_ns
            gap = self.timing["max_frame_gap_ms"]
            # Free aiming can wait one capture interval plus one processing budget.
            # Pending actions and owned buttons keep the original wall-clock limit.
            free_aim = (self.held is None and self.state in ("AIM", "REARM")
                        and self._pending in (None, "neutral"))
            deadline = 2 * gap if free_aim else gap
            if self.selected is not None and age >= deadline:
                self.selection_reason = None
                self._lose("observation_gap")
            if self.held is None and self.selected is None and age >= self.timing["loss_grace_ms"]:
                self._tracked = None
        if self.loss_deadline_ns is not None and self._now_ns >= self.loss_deadline_ns:
            self._tracked = None
            return self._release("loss_timeout", rearm=True)
        return ()

    def _select(self, candidates: Sequence[HandFeatures | None]) -> tuple[int | None, str]:
        eligible = [
            (index, hand) for index, hand in enumerate(candidates)
            if hand is not None and hand.handedness == self.preferred_hand
        ]
        if not eligible:
            reason = "wrong_hand" if any(hand is not None for hand in candidates) else "no_valid_hand"
            return None, reason
        previous = self._tracked
        if previous is None:
            return (eligible[0][0], "preferred_hand") if len(eligible) == 1 else (None, "hand_identity_ambiguous")

        geometry = self.geometry
        distances = []
        for index, hand in eligible:
            scale_ratio = hand.scale / previous.scale
            distance = hypot(hand.palm[0] - previous.palm[0], hand.palm[1] - previous.palm[1]) / previous.scale
            if (geometry["hand_min_scale_ratio"] <= scale_ratio <= geometry["hand_max_scale_ratio"]
                    and distance <= geometry["hand_max_jump_scales"]):
                distances.append((distance, index))
        distances.sort()
        if not distances:
            return None, "hand_discontinuous"
        if len(distances) > 1 and distances[1][0] - distances[0][0] <= geometry["hand_identity_margin_scales"]:
            return None, "hand_identity_ambiguous"
        return distances[0][1], "continuous_hand"

    def _on_recovered_hold(self, hand: HandFeatures, captured_ns: int) -> tuple[Action, ...]:
        distance = hand.thumb_distances[self._held_tip]
        if distance <= self.geometry["pinch_close"]:
            self.state = "HELD"
            aim = self.anchor or self._snap_hold
            if aim is not None and self.held == Button.L:
                aim.resume(self.pointer, hand.palm, captured_ns)
                if aim.dragging:
                    self.state = "DRAG"
            else:
                self._rebase_held_pointer(self._hand_pointer(hand, captured_ns), captured_ns)
            self.loss_deadline_ns = None
            self._clear_pending()
            self.reason = "lost_closed_rebase"
        elif distance >= self.geometry["pinch_open"]:
            self.reason = "lost_open_pending"
            if self._confirmed("open", captured_ns, self.timing["open_ms"]):
                return self._release("lost_open_confirmed", rearm=True)
        else:
            self._clear_pending()
            self.reason = "lost_pinch_unclear"
        return ()

    def _on_held(self, hand: HandFeatures, captured_ns: int) -> tuple[Action, ...]:
        aim = self.anchor or self._snap_hold
        snap = self.button_snap
        if snap is not None and snap.target is not None:
            self._filtered(self._hand_pointer(hand, captured_ns), captured_ns)
            snap.held(hand.palm)
        if hand.thumb_distances[self._held_tip] >= self.geometry["pinch_open"]:
            self.reason = "release_pending"
            if aim is not None:
                aim.cancel_drag_candidate()
            if self._confirmed("open", captured_ns, self.timing["open_ms"]):
                return self._release("pinch_released", rearm=False, hand=hand)
            return ()
        self._clear_pending()
        self.reason = "holding"
        if self.held in (Button.X1, Button.X2):
            return ()
        if aim is not None and self.held == Button.L:
            was_dragging = aim.dragging
            point = aim.held_point(hand.palm, captured_ns)
            if aim.dragging:
                self.state = "DRAG"
                self.reason = "anchor_drag" if was_dragging else "anchor_drag_takeover"
                if snap is not None and not was_dragging:
                    snap.drag(self.pointer, point)
                return self._move(point, self.reason, force=True)
            self.reason = "anchor_hold"
            return ()
        x, y = self._hand_pointer(hand, captured_ns)
        offset_x, offset_y = self._held_offset
        point = self.clamp_pointer((x + offset_x, y + offset_y))
        return self._follow(point, captured_ns, "held_follow")

    def _on_scroll(self, hand: HandFeatures, v_shape: bool, captured_ns: int) -> tuple[Action, ...]:
        if not v_shape:
            self._reset_scroll()
            self.reason = "v_exit_pending"
            if self._confirmed("v_exit", captured_ns, self.timing["v_exit_ms"]):
                self.state = "REARM"
                self.reason = "v_exit_wait_neutral"
                self._clear_pending()
            return ()
        self.reason = "scroll_tracking"
        self._clear_pending()
        previous = self._scroll_center
        self._scroll_center = hand.scroll_center
        if previous is None:
            return ()

        g = self.geometry
        dx = self._scroll_x_sign * (hand.scroll_center[0] - previous[0]) / hand.scale
        dy = (previous[1] - hand.scroll_center[1]) / hand.scale
        if (self._scroll_last_motion_ns is not None
                and captured_ns - self._scroll_last_motion_ns >= self.timing["scroll_idle_ms"]):
            self._reset_scroll(hand.scroll_center)
        if self._scroll_axis is None:
            if abs(dx) > max(g["scroll_dead_zone_scales"], abs(dy) * g["scroll_axis_ratio"]):
                self._scroll_axis = Kind.HWHEEL
            elif abs(dy) > max(g["scroll_dead_zone_scales"], abs(dx) * g["scroll_axis_ratio"]):
                self._scroll_axis = Kind.WHEEL
            else:
                return ()

        change = dx if self._scroll_axis is Kind.HWHEEL else dy
        if abs(change) <= g["scroll_dead_zone_scales"]:
            return ()
        self._scroll_last_motion_ns = captured_ns
        self._scroll_remainder += change
        step_size = g["scroll_step_scales"]
        available = trunc(self._scroll_remainder / step_size)
        limit = g["scroll_max_steps"]
        steps = min(limit, max(-limit, available))
        # Whole steps beyond the per-frame cap are dropped. Fractional travel carries.
        self._scroll_remainder -= available * step_size
        if not steps:
            return ()
        return (self._action(self._scroll_axis, "scroll_step", delta=steps * 120),)

    def _on_aim(
        self, hand: HandFeatures, bound: Mapping[int, Button], v_shape: bool, palm_shape: bool,
        previous: HandFeatures | None, previous_ns: int | None, captured_ns: int,
    ) -> tuple[Action, ...]:
        point = self._hand_pointer(hand, captured_ns)
        if v_shape and self.layer == "normal":
            self._reset_hover()
            if self.anchor is not None:
                self.anchor.interrupt_prepare()
            self.state = "AIM"
            self.reason = "v_enter_pending"
            if self._confirmed("v", captured_ns, self.timing["v_enter_ms"]):
                self.state = "SCROLL"
                self.reason = "v_entered"
                if self.anchor is not None:
                    self.anchor.clear_aim()
                self._reset_pointer_tracking()
                self._clear_pending()
                self._reset_scroll(hand.scroll_center)
                return ()
            return self._follow(point, captured_ns, "aim_follow")

        if palm_shape:
            self._reset_hover()
            if self.anchor is not None:
                self.anchor.interrupt_prepare()
            speed = 0.0
            if previous is not None:
                distance = hypot(hand.palm[0] - previous.palm[0], hand.palm[1] - previous.palm[1])
                speed = distance * 1_000_000_000 / (hand.scale * (captured_ns - previous_ns))
            self.state = "AIM"
            self.reason = "palm_moving"
            if speed <= self.geometry["palm_max_speed_scales_s"]:
                self.reason = "palm_dwell_pending"
                if self._confirmed("palm", captured_ns, self.timing["palm_dwell_ms"]):
                    self.layer = "extended" if self.layer == "normal" else "normal"
                    self.state = "REARM"
                    self.reason = "layer_changed_wait_neutral"
                    if self.anchor is not None:
                        self.anchor.clear_aim()
                    self._reset_pointer_tracking()
                    self._clear_pending()
                    return ()
            else:
                self._clear_pending()
            return self._follow(point, captured_ns, "aim_follow")

        ranked = sorted((hand.thumb_distances[tip], tip) for tip in bound)
        distance, tip = ranked[0]
        if self.anchor is not None and self.layer == "normal":
            left_distance = hand.thumb_distances[8]
            if (self.anchor.prefreeze and bound[tip] != Button.L
                    and left_distance <= self.anchor.settings.prepare_threshold):
                self.anchor.interrupt_prepare()
            else:
                self.anchor.prepare(left_distance, captured_ns)
        if distance > self.geometry["pinch_close"]:
            self.state = "AIM"
            self.reason = "aim"
            self._clear_pending()
            actions = self._aim_follow(point, captured_ns, released=distance >= self.geometry["pinch_open"])
            if self.anchor is not None and self.layer == "normal" and distance >= self.geometry["pinch_open"]:
                self.anchor.observe(captured_ns, self.pointer)
            return actions
        runner_up = ranked[1][0]
        if (runner_up <= self.geometry["pinch_close"]
                or runner_up - distance < self.geometry["pinch_ambiguity"]):
            self._reset_hover()
            if self.button_snap is not None:
                self.button_snap.reset()
            if self.anchor is not None:
                self.anchor.clear_aim()
            self.state = "REARM"
            self.reason = "pinch_ambiguous_wait_neutral"
            self._reset_pointer_tracking()
            self._clear_pending()
            return ()

        self.state = "CLOSING"
        self.reason = "pinch_pending"
        confirmed = self._confirmed(tip, captured_ns, self.timing["close_ms"])
        if not confirmed:
            return self._aim_follow(point, captured_ns, released=False)
        snap = self.button_snap
        down_point = None
        if snap is not None and snap.target is not None:
            self._snap_point(self._filtered(point, captured_ns), captured_ns, eligible=False, preparing=True)
            if snap.target is None:
                self.state, self.reason = "REARM", "snap_target_lost_wait_neutral"
                self._clear_pending()
                return ()
            if bound[tip] == Button.L:
                down_point = snap.target.point
                self._snap_hold = self._snap_drag_aim
            else:
                snap.reset()
        self.close_started_ns = self._pending_since_ns
        self.held = bound[tip]
        self._held_tip = tip
        self.state = "HELD"
        self.reason = "pinch_confirmed"
        aim = self.anchor or self._snap_hold
        if aim is not None and self.held == Button.L:
            current = down_point or aim.return_to_aim(self._filtered(point, captured_ns), captured_ns, self.pointer)
            locked = aim.begin(captured_ns, current, hand.palm, snapped=down_point)
            actions = self._move(locked, "anchor_down_position", force=True)
            self.reason = ("pinch_confirmed_button_snap" if down_point else
                           "pinch_confirmed_prefreeze" if aim.prefreeze else "pinch_confirmed_anchor")
        else:
            if self.anchor is not None and not self.anchor.prefreeze:
                self.anchor.clear_aim()
            actions = self._aim_follow(point, captured_ns, released=False)
            if self.anchor is not None and self.anchor.prefreeze:
                if self.anchor.offset_since is not None:
                    self._rebase_held_pointer(point, captured_ns)
                self.anchor.clear_aim()
        if self._hover_deadline_ns is not None:
            self._hover_deadline_ns = None
            self._rebase_held_pointer(point, captured_ns)
            self.reason = "pinch_confirmed_hover"
        self._clear_pending()
        return actions + (self._action(Kind.DOWN, self.reason, button=self.held),)

    def step(
        self, frame_id: int, captured_ns: int, candidates: Sequence[HandFeatures | None],
        now_ns: int | None = None,
    ) -> tuple[Action, ...]:
        """Use a fresh frame once. A None candidate denotes invalid geometry."""
        self.filter_input = None
        self.close_started_ns = None
        if self.button_snap is not None:
            self.button_snap.jump_px = None
            if self.button_snap.reason == "drag_takeover":
                self.button_snap.reason = "free"
        actions = self.tick(captured_ns if now_ns is None else now_ns)
        if self.state in ("PAUSED", "STOP"):
            return actions
        if ((self.frame_id is not None and frame_id <= self.frame_id)
                or (self._captured_ns is not None and captured_ns <= self._captured_ns)):
            self.reason = "duplicate_or_out_of_order"
            return actions
        self.frame_id = frame_id
        self.selection_reason = None
        if captured_ns > self._now_ns:
            self._lose("future_capture")
            return actions
        self._captured_ns = captured_ns
        if captured_ns < self._armed_at_ns:
            self.reason = "pre_arm_capture"
            return actions
        gap = self.timing["max_frame_gap_ms"]
        if self._now_ns - captured_ns >= gap:
            self._lose("stale_capture")
            return actions
        if self.held is None and self.last_valid_ns is not None and captured_ns - self.last_valid_ns >= gap:
            self._lose("observation_gap")

        selected_index, self.selection_reason = self._select(candidates)
        if selected_index is None:
            self._lose(self.selection_reason)
            return actions

        hand = candidates[selected_index]
        previous, previous_ns = self._tracked, self.last_valid_ns
        self.selected = self._tracked = hand
        self.selected_index = selected_index
        self.last_valid_ns = captured_ns
        self.fresh_for_heartbeat = True
        if self.state == "LOST":
            if self.held is not None:
                return actions + self._on_recovered_hold(hand, captured_ns)
            self.state = "REARM"
        if self.state in ("HELD", "DRAG"):
            return actions + self._on_held(hand, captured_ns)

        bound = bindings(self.layer)
        v_shape, palm_shape = mode_candidates(hand, self.geometry)
        if self.state == "SCROLL":
            return actions + self._on_scroll(hand, v_shape, captured_ns)

        if self.state == "REARM":
            neutral = (not v_shape and not palm_shape
                       and all(hand.thumb_distances[tip] >= self.geometry["pinch_open"] for tip in bound))
            self.reason = "wait_neutral"
            if not neutral:
                self._clear_pending()
                return actions
            if not self._confirmed("neutral", captured_ns, self.timing["rearm_ms"]):
                return actions
            self.state = "AIM"
            self.reason = "neutral_confirmed"
            self._clear_pending()
            point = self._hand_pointer(hand, captured_ns)
            self._seed_pointer(point, captured_ns)
            pixel = point if self.pointer_filter == "ema" else self._rounded_pointer(point)
            moved = self._move(pixel, "aim_follow")
            if self.anchor is not None and self.layer == "normal":
                self.anchor.prepare(hand.thumb_distances[8], captured_ns)
                self.anchor.observe(captured_ns, self.pointer)
            return actions + moved

        return actions + self._on_aim(hand, bound, v_shape, palm_shape, previous, previous_ns, captured_ns)
