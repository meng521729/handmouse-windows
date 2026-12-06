"""Calibrated pointing and independently gated gestures for the realtime runtime."""

from dataclasses import dataclass
from math import dist, hypot, tau

from handmouse.events import Button, Kind
from handmouse.features import Calibration, Pixel, Point, default_geometry, display_point
from handmouse.gestures import bindings, mode_candidates
from handmouse.palm_gestures import PalmIntents, grip_pose


MS = 1_000_000


@dataclass(frozen=True, slots=True)
class RealtimeSettings:
    aim_age_ms: int = 200
    input_age_ms: int = 105
    evidence_gap_ms: int = 115
    motion_gap_ms: int = 190
    loss_ms: int = 180
    recovery_ms: int = 160
    dead_zone_px: float = 1.5
    palm_cutoff: float = 1.5
    palm_beta: float = .035
    tip_cutoff: float = 2.4
    tip_beta: float = .025
    drag_start_px: float = 9
    drag_confirm_ms: int = 50
    pinch_ms: int = 35
    pose_enter_ms: int = 175
    layer_ms: int = 650
    prefreeze_ms: int = 115
    coherent_speed: bool = True
    anticipatory_pinch: bool = True
    follow_bridge_ms: int = 18
    drag_bridge_ms: int = 18
    drag_rejoin_px: float = 55
    palm_confirm_ms: int = 30
    palm_rearm_ms: int = 45
    fist_confirm_ms: int = 55
    thumb_confirm_ms: int = 35
    grip_exit_ms: int = 55
    double_gap_ms: int = 36


@dataclass(frozen=True, slots=True)
class Action:
    kind: Kind
    reason: str
    point: Pixel | None = None
    button: Button | None = None
    delta: int | None = None


def _mix(old, new, weight):
    return tuple(a + weight * (b - a) for a, b in zip(old, new))


class OneEuro:
    def __init__(self, cutoff, beta, *, coherent_speed=False):
        self.cutoff, self.beta = cutoff, beta
        self.coherent_speed = coherent_speed
        self.reset()

    def reset(self):
        self.stamp = self.raw = self.value = None
        self.velocity = (0., 0.)
        self.previous_velocity = (0., 0.)

    @staticmethod
    def weight(cutoff, dt):
        amount = tau * cutoff * dt
        return amount / (1 + amount)

    def update(self, point: Point, stamp: int, *, held=False) -> Point:
        if self.stamp is None:
            self.raw = self.value = point
        elif stamp > self.stamp:
            dt = (stamp - self.stamp) / 1e9
            velocity = tuple((a - b) / dt for a, b in zip(point, self.raw))
            evidence = velocity
            if self.coherent_speed and not held:
                speed = hypot(*velocity)
                previous = hypot(*self.previous_velocity)
                aligned = sum(a * b for a, b in zip(velocity, self.previous_velocity))
                if aligned <= .55 * speed * previous:
                    evidence = (0., 0.)
            self.previous_velocity = velocity
            self.velocity = _mix(self.velocity, evidence, self.weight(1.5, dt))
            cutoff = min(24., self.cutoff + self.beta * hypot(*self.velocity))
            self.value = _mix(self.value, point, self.weight(cutoff, dt))
            self.raw = point
        else:
            return self.value
        self.stamp = stamp
        return self.value


class PersonalPointer:
    """Split camera-pixel palm translation and tip offset before three-point mapping."""

    def __init__(self, calibration, settings, *, palm_only=False):
        self.calibration = calibration
        self.palm_only = palm_only
        self.palm = OneEuro(settings.palm_cutoff, settings.palm_beta, coherent_speed=settings.coherent_speed)
        self.tip = OneEuro(settings.tip_cutoff, settings.tip_beta, coherent_speed=settings.coherent_speed)
        left, top, right, bottom = calibration.bounds
        w, h = calibration.capture_size
        screen = calibration.screen
        self.gain = ((screen.width - 1) / ((right - left) * w),
                     (screen.height - 1) / ((bottom - top) * h))
        self.palm_pixel = None

    def reset(self):
        self.palm.reset()
        self.tip.reset()

    def map_image(self, raw):
        c = self.calibration
        left, top, right, bottom = c.bounds
        x, y = display_point(raw, c.mirror)
        cx, cy = c.center

        def axis(value, low, center, high):
            return .5 + .5 * (value - center) / ((center - low) if value < center else (high - center))

        screen = c.screen
        return (screen.left + (screen.width - 1) * axis(x, left, cx, right),
                screen.top + (screen.height - 1) * axis(y, top, cy, bottom))

    def update(self, hand, stamp, *, held=False):
        width, height = self.calibration.capture_size
        translated = tuple(p * gain for p, gain in zip(hand.palm, self.gain))
        palm = self.palm.update(translated, stamp, held=held)
        self.palm_pixel = self.map_image(tuple(v / scale for v, scale in zip(
            palm, (self.gain[0] * width, self.gain[1] * height))))
        if self.palm_only:
            return self.calibration.clamp_pointer(self.palm_pixel)
        point_px = hand.pointer[0] * width, hand.pointer[1] * height
        offset = tuple((tip - base) * gain for tip, base, gain in zip(point_px, hand.palm, self.gain))
        local = self.tip.update(offset, stamp, held=held)
        return self.calibration.clamp_pointer(self.map_image(tuple(
            (p + d) / divisor for p, d, divisor in zip(
                palm, local, (self.gain[0] * width, self.gain[1] * height)))))


class RealtimeControl:
    def __init__(self, calibration: Calibration, *, pointer_only=False, settings=RealtimeSettings(),
                 geometry=None, snap=None, palm_only=False, double_click_limit_ms=500):
        self.cal = calibration
        self.settings = settings
        self.geometry = geometry if geometry is not None else default_geometry()
        self.pointer_only = pointer_only
        self.palm_only = palm_only
        self.double_click_limit_ns = double_click_limit_ms * MS
        self.palm_intents = PalmIntents() if palm_only and not pointer_only else None
        self.snap = snap
        self.mapping = PersonalPointer(calibration, settings, palm_only=palm_only)
        self.reset(None)

    def reset(self, armed_at):
        self.armed_at = armed_at
        self.layer = "normal"
        self.visible = False
        self.last_seen = self.last_input = self.last_capture = None
        self.hand = self.pointer = self.free = self.held = self.held_tip = None
        self.recovery = self.drag = self.drag_since = self.drag_origin = None
        self.bridge = None
        self.recover_hold = False
        self.held_last_evidence = None
        self.reset_intent()
        self.mapping.reset()
        if self.snap:
            self.snap.reset()
        self.reason = "waiting_hand" if armed_at is not None else "paused"

    def reset_intent(self):
        self.open_since = {}
        self.pinch_ready = set()
        self.pending = self.prepare_until = self.scroll = self.pose = None
        self.prepare_tip = None
        self.pose_ready = {"scroll": False, "layer": False}
        self.double_pending = self.thumb_scroll_y = self.thumb_exit_since = None
        if self.palm_intents:
            self.palm_intents.reset()

    def toggle_layer(self):
        if self.armed_at is None or self.pointer_only or self.held:
            return False
        self.layer = "extended" if self.layer == "normal" else "normal"
        self.bridge = None
        self.reset_intent()
        self.reason = "layer_changed"
        return True

    @property
    def status(self):
        if self.armed_at is None:
            return "paused"
        if not self.visible:
            return "lost"
        return "held" if self.held else "tracking"

    def mark_lost(self, reason):
        self.bridge = None
        if self.held:
            self.recover_hold = True
        if self.visible:
            self.visible = False
            self.reset_intent()
            if self.snap:
                self.snap.reset()
        self.reason = reason

    def tick(self, now, *, allow_double=True):
        if self.armed_at is None:
            return []
        if (self.visible and self.last_seen is not None
                and now - self.last_seen >= self.settings.aim_age_ms * MS):
            self.mark_lost("observation_timeout")
        if self.held and now - self.held_last_evidence >= self.settings.loss_ms * MS:
            self.mark_lost("held_timeout")
            return self.release("loss_timeout")
        if allow_double and self.double_pending is not None:
            return self.complete_double(now)
        if self.bridge is None:
            return []
        since, duration, origin, end, label = self.bridge
        if now <= since:
            return []
        progress = min(1., (now - since) / duration)
        if progress == 1.:
            self.bridge = None
        return self.move(_mix(origin, end, progress), label)

    def complete_double(self, now):
        due, expires, point = self.double_pending
        if now < due:
            return []
        self.double_pending = None
        self.reason = "aim"
        evidence_ns = (self.settings.input_age_ms + self.settings.double_gap_ms) * MS
        if not self.visible or now >= expires or now - self.last_seen >= evidence_ns:
            return []
        return [Action(Kind.DOWN, "palm_double_second", point, Button.L),
                Action(Kind.UP, "palm_double_second", point, Button.L)]

    def release(self, reason):
        button = self.held
        self.held = self.held_tip = self.drag = self.drag_since = self.drag_origin = None
        self.reset_intent()
        self.recovery = None
        self.recover_hold = False
        self.held_last_evidence = None
        return [Action(Kind.UP, reason, button=button)]

    def move(self, point, reason, *, force=False):
        pixel = tuple(round(x) for x in self.cal.clamp_pointer(point))
        if self.pointer is not None and not force and dist(pixel, self.pointer) <= self.settings.dead_zone_px:
            return []
        self.pointer = pixel
        return [Action(Kind.MOVE, reason, pixel)]

    def follow(self, point, now):
        # Split a large correction into an immediate update and a short causal
        # join to the observed target. Never extrapolate past a hand observation.
        if (self.recovery is None
                and not (self.snap and self.snap.target) and self.reason == "aim"
                and self.pointer is not None and dist(self.pointer, point) >= 14):
            return self.bridge_move(point, now, self.reason, .62, self.settings.follow_bridge_ms)
        return self.move(point, self.reason)

    def bridge_move(self, point, now, reason, immediate, duration_ms):
        if not duration_ms:
            return self.move(point, reason)
        destination = self.cal.clamp_pointer(point)
        first = _mix(self.pointer, destination, immediate)
        self.bridge = now, duration_ms * MS, first, destination, reason + "_bridge"
        return self.move(first, reason)

    def smooth_return(self, displayed, free, stamp):
        if displayed is not None:
            self.recovery = stamp, tuple(a - b for a, b in zip(displayed, free))

    def target(self, free, stamp):
        if self.recovery is None:
            return free
        start, offset = self.recovery
        progress = (stamp - start) / (self.settings.recovery_ms * MS)
        if progress >= 1:
            self.recovery = None
            return free
        remaining = 1 - progress * progress * (3 - 2 * progress)
        return tuple(x + remaining * dx for x, dx in zip(free, offset))

    def select(self, candidates, stamp, *, continuous):
        eligible = [hand for hand in candidates if hand and hand.handedness == self.cal.handedness]
        if not eligible:
            self.reason = "wrong_hand" if any(candidates) else "no_valid_hand"
            return None
        if self.hand and self.last_seen is not None and stamp - self.last_seen < self.settings.loss_ms * MS:
            previous = self.hand
            nearby = sorted((dist(previous.palm, hand.palm) / previous.scale, index)
                            for index, hand in enumerate(eligible)
                            if .5 <= hand.scale / previous.scale <= 2.)
            limit = 2.2 if continuous else 2.8
            if nearby and nearby[0][0] <= limit:
                if len(nearby) == 1 or nearby[1][0] - nearby[0][0] > .35:
                    return eligible[nearby[0][1]]
            if len(eligible) > 1 or self.held:
                self.reason = "hand_discontinuous_or_ambiguous"
                return None
            # A single matching detection after a jump reacquires smoothly and re-arms intent.
            self.mark_lost("hand_reacquired")
        if len(eligible) == 1:
            return eligible[0]
        self.reason = "hand_identity_ambiguous"
        return None

    def held_actions(self, hand, free, stamp, now, fresh, regained):
        closed = self.geometry["pinch_close"]
        opened = self.geometry["pinch_open"]
        distance = hand.thumb_distances[self.held_tip]
        if not fresh:
            return []
        if regained:
            self.pending = self.drag_since = None
            self.recover_hold = True
        if self.recover_hold and distance <= closed:
            if self.drag:
                origin, point, _, _ = self.drag
                expected = self.cal.clamp_pointer(tuple(
                    x + p - o for x, p, o in zip(point, self.mapping.palm_pixel, origin)))
                if dist(self.pointer, expected) <= self.settings.drag_rejoin_px:
                    correction = tuple(a - b for a, b in zip(expected, self.pointer))
                    self.drag = origin, point, stamp, correction
                else:
                    self.drag = self.mapping.palm_pixel, self.pointer, stamp, (0., 0.)
            else:
                self.drag_origin = self.mapping.palm_pixel
            self.recover_hold = False
        if not self.recover_hold:
            self.held_last_evidence = stamp
        if distance >= opened:
            if self.pending is None:
                self.pending = stamp
            if stamp - self.pending >= self.settings.pinch_ms * MS:
                actions = self.release("pinch_open")
                self.smooth_return(self.pointer, free, stamp)
                return actions
            return []
        self.pending = None
        palm = self.mapping.palm_pixel
        if self.recover_hold:
            return []
        if self.drag is not None:
            origin, point, start, offset = self.drag
            remaining = max(0., 1 - (stamp - start) / (85 * MS))
            target = self.cal.clamp_pointer(tuple(
                x + p - o - remaining * d for x, p, o, d in zip(point, palm, origin, offset)))
            if self.settings.drag_bridge_ms and dist(self.pointer, target) >= 14:
                return self.bridge_move(target, now, "drag", .30, self.settings.drag_bridge_ms)
            return self.move(target, "drag")
        if dist(palm, self.drag_origin) < self.settings.drag_start_px:
            self.drag_since = None
        elif self.drag_since is None:
            self.drag_since = stamp
        elif stamp - self.drag_since >= self.settings.drag_confirm_ms * MS:
            offset = tuple(p - o for p, o in zip(palm, self.drag_origin))
            self.drag = self.drag_origin, self.pointer, stamp, offset
            self.reason = "drag_takeover"
            if self.snap:
                self.snap.drag(self.pointer, self.pointer)
        return []

    def palm_grip_actions(self, hand, free, stamp, now):
        if self.thumb_scroll_y is not None:
            self.reason = "thumb_scroll"
            if grip_pose(hand, self.geometry, scrolling=True) != "thumb":
                if self.thumb_exit_since is None:
                    self.thumb_exit_since = stamp
                if stamp - self.thumb_exit_since >= self.settings.grip_exit_ms * MS:
                    self.reset_intent()
                    self.smooth_return(self.pointer, free, stamp)
                    self.reason = "recovered"
                return []
            self.thumb_exit_since = None
            step = hand.scale * self.geometry["scroll_step_scales"]
            wanted = int((self.thumb_scroll_y - hand.palm[1]) / step)
            count = max(-3, min(3, wanted))
            if count:
                self.thumb_scroll_y = hand.palm[1] if count != wanted else self.thumb_scroll_y - count * step
                return [Action(Kind.WHEEL, "thumb_scroll_step", delta=120 * count)]
            return []

        pose = grip_pose(hand, self.geometry)
        self.palm_intents.observe_grip(pose, stamp, self.settings.palm_rearm_ms * MS,
                                       can_rearm=hand.palm_label != "rejected")
        if pose is None:
            return None
        self.open_since.clear()
        self.pinch_ready.clear()
        self.pending = self.prepare_until = self.prepare_tip = None
        self.palm_intents.reset_opening()
        if pose == "thumb" or (pose == "fist" and self.palm_intents.fist_ready):
            self.reason = "thumb_candidate" if pose == "thumb" else "fist_candidate"
            duration = self.settings.fist_confirm_ms if pose == "fist" else self.settings.thumb_confirm_ms
            if self.palm_intents.confirm_grip(pose, stamp, duration * MS):
                self.reset_intent()
                if pose == "thumb":
                    self.thumb_scroll_y = hand.palm[1]
                    self.reason = "thumb_scroll"
                    return []
                actions = self.move(free, "fist_acquire") if self.pointer is None else []
                self.reason = "fist_click"
                return actions + [Action(Kind.DOWN, "fist_click", self.pointer, Button.R),
                                  Action(Kind.UP, "fist_click", self.pointer, Button.R)]
        return self.follow(self.target(free, stamp), now)

    def pose_actions(self, hand, free, stamp):
        v, palm = mode_candidates(hand, self.geometry)
        if self.palm_only and self.layer != "extended":
            return None
        if not v:
            self.pose_ready["scroll"] = True
            if self.scroll is not None:
                self.smooth_return(self.pointer, free, stamp)
            self.scroll = None
        if not palm:
            self.pose_ready["layer"] = True
        pose = "scroll" if v and self.pose_ready["scroll"] else (
            "layer" if palm and not self.palm_only and self.pose_ready["layer"] else None)
        if pose is None:
            self.pose = None
            return None
        if self.pose is None or self.pose[0] != pose:
            self.pose = pose, stamp
        since = self.pose[1]
        if pose == "layer" and stamp - since >= self.settings.layer_ms * MS:
            self.toggle_layer()
            return None
        if pose != "scroll" or stamp - since < self.settings.pose_enter_ms * MS:
            return None
        self.reason = "scroll"
        if self.scroll is None:
            self.scroll = hand.scroll_center
            return []
        dx, dy = tuple((a - b) / hand.scale for a, b in zip(hand.scroll_center, self.scroll))
        if self.cal.mirror:
            dx = -dx
        step = self.geometry["scroll_step_scales"]
        if not self.palm_only and abs(dy) >= max(step, abs(dx) * self.geometry["scroll_axis_ratio"]):
            kind, relative, axis = Kind.WHEEL, -dy, 1
        elif self.layer == "extended" and abs(dx) >= max(step, abs(dy) * self.geometry["scroll_axis_ratio"]):
            kind, relative, axis = Kind.HWHEEL, dx, 0
        else:
            return []
        count = max(-3, min(3, int(relative / step)))
        origin = list(self.scroll)
        sign = -1 if axis == 1 or self.cal.mirror else 1
        origin[axis] += sign * count * step * hand.scale
        self.scroll = tuple(origin)
        return [Action(kind, "scroll_step", delta=120 * count)]

    def pinch_actions(self, hand, free, stamp, previous=None):
        bound = bindings(self.layer)
        distances = hand.thumb_distances
        opened = self.geometry["pinch_open"]
        for tip in bound:
            if distances[tip] >= opened:
                since = self.open_since.setdefault(tip, stamp)
                if stamp - since >= self.settings.pinch_ms * MS:
                    self.pinch_ready.add(tip)
            else:
                self.open_since.pop(tip, None)
        ranked = sorted((distances[tip], tip) for tip in bound)
        distance, tip = ranked[0]
        ready = (tip in self.pinch_ready
                 and ranked[1][0] - distance >= self.geometry["pinch_ambiguity"]
                 and not (self.palm_only and bound[tip] == Button.R))
        close = self.geometry["pinch_close"]
        if not ready or distance > close:
            self.pending = None
        approaching = (self.settings.anticipatory_pinch and previous is not None and distance <= .58
                       and previous.thumb_distances[tip] - distance >= .085
                       and dist(previous.palm, hand.palm) <= .18 * hand.scale)
        preparing = (self.prepare_tip == tip and previous is not None
                     and distance <= previous.thumb_distances[tip] + .025)
        if not ready or (distance >= opened and not (approaching or preparing)):
            self.prepare_until = None
            self.prepare_tip = None
        elif self.prepare_until is None and (distance <= .36 or approaching) and self.pointer is not None:
            self.prepare_until = stamp + self.settings.prefreeze_ms * MS
            self.prepare_tip = tip
        if ready and distance <= close:
            if self.pending is None or self.pending[0] != tip:
                self.pending = tip, stamp
            if stamp - self.pending[1] >= self.settings.pinch_ms * MS:
                if self.snap and self.snap.target:
                    target = self.snap.target
                    if target not in self.snap.discovery.targets(
                        refresh=True, near=(self.pointer, self.snap.settings.enter_px), keep=target
                    ):
                        self.snap.reset()
                        self.reset_intent()
                        self.reason = "snap_target_expired"
                        return []
                actions = self.move(free, "pinch_acquire") if self.pointer is None else []
                self.held_tip, self.held = tip, bound[tip]
                self.held_last_evidence = stamp
                self.drag_origin = self.mapping.palm_pixel
                self.pending = self.prepare_until = self.recovery = None
                self.reason = "pinch_down"
                return actions + [Action(Kind.DOWN, "pinch_close", self.pointer, self.held)]
        if self.prepare_until and stamp <= self.prepare_until:
            self.reason = "pinch_prepare"
            return []
        return None

    def step(self, stamp, now, candidates):
        # An arriving observation supersedes any unfinished pointing correction.
        self.bridge = None
        actions = self.tick(now, allow_double=False)
        if self.armed_at is None or stamp < self.armed_at or (self.last_capture and stamp <= self.last_capture):
            return actions
        self.last_capture = stamp
        age = now - stamp
        if not 0 <= age < self.settings.aim_age_ms * MS:
            self.mark_lost("stale_capture")
            return actions
        gap = stamp - self.last_seen if self.last_seen is not None else None
        gap_limit = self.settings.evidence_gap_ms if self.held else self.settings.motion_gap_ms
        continuous = gap is not None and gap <= gap_limit * MS
        previous = self.hand if self.visible else None
        hand = self.select(candidates, stamp, continuous=continuous)
        if hand is None:
            self.mark_lost(self.reason)
            return actions
        fresh = age <= self.settings.input_age_ms * MS
        regained = not self.visible or not continuous
        was_thumb_scrolling = self.thumb_scroll_y is not None
        if regained:
            self.mapping.reset()
            self.reset_intent()
            if self.snap:
                self.snap.reset()
        self.hand, self.visible, self.last_seen = hand, True, stamp
        if fresh:
            if self.last_input is not None and stamp - self.last_input > self.settings.evidence_gap_ms * MS:
                self.reset_intent()
            self.last_input = stamp
        self.free = free = self.mapping.update(hand, stamp, held=self.held is not None)
        if not self.held and (regained or (was_thumb_scrolling and (not fresh or self.thumb_scroll_y is None))):
            self.smooth_return(self.pointer, free, stamp)
        self.reason = "recovered" if regained and self.pointer is not None else "aim"
        if self.held:
            return actions + self.held_actions(hand, free, stamp, now, fresh, regained)
        if self.pointer_only or not fresh:
            if not fresh:
                self.reset_intent()
            return actions + self.follow(self.target(free, stamp), now)
        if self.double_pending is not None:
            return actions + self.complete_double(now)
        if self.palm_intents:
            grip = self.palm_grip_actions(hand, free, stamp, now)
            if grip is not None:
                return actions + grip
        mode = self.pose_actions(hand, free, stamp)
        if mode is not None:
            if self.palm_intents:
                self.palm_intents.reset()
            self.open_since.clear()
            self.pinch_ready.clear()
            self.pending = self.prepare_until = None
            return actions + mode
        pinch = self.pinch_actions(hand, free, stamp, previous if not regained else None)
        if pinch is not None:
            if self.palm_intents:
                self.palm_intents.reset()
            return actions + pinch
        if self.palm_intents and self.palm_intents.opening(
            hand, stamp, self.settings.palm_rearm_ms * MS, self.settings.palm_confirm_ms * MS,
            relaxed=(hand.palm_label in (None, "other", "palm")
                     and min(hand.thumb_distances.values()) >= self.geometry["pinch_open"]),
        ) and self.pointer is not None:
            delay = min(self.settings.double_gap_ms * MS, self.double_click_limit_ns // 3)
            self.double_pending = now + delay, now + self.double_click_limit_ns, self.pointer
            self.reason = "palm_double_pending"
            return actions + [Action(Kind.DOWN, "palm_double_first", self.pointer, Button.L),
                              Action(Kind.UP, "palm_double_first", self.pointer, Button.L)]
        if self.palm_intents and self.palm_intents.open_since is not None:
            self.reason = "palm_candidate"
        aim = self.target(free, stamp)
        if self.snap and self.pointer is not None:
            aim = self.snap.aim(tuple(round(x) for x in aim),
                                self.mapping.map_image(hand.pointer), hand.palm, self.pointer, stamp,
                                eligible=self.recovery is None and self.pose is None)
        return actions + self.follow(aim, now)
