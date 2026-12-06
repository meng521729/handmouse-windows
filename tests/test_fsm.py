"""Replay generated landmarks through the direct FSM and Stage 2 log backend."""

import csv
from io import StringIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from handmouse.events import Button, Kind
from handmouse.features import Calibration, Screen, hand_features, load_config
from handmouse.fsm import DirectFSM, FSMSettings
from handmouse.run import DirectSession, DoubleClickMetrics, RunJournal
from handmouse.safety import SafetyController
from handmouse.win_input import DryRunBackend, MouseOutput


BASE_NS = 1_000_000_000
MS = 1_000_000
WIDTH, HEIGHT = 640, 480
WINDOW_BOUNDARY_X = 1280
SOURCE = "synthetic_landmark_replay"
CONFIG = load_config()
CALIBRATION = Calibration(
    (WIDTH, HEIGHT), Screen(0, 0, 2560, 1600, 144, 144), "Right", "Right",
    False, (0.0, 0.0, 1.0, 1.0), (0.5, 0.5),
)
FRAME_ROWS = []
EVENT_ROWS = []
SAFETY_ROWS = []
SESSION_ROWS = []


def timestamp(ms):
    return BASE_NS + ms * MS


def skeleton(pose="neutral", *, dx=0, dy=0, handedness="Right"):
    """A 50 camera-pixel palm. The fixture deliberately controls finger geometry."""
    points = [(250, 310), (232, 299), (212, 285), (191, 271), (170, 257)]
    bases = ((225, 260), (250, 260), (263, 260), (275, 260))
    tips = ((218, 208), (277 if pose == "v" else 244, 208), (268, 210), (293, 218))
    for index, (base, tip) in enumerate(zip(bases, tips)):
        x, y = base
        if index == 0 or pose == "palm" or (index == 1 and pose == "v"):
            tip_x, tip_y = tip
            points.extend((
                base,
                (x + (tip_x - x) * 0.48, y + (tip_y - y) * 0.48),
                (x + (tip_x - x) * 0.75, y + (tip_y - y) * 0.75),
                tip,
            ))
        else:
            points.extend((base, (x + 2, y - 13), (x + 8, y - 8), (x + 7, y + 8)))

    if pose in ("left", "middle", "ring", "band"):
        tip = {"left": 8, "middle": 12, "ring": 16, "band": 8}[pose]
        tip_x, tip_y = points[tip]
        # The bent middle and ring tips are 13 px apart. Approach the middle
        # tip from the other side so each fixture closes only its intended pair.
        offset = {"left": 3, "middle": -3, "ring": 3, "band": 16}[pose]
        points[4] = (tip_x + offset, tip_y)
    elif pose == "both":
        points[12], points[4] = (226, 208), (222, 208)
    elif pose == "near_tie":
        points[12], points[4] = (243, 208), (229, 208)
    elif pose == "bad_scale":
        points = [(250, 260)] * 21

    return {
        "handedness": handedness,
        "landmarks": [((x + dx) / WIDTH, (y + dy) / HEIGHT, 0.0) for x, y in points],
    }


class Replay:
    """Keep capture time and backend receipt time in separate clock columns."""

    def __init__(self, case, **fsm_options):
        self.scenario = case._testMethodName.removeprefix("test_")
        self.fsm = DirectFSM(
            FSMSettings.from_config(CONFIG), "Right", CALIBRATION.map_pointer,
            clamp_pointer=CALIBRATION.clamp_pointer, mirror=CALIBRATION.mirror, **fsm_options,
        )
        self.output = MouseOutput(DryRunBackend(), on_send=self._record_event)
        self.frame_id = 0
        self.captured_ns = None
        self.now_ns = timestamp(0)
        self.operation = "startup"
        self.records = []
        self.closed = False
        # No scheduler timing is assumed here. DirectFSM.tick() uses the fixture clock.
        self.safety = SafetyController(self.output, watchdog_seconds=30.0, on_state=self._record_safety)
        case.addCleanup(self.close)

    def _record_event(self, record):
        self.records.append((self.now_ns, record))
        event = record.event
        EVENT_ROWS.append({
            "scenario": self.scenario, "source": SOURCE, "operation": self.operation,
            "frame_id": self.frame_id if self.operation == "frame" else None,
            "captured_ns": self.captured_ns if self.operation == "frame" else None,
            "replay_ns": self.now_ns, "event_seq": event.seq, "kind": event.kind,
            "button": event.button, "delta": event.delta, "x": event.x, "y": event.y,
            "reason": record.reason, "backend_status": record.status,
            "backend_held": " ".join(record.held), "backend_monotonic_ns": event.monotonic_ns,
            "backend_completed_ns": record.completed_ns,
        })

    def _record_safety(self, record):
        SAFETY_ROWS.append({
            "scenario": self.scenario, "source": SOURCE, "operation": self.operation,
            "replay_ns": self.now_ns, "backend_monotonic_ns": record.monotonic_ns,
            "reason": record.reason, "state": record.state, "held": " ".join(record.held),
        })

    def _snapshot(self, previous, actions, candidates=(), *, interval_ms=None, prior_count=None):
        if prior_count is None:
            prior_count = len(self.records)
        new_records = self.records[prior_count:]
        pointer = self.fsm.pointer or (None, None)
        FRAME_ROWS.append({
            "scenario": self.scenario, "source": SOURCE, "operation": self.operation,
            "frame_id": self.frame_id if self.operation == "frame" else None,
            "captured_ns": self.captured_ns if self.operation == "frame" else None,
            "replay_ns": self.now_ns, "frame_interval_ms": interval_ms,
            "hands": len(candidates), "selected_index": self.fsm.selected_index,
            "selection_reason": self.fsm.selection_reason,
            "pose_inputs_json": json.dumps(candidates, separators=(",", ":")),
            "state_before": previous, "state_after": self.fsm.state, "layer": self.fsm.layer,
            "transition_reason": self.fsm.reason, "action_reasons": " ".join(action.reason for action in actions),
            "last_valid_ns": self.fsm.last_valid_ns,
            "loss_deadline_ns": self.fsm.loss_deadline_ns, "loss_reason": self.fsm.loss_reason,
            "fsm_held": self.fsm.held, "backend_held": " ".join(self.safety.held),
            "safety_state": self.safety.state, "x": pointer[0], "y": pointer[1],
            "hover_remaining_ms": self.fsm.hover_remaining_ms,
            "event_first_seq": new_records[0][1].event.seq if new_records else None,
            "event_last_seq": new_records[-1][1].event.seq if new_records else None,
        })

    def _submit(self, actions):
        for action in actions:
            self.safety.emit(
                action.kind, action.x, action.y, action.button, action.delta,
                case=self.scenario, reason=action.reason,
            )

    def arm(self, ms=0):
        self.operation = "arm"
        self.now_ns = timestamp(ms)
        previous = self.fsm.state
        armed = self.safety.arm(self.scenario)
        if armed:
            self.fsm.arm(self.now_ns)
        self._snapshot(previous, ())
        return armed

    def frame(self, ms, *candidates, frame_id=None, captured_ms=None):
        self.operation = "frame"
        self.now_ns = timestamp(ms)
        captured_ns = timestamp(ms if captured_ms is None else captured_ms)
        interval_ms = None if self.captured_ns is None else (captured_ns - self.captured_ns) / MS
        self.captured_ns = captured_ns
        self.frame_id = self.frame_id + 1 if frame_id is None else frame_id
        previous = self.fsm.state
        prior_count = len(self.records)
        features = tuple(
            hand_features(hand["landmarks"], hand["handedness"], WIDTH, HEIGHT, CONFIG["geometry"])
            for hand in candidates
        )
        actions = self.fsm.step(self.frame_id, captured_ns, features, self.now_ns)
        self._submit(actions)
        self._snapshot(previous, actions, candidates, interval_ms=interval_ms, prior_count=prior_count)
        return actions

    def tick(self, ms):
        self.operation = "clock_tick"
        self.now_ns = timestamp(ms)
        previous = self.fsm.state
        prior_count = len(self.records)
        actions = self.fsm.tick(self.now_ns)
        self._submit(actions)
        self._snapshot(previous, actions, prior_count=prior_count)
        return actions

    def pause(self, ms, *, emergency=False):
        self.operation = "emergency_callback" if emergency else "pause_callback"
        self.now_ns = timestamp(ms)
        previous = self.fsm.state
        prior_count = len(self.records)
        if emergency:
            self.safety.emergency_stop()
        else:
            self.safety.pause()
        self.fsm.reset(self.now_ns, stopped=emergency, reason=self.operation)
        self._snapshot(previous, (), prior_count=prior_count)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.operation = "exit"
        previous = self.fsm.state
        prior_count = len(self.records)
        self.safety.close()
        self.fsm.reset(self.now_ns, stopped=True, reason="exit")
        self._snapshot(previous, (), prior_count=prior_count)

    def prepare(self):
        self.arm()
        for ms in (0, 63, 121, 181):
            self.frame(ms, skeleton())

    def edges(self):
        return [(int((ns - BASE_NS) / MS), row.event.kind, row.event.button)
                for ns, row in self.records if row.event.kind in (Kind.DOWN, Kind.UP)]


class DirectReplayTest(unittest.TestCase):
    def prepare(self, **fsm_options):
        replay = Replay(self, **fsm_options)
        self.assertEqual(replay.fsm.state, "PAUSED")
        self.assertEqual(replay.safety.state, "paused")
        replay.prepare()
        self.assertEqual(replay.fsm.state, "AIM")
        return replay

    def assert_ledger(self, replay, button=None):
        self.assertEqual(replay.fsm.held, button)
        self.assertEqual(replay.safety.held, () if button is None else (button,))
        self.assertTrue(all(row.status == "dry_run" for _, row in replay.records))

    def freeze_hover(self, replay):
        for ms in range(241, 841, 60):
            replay.frame(ms, skeleton())
            self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        replay.frame(841, skeleton())
        self.assertEqual(replay.fsm.hover_remaining_ms, 1000)
        self.assertEqual(replay.edges(), [])
        return 841

    def test_hover_freeze_expires_without_click_or_repeat(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        anchor = replay.fsm.pointer
        for dt in range(60, 961, 60):
            self.assertEqual(replay.frame(start + dt, skeleton(dx=1)), ())
            self.assertEqual(replay.fsm.pointer, anchor)
        replay.tick(start + 999)
        self.assertEqual(replay.fsm.hover_remaining_ms, 1)
        replay.tick(start + 1000)
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        for dt in range(1020, 2221, 60):
            replay.frame(start + dt, skeleton())
            self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        for dt in range(2280, 3601, 60):
            replay.frame(start + dt, skeleton(dx=45))
            if replay.fsm.hover_remaining_ms:
                break
        self.assertGreater(replay.fsm.hover_remaining_ms, 0)
        self.assertGreater(replay.fsm.pointer[0], anchor[0] + 18)
        self.assertEqual(replay.edges(), [])
        self.assert_ledger(replay)

    def test_hover_pinch_uses_anchor_and_rebases_follow(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        anchor = replay.fsm.pointer
        self.assertEqual(replay.frame(start + 60, skeleton(dx=18)), ())
        self.assertEqual(replay.fsm.pointer, anchor)
        self.assertEqual(replay.frame(start + 120, skeleton("left", dx=25)), ())
        self.assertEqual(replay.fsm.state, "CLOSING")
        self.assertEqual(replay.fsm.pointer, anchor)
        actions = replay.frame(start + 182, skeleton("left", dx=45))
        self.assertEqual([action.kind for action in actions], [Kind.DOWN])
        down = actions[0]
        self.assertEqual((down.x, down.y), anchor)
        self.assertEqual(down.reason, "pinch_confirmed_hover")
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        self.assert_ledger(replay, Button.L)
        self.assertEqual(replay.frame(start + 244, skeleton("left", dx=45)), ())
        self.assertEqual(replay.fsm.pointer, anchor)
        drag_actions = replay.frame(start + 305, skeleton("left", dx=65))
        self.assertEqual([action.kind for action in drag_actions], [Kind.MOVE])
        self.assertGreater(replay.fsm.pointer[0], anchor[0])
        self.assertEqual(replay.safety.held, (Button.L,))
        replay.frame(start + 365, skeleton(dx=65))
        replay.frame(start + 427, skeleton(dx=65))
        self.assertEqual(replay.edges(), [
            (start + 182, Kind.DOWN, Button.L), (start + 427, Kind.UP, Button.L),
        ])
        self.assert_ledger(replay)

    def test_hover_pinch_confirmation_at_expiry_requires_neutral(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        for dt in range(60, 841, 60):
            replay.frame(start + dt, skeleton())
        replay.frame(start + 940, skeleton("left", dx=25))
        self.assertEqual(replay.fsm.state, "CLOSING")
        self.assertEqual(replay.fsm.hover_remaining_ms, 60)
        self.assertEqual(replay.frame(start + 1000, skeleton("left", dx=45)), ())
        self.assertEqual(replay.fsm.state, "REARM")
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        self.assertEqual(replay.frame(start + 1062, skeleton("left", dx=45)), ())
        self.assertEqual(replay.edges(), [])
        for dt in (1122, 1182, 1242, 1302):
            replay.frame(start + dt, skeleton(dx=45))
        replay.frame(start + 1362, skeleton("left", dx=45))
        replay.frame(start + 1422, skeleton("left", dx=45))
        replay.frame(start + 1482, skeleton(dx=45))
        replay.frame(start + 1542, skeleton(dx=45))
        self.assertEqual(replay.edges(), [
            (start + 1422, Kind.DOWN, Button.L), (start + 1542, Kind.UP, Button.L),
        ])
        self.assert_ledger(replay)

    def test_hover_default_uses_live_direct_aim_after_stationary_dwell(self):
        replay = self.prepare()
        anchor = replay.fsm.pointer
        for ms in range(241, 1022, 60):
            replay.frame(ms, skeleton())
            self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        replay.frame(1081, skeleton("left", dx=25))
        actions = replay.frame(1141, skeleton("left", dx=45))
        down = actions[-1]
        self.assertEqual(down.kind, Kind.DOWN)
        self.assertEqual(down.reason, "pinch_confirmed")
        self.assertEqual((down.x, down.y), replay.fsm.pointer)
        self.assertGreater(down.x, anchor[0])
        replay.frame(1201, skeleton(dx=45))
        replay.frame(1261, skeleton(dx=45))
        self.assert_ledger(replay)

    def test_hover_cancels_on_loss_without_click(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        self.assertEqual(replay.frame(start + 60), ())
        self.assertEqual(replay.fsm.state, "LOST")
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        for dt in (120, 180):
            replay.frame(start + dt, skeleton("left"))
        self.assertEqual(replay.fsm.state, "REARM")
        self.assertEqual(replay.edges(), [])
        self.assert_ledger(replay)

    def test_hover_cancels_on_pause_before_rearm(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        replay.pause(start + 61)
        self.assertEqual(replay.fsm.state, "PAUSED")
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        self.assertTrue(replay.arm(start + 120))
        for dt in (180, 242):
            replay.frame(start + dt, skeleton("left"))
        self.assertEqual(replay.fsm.state, "REARM")
        self.assertEqual(replay.edges(), [])
        self.assert_ledger(replay)

    def test_hover_cancels_for_scroll_mode(self):
        replay = self.prepare(hover_lock=True)
        start = self.freeze_hover(replay)
        for dt in (60, 120, 180, 241):
            replay.frame(start + dt, skeleton("v"))
        self.assertEqual(replay.fsm.state, "SCROLL")
        self.assertEqual(replay.fsm.hover_remaining_ms, 0)
        self.assertEqual(replay.edges(), [])
        self.assert_ledger(replay)

    def test_default_filter_attenuates_alternating_jitter(self):
        replay = self.prepare()
        center_x = replay.fsm.pointer[0]
        filtered_x = []
        raw_x = []
        for index, ms in enumerate(range(241, 1082, 60)):
            candidate = skeleton(dx=6 if index % 2 == 0 else -6)
            raw_x.append(CALIBRATION.map_pointer(candidate["landmarks"][8][:2])[0])
            replay.frame(ms, candidate)
            filtered_x.append(replay.fsm.pointer[0])
        settled = filtered_x[-8:]
        self.assertEqual(max(raw_x) - min(raw_x), 48)
        self.assertLessEqual(max(settled) - min(settled), 17)
        self.assertAlmostEqual((min(settled) + max(settled)) / 2, center_x, delta=2)
        self.assertEqual(replay.edges(), [])

    def test_default_filter_follows_a_sustained_step(self):
        replay = self.prepare()
        start_x = replay.fsm.pointer[0]
        candidate = skeleton(dx=50)
        target_x = CALIBRATION.map_pointer(candidate["landmarks"][8][:2])[0]
        fractions = []
        for ms in (241, 301, 361, 421):
            replay.frame(ms, candidate)
            fractions.append((replay.fsm.pointer[0] - start_x) / (target_x - start_x))
        self.assertGreaterEqual(fractions[0], 0.35)
        self.assertLessEqual(fractions[0], 0.55)
        self.assertTrue(all(first < second for first, second in zip(fractions, fractions[1:])))
        self.assertGreaterEqual(fractions[-1], 0.85)
        self.assertLessEqual(fractions[-1], 1)

    def test_down_uses_displayed_position_at_closure_confirmation(self):
        replay = self.prepare()
        replay.frame(241, skeleton("left", dx=22))
        self.assertEqual(replay.fsm.state, "CLOSING")
        closing_point = replay.fsm.pointer
        confirmed = skeleton("left", dx=43)
        raw_point = CALIBRATION.map_pointer(confirmed["landmarks"][8][:2])
        actions = replay.frame(301, confirmed)
        self.assertEqual([action.kind for action in actions], [Kind.MOVE, Kind.DOWN])
        move, down = actions
        self.assertEqual((down.x, down.y), (move.x, move.y))
        self.assertEqual((down.x, down.y), replay.fsm.pointer)
        self.assertLess(closing_point[0], down.x)
        self.assertLess(down.x, raw_point[0])
        self.assertEqual(replay.frame(361, skeleton(dx=65)), ())
        replay.frame(421, skeleton(dx=65))
        self.assertEqual(replay.edges(), [(301, Kind.DOWN, Button.L), (421, Kind.UP, Button.L)])
        self.assertEqual(replay.fsm.pointer, (down.x, down.y))
        self.assert_ledger(replay)

    def test_hysteresis_and_close_ties(self):
        replay = self.prepare()
        for ms, pose in ((239, "left"), (301, "neutral"), (361, "near_tie"), (422, "near_tie")):
            replay.frame(ms, skeleton(pose))
        self.assertEqual(replay.edges(), [])
        for ms in (484, 543):  # Even an unambiguous pinch requires prior neutral.
            replay.frame(ms, skeleton("left"))
        self.assertEqual(replay.edges(), [])
        for ms in (605, 666, 726, 785):
            replay.frame(ms, skeleton())
        for ms in (846, 908):
            replay.frame(ms, skeleton("both"))
        self.assertEqual(replay.edges(), [])
        for ms in (969, 1029, 1088, 1150):
            replay.frame(ms, skeleton())
        replay.frame(1208, skeleton("left"))
        self.assertEqual(replay.edges(), [])
        replay.frame(1270, skeleton("left"))
        self.assert_ledger(replay, Button.L)
        replay.frame(1331, skeleton("band"))
        self.assert_ledger(replay, Button.L)
        pointer = replay.fsm.pointer
        self.assertEqual(replay.frame(1390, skeleton(dx=23)), ())
        self.assertEqual(replay.fsm.pointer, pointer)
        replay.frame(1451, skeleton(dx=25))
        self.assertEqual(replay.edges(), [(1270, Kind.DOWN, Button.L), (1451, Kind.UP, Button.L)])
        self.assertEqual(replay.records[-1][1].event.x, pointer[0])
        self.assert_ledger(replay)

    def test_confirmations_require_time_and_multiple_fresh_samples(self):
        replay = self.prepare()
        replay.frame(240, skeleton("left"))
        replay.frame(261, skeleton("left"))
        replay.frame(267, skeleton("left"), frame_id=replay.frame_id, captured_ms=261)
        replay.tick(277)
        self.assertEqual(replay.edges(), [])
        replay.frame(290, skeleton("left"))
        replay.frame(350, skeleton())
        replay.frame(377, skeleton())
        self.assert_ledger(replay, Button.L)
        replay.frame(405, skeleton())
        self.assertEqual(replay.edges(), [(290, Kind.DOWN, Button.L), (405, Kind.UP, Button.L)])
        self.assert_ledger(replay)

    def test_two_consecutive_double_clicks(self):
        replay = self.prepare()
        for start in (242, 482, 1022, 1262):
            if start == 1022:
                for ms in (721, 781, 842, 902, 961):
                    replay.frame(ms, skeleton())
            for delta, pose in ((0, "left"), (59, "left"), (121, "neutral"), (181, "neutral")):
                replay.frame(start + delta, skeleton(pose))
        self.assertEqual(replay.edges(), [
            (301, Kind.DOWN, Button.L), (423, Kind.UP, Button.L),
            (541, Kind.DOWN, Button.L), (663, Kind.UP, Button.L),
            (1081, Kind.DOWN, Button.L), (1203, Kind.UP, Button.L),
            (1321, Kind.DOWN, Button.L), (1443, Kind.UP, Button.L),
        ])
        downs = [(ns, row.event) for ns, row in replay.records if row.event.kind == Kind.DOWN]
        for first, second in ((downs[0], downs[1]), (downs[2], downs[3])):
            self.assertEqual((second[0] - first[0]) / MS, 240)
            self.assertEqual((first[1].x, first[1].y), (second[1].x, second[1].y))
        self.assert_ledger(replay)

    def test_direct_cross_boundary(self):
        replay = self.prepare()
        for ms, distance in ((241, 0), (303, 0), (370, 25), (421, 52), (484, 80),
                             (546, 108), (606, 136), (668, 162)):
            replay.frame(ms, skeleton("left", dx=distance))
        replay.frame(729, skeleton(dx=162))
        replay.frame(791, skeleton(dx=162))
        self.assertEqual(replay.edges(), [(303, Kind.DOWN, Button.L), (791, Kind.UP, Button.L)])
        records = [row for ns, row in replay.records if timestamp(303) <= ns <= timestamp(791)]
        down = next(row for row in records if row.event.kind == Kind.DOWN)
        up = next(row for row in records if row.event.kind == Kind.UP)
        moves = [row for row in records if row.event.kind == Kind.MOVE and row.event.seq > down.event.seq]
        self.assertLess(down.event.x, WINDOW_BOUNDARY_X)
        self.assertTrue(any(row.event.x < WINDOW_BOUNDARY_X for row in moves))
        self.assertTrue(any(row.event.x > WINDOW_BOUNDARY_X for row in moves))
        self.assertGreater(up.event.x, WINDOW_BOUNDARY_X)
        self.assertTrue(all(row.held == (Button.L,) for row in moves))
        self.assert_ledger(replay)

    def test_long_hold_ignores_other_buttons(self):
        replay = self.prepare()
        replay.frame(240, skeleton("left"))
        replay.frame(301, skeleton("left"))
        for ms in range(361, 2402, 60):
            replay.frame(ms, skeleton("both"))
        self.assert_ledger(replay, Button.L)
        replay.frame(2461, skeleton())
        replay.frame(2522, skeleton())
        replay.frame(2582, skeleton("middle"))
        replay.frame(2642, skeleton("middle"))
        self.assert_ledger(replay, Button.R)
        replay.frame(2703, skeleton())
        replay.frame(2763, skeleton())
        self.assertEqual(replay.edges(), [
            (301, Kind.DOWN, Button.L), (2522, Kind.UP, Button.L),
            (2642, Kind.DOWN, Button.R), (2763, Kind.UP, Button.R),
        ])
        self.assert_ledger(replay)

    def test_switch_layer_requires_neutral_and_extended_buttons(self):
        replay = self.prepare()
        for ms in range(240, 1021, 60):
            replay.frame(ms, skeleton("palm"))
        self.assertEqual(replay.fsm.layer, "extended")
        self.assertEqual(replay.fsm.state, "REARM")
        for ms in (1081, 1142):
            replay.frame(ms, skeleton("left"))
        self.assertEqual(replay.edges(), [])
        for ms in (1201, 1262, 1320, 1381):
            replay.frame(ms, skeleton())
        for start, pose in ((1441, "left"), (1681, "middle"), (1921, "ring")):
            for delta, gesture in ((0, pose), (60, pose), (120, "neutral"), (180, "neutral")):
                replay.frame(start + delta, skeleton(gesture))
        self.assertEqual(replay.edges(), [
            (1501, Kind.DOWN, Button.M), (1621, Kind.UP, Button.M),
            (1741, Kind.DOWN, Button.X1), (1861, Kind.UP, Button.X1),
            (1981, Kind.DOWN, Button.X2), (2101, Kind.UP, Button.X2),
        ])
        for ms in (2161, 2220, 2282, 2343, 2403):
            replay.frame(ms, skeleton("v"))
        self.assertEqual(replay.fsm.state, "AIM")
        self.assert_ledger(replay)

    def test_both_scroll_axes_and_exit_freeze(self):
        replay = self.prepare()
        for ms in (241, 303, 361, 424):
            replay.frame(ms, skeleton("v"))
        self.assertEqual(replay.fsm.state, "SCROLL")
        replay.frame(482, skeleton("v", dy=-30))
        replay.frame(545, skeleton("v"))
        for ms in (605, 664, 728):
            replay.frame(ms, skeleton("v"))
        replay.frame(789, skeleton("v", dx=30))
        replay.frame(850, skeleton("v"))
        for ms in (911, 968, 1032, 1093):
            self.assertEqual(replay.frame(ms, skeleton("left")), ())
        self.assertEqual(replay.fsm.state, "REARM")
        for ms in (1152, 1213, 1273, 1334):
            replay.frame(ms, skeleton())
        self.assertEqual(replay.fsm.state, "AIM")
        wheels = [(row.event.kind, row.event.delta) for _, row in replay.records
                  if row.event.kind in (Kind.WHEEL, Kind.HWHEEL)]
        for kind in (Kind.WHEEL, Kind.HWHEEL):
            self.assertTrue(any(mode == kind and delta > 0 for mode, delta in wheels))
            self.assertTrue(any(mode == kind and delta < 0 for mode, delta in wheels))
        self.assertFalse(replay.edges())
        self.assert_ledger(replay)

    def test_short_loss_closed_resumes_without_jump(self):
        replay = self.prepare()
        replay.frame(240, skeleton("left"))
        replay.frame(300, skeleton("left"))
        replay.frame(358, skeleton("left", dx=22))
        pointer = replay.fsm.pointer
        self.assertEqual(replay.frame(421), ())
        self.assertEqual(replay.fsm.state, "LOST")
        self.assert_ledger(replay, Button.L)
        self.assertEqual(replay.frame(478, skeleton("left", dx=42)), ())
        self.assertEqual(replay.fsm.pointer, pointer)
        self.assertEqual(replay.fsm.state, "HELD")
        replay.frame(539, skeleton("left", dx=69))
        self.assertGreater(replay.fsm.pointer[0], pointer[0])
        replay.frame(598, skeleton(dx=69))
        replay.frame(660, skeleton(dx=69))
        self.assertEqual(replay.edges(), [(300, Kind.DOWN, Button.L), (660, Kind.UP, Button.L)])
        self.assert_ledger(replay)

    def test_short_loss_open_releases_once_after_confirmation(self):
        replay = self.prepare()
        replay.frame(240, skeleton("left"))
        replay.frame(300, skeleton("left"))
        replay.frame(358)
        self.assertEqual(replay.frame(418, skeleton()), ())
        self.assert_ledger(replay, Button.L)
        replay.frame(475, skeleton())
        replay.frame(536, skeleton())
        self.assertEqual(replay.edges(), [(300, Kind.DOWN, Button.L), (475, Kind.UP, Button.L)])
        self.assert_ledger(replay)

    def test_loss_times_out_despite_empty_frames_and_stale_replays(self):
        replay = self.prepare()
        replay.frame(240, skeleton("left"))
        replay.frame(300, skeleton("left"))
        held_frame = replay.frame_id
        replay.frame(361)
        replay.frame(420)
        replay.frame(451, skeleton("left"), frame_id=held_frame, captured_ms=300)
        replay.tick(479)
        self.assert_ledger(replay, Button.L)
        replay.tick(480)
        replay.tick(540)
        replay.frame(550, skeleton("left"), frame_id=held_frame + 3)
        replay.frame(610, skeleton("left"))
        self.assert_ledger(replay)
        self.assertEqual(replay.edges(), [(300, Kind.DOWN, Button.L), (480, Kind.UP, Button.L)])

    def test_second_hand_ambiguity_and_bad_points(self):
        replay = self.prepare()
        replay.frame(241, skeleton("left"), skeleton("left", dx=145, handedness="Left"))
        replay.frame(302, skeleton("left"), skeleton("left", dx=145, handedness="Left"))
        self.assert_ledger(replay, Button.L)
        replay.frame(361, skeleton("left", dx=9), skeleton("left", dx=-9))
        self.assertEqual(replay.fsm.state, "LOST")
        replay.frame(420, skeleton("bad_scale"), skeleton("left", handedness="Left"))
        self.assertEqual(replay.fsm.state, "LOST")
        replay.frame(478, skeleton("left", dx=10))
        self.assertEqual(replay.fsm.state, "HELD")
        replay.frame(539, skeleton(dx=15))
        replay.frame(598, skeleton(dx=15))
        self.assertEqual(replay.edges(), [(302, Kind.DOWN, Button.L), (598, Kind.UP, Button.L)])
        self.assert_ledger(replay)

    def test_capture_stall_uses_independent_tick(self):
        replay = self.prepare()
        replay.frame(239, skeleton("left"))
        replay.frame(300, skeleton("left"))
        replay.tick(412)
        self.assertEqual(replay.fsm.state, "LOST")
        replay.frame(475, skeleton("left"), captured_ms=325)
        replay.tick(479)
        self.assert_ledger(replay, Button.L)
        replay.tick(480)
        self.assertEqual(replay.edges(), [(300, Kind.DOWN, Button.L), (480, Kind.UP, Button.L)])
        self.assert_ledger(replay)

    def test_idle_tracking_uses_capture_gaps_with_independent_processing_age(self):
        replay = Replay(self)
        replay.arm()
        for captured in (0, 50, 100, 150, 200):
            replay.tick(captured + 79)
            replay.frame(captured + 80, skeleton(dx=captured / 10), captured_ms=captured)
        self.assertEqual(replay.fsm.state, "AIM")
        self.assertEqual([record.event.kind for _, record in replay.records], [Kind.MOVE, Kind.MOVE])

        # Exactly 110 ms between captures still breaks continuity.
        replay.tick(388)
        self.assertEqual(replay.frame(389, skeleton(), captured_ms=310), ())
        self.assertEqual(replay.fsm.state, "REARM")

        # Advancing the capture stream cannot admit a result aged 110 ms.
        self.assertEqual(replay.frame(480, skeleton(), captured_ms=370), ())
        self.assertEqual(replay.fsm.reason, "stale_capture")
        self.assertFalse(replay.edges())

    def test_idle_timing_does_not_extend_pinch_confirmation(self):
        replay = self.prepare()
        replay.frame(315, skeleton("left"), captured_ms=235)
        self.assertEqual(replay.fsm.state, "CLOSING")
        replay.tick(345)
        self.assertEqual(replay.fsm.state, "LOST")
        self.assertEqual(replay.frame(375, skeleton("left"), captured_ms=295), ())
        self.assertEqual(replay.fsm.state, "REARM")
        self.assertFalse(replay.edges())

    def test_pause_rearm_and_emergency_cleanup(self):
        replay = Replay(self)
        for ms in (0, 60):
            replay.frame(ms, skeleton("left"))
        self.assertFalse(replay.records)
        self.assertTrue(replay.arm(121))
        for ms in (180, 242, 301, 360):
            replay.frame(ms, skeleton())
        replay.frame(421, skeleton("left"))
        replay.frame(480, skeleton("left"))
        replay.pause(513)
        self.assert_ledger(replay)
        self.assertTrue(replay.arm(543))
        replay.frame(601, skeleton("left"))
        replay.frame(663, skeleton("left"))
        self.assertEqual(replay.fsm.state, "REARM")
        for ms in (721, 782, 844, 904):
            replay.frame(ms, skeleton())
        replay.frame(961, skeleton("left"))
        replay.frame(1023, skeleton("left"))
        # Dispatch the same cleanup callback as the hotkey. The OS key itself requires live testing.
        replay.pause(1052, emergency=True)
        self.assertEqual(replay.fsm.state, "STOP")
        self.assert_ledger(replay)
        self.assertFalse(replay.arm(1080))
        replay.tick(1130)
        replay.frame(1190, skeleton("left"))
        self.assertEqual(replay.edges(), [
            (480, Kind.DOWN, Button.L), (513, Kind.UP, Button.L),
            (1023, Kind.DOWN, Button.L), (1052, Kind.UP, Button.L),
        ])
        self.assert_ledger(replay)

    def test_normal_exit_releases_one_owned_button(self):
        replay = self.prepare()
        replay.frame(240, skeleton("middle"))
        replay.frame(302, skeleton("middle"))
        replay.close()
        self.assertEqual(replay.edges(), [(302, Kind.DOWN, Button.R), (302, Kind.UP, Button.R)])
        self.assert_ledger(replay)

    def test_mirrored_calibration_clamps_in_physical_pixels(self):
        calibration = Calibration(
            (WIDTH, HEIGHT), Screen(-1600, 0, 1600, 900, 144, 144), "Right", "Right",
            True, (0.2, 0.15, 0.8, 0.85), (0.5, 0.5),
        )
        self.assertEqual(calibration.map_pointer((0.9, 0.0)), (-1600, 0))
        self.assertEqual(calibration.map_pointer((0.1, 1.0)), (-1, 899))
        self.assertEqual(calibration.clamp_pointer((-1900, 1000)), (-1600, 899))


class DirectSessionTest(unittest.TestCase):
    def test_late_idle_inference_recovers_without_rearm_but_a_stall_pauses(self):
        fsm = DirectFSM(FSMSettings.from_config(CONFIG), "Right", CALIBRATION.map_pointer)
        journal = RunJournal(StringIO(), StringIO(), DoubleClickMetrics(500, 6, 6, 6, 6))
        records = []
        now = timestamp(0)
        fixture = skeleton()
        hand = hand_features(fixture["landmarks"], fixture["handedness"], WIDTH, HEIGHT)
        with (patch("handmouse.safety.monotonic_ns", lambda: now),
              patch("handmouse.run.monotonic_ns", lambda: now),
              SafetyController(MouseOutput(DryRunBackend(), records.append), watchdog_seconds=.300) as safety):
            session = DirectSession(fsm, safety, journal)
            self.assertTrue(safety.arm())
            for frame_id, captured_ms, processed_ms in ((1, 0, 135), (2, 140, 275), (3, 280, 415)):
                now = timestamp(processed_ms)
                state = session.step(frame_id, timestamp(captured_ms), (hand,))
                self.assertEqual((state["reason"], state["safety_state"]), ("stale_capture", "armed"))
            self.assertEqual(records, [])
            for frame_id, ms in enumerate((430, 490, 550, 610), 4):
                now = timestamp(ms)
                state = session.step(frame_id, now, (hand,))
            self.assertEqual(state["state"], "AIM")
            self.assertEqual([record.event.kind for record in records], [Kind.MOVE])
            now = timestamp(910)
            with safety._condition:
                safety._expire(now)
            self.assertEqual(safety.state, "paused")

    def test_late_inference_cannot_renew_an_owned_button(self):
        fsm = DirectFSM(FSMSettings.from_config(CONFIG), "Right", CALIBRATION.map_pointer)
        journal = RunJournal(StringIO(), StringIO(), DoubleClickMetrics(500, 6, 6, 6, 6))
        records = []
        now = timestamp(0)
        with (patch("handmouse.safety.monotonic_ns", lambda: now),
              patch("handmouse.run.monotonic_ns", lambda: now),
              SafetyController(MouseOutput(DryRunBackend(), records.append), watchdog_seconds=.300) as safety):
            session = DirectSession(fsm, safety, journal)
            self.assertTrue(safety.arm())
            for frame_id, ms in enumerate((0, 60, 120, 181, 220, 270), 1):
                now = timestamp(ms)
                fixture = skeleton("neutral" if ms <= 181 else "left")
                hand = hand_features(fixture["landmarks"], fixture["handedness"], WIDTH, HEIGHT)
                session.step(frame_id, now, (hand,))
            self.assertEqual(safety.held, (Button.L,))
            now = timestamp(430)
            with patch.object(safety, "heartbeat", wraps=safety.heartbeat) as heartbeat:
                state = session.step(7, timestamp(300), (hand,))
                heartbeat.assert_not_called()
            self.assertEqual(state["system_held"], "L")
            for ms in (450, 480):
                now = timestamp(ms)
                session.tick()
            self.assertEqual([(record.event.kind, record.reason) for record in records
                              if record.event.kind in (Kind.DOWN, Kind.UP)],
                             [(Kind.DOWN, "pinch_confirmed"), (Kind.UP, "loss_timeout")])
            self.assertFalse(safety.held)

    def test_mid_emit_rearm_rejects_previous_generation_down(self):
        events = StringIO()
        journal = RunJournal(StringIO(), events, DoubleClickMetrics(500, 6, 6, 6, 6))
        fsm = DirectFSM(FSMSettings.from_config(CONFIG), "Right", CALIBRATION.map_pointer)
        replay_ms = 0
        frame_id = 0

        def replay_clock():
            return timestamp(replay_ms)

        with (patch("handmouse.safety.monotonic_ns", replay_clock),
              patch("handmouse.run.monotonic_ns", replay_clock),
              patch("handmouse.win_input.monotonic_ns", replay_clock),
              SafetyController(MouseOutput(DryRunBackend(), on_send=journal.send),
                               watchdog_seconds=30, on_state=journal.safety) as safety):
            session = DirectSession(fsm, safety, journal)

            def frame(ms, pose="neutral"):
                nonlocal replay_ms, frame_id
                replay_ms = ms
                frame_id += 1
                fixture = skeleton(pose)
                hand = hand_features(fixture["landmarks"], fixture["handedness"], WIDTH, HEIGHT)
                return session.step(frame_id, replay_clock(), (hand,))

            session.tick()
            self.assertTrue(safety.arm("generation_integration"))
            for ms in (0, 60, 120, 181):
                frame(ms)
            frame(240, "left")
            old_generation = safety.snapshot().generation
            original_emit = safety.emit

            def rearm_during_emit(kind, *args, **kwargs):
                if kind == Kind.DOWN:
                    safety.pause()
                    self.assertTrue(safety.arm("generation_integration"))
                return original_emit(kind, *args, **kwargs)

            with patch.object(safety, "emit", side_effect=rearm_during_emit):
                blocked = frame(301, "left")
            self.assertGreater(safety.snapshot().generation, old_generation)
            self.assertEqual(blocked["event_sequences"], "")
            self.assertEqual(blocked["state"], "REARM")
            self.assertEqual(blocked["system_held"], "")
            self.assertEqual(frame(360, "left")["state"], "REARM")
            for ms in (421, 482, 543, 603):
                frame(ms)
            frame(663, "left")
            self.assertEqual(frame(724, "left")["system_held"], "L")
            replay_ms = 750
            safety.emergency_stop()
            session.tick()
            self.assertEqual(fsm.state, "STOP")
            self.assertIsNone(fsm.held)
            self.assertEqual(safety.held, ())
            frame(784, "left")
        records = list(csv.DictReader(StringIO(events.getvalue())))
        SESSION_ROWS.extend(records)
        self.assertEqual(
            [(row["kind"], row["status"], row["system_held"], row["reason"])
             for row in records if row["kind"] in ("down", "up")],
            [("down", "dry_run", "L", "pinch_confirmed"), ("up", "dry_run", "", "emergency_stop")],
        )


def tearDownModule():
    evidence = os.getenv("S3_REPLAY_EVIDENCE_DIR")
    if not evidence:
        return
    directory = Path(evidence)
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (("replay_frames.csv", FRAME_ROWS), ("replay_events.csv", EVENT_ROWS),
                       ("replay_safety.csv", SAFETY_ROWS), ("replay_session.csv", SESSION_ROWS)):
        if rows:
            with (directory / name).open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
