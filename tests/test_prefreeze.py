"""Paired landmark cases through AnchorAim, DirectFSM, and the dry-run ledger."""

from dataclasses import asdict
import os
from pathlib import Path
import unittest

from handmouse.aim import AnchorAim
from handmouse.events import Button, Kind
from handmouse.run import arguments
from test_fsm import BASE_NS, CALIBRATION, CONFIG, EVENT_ROWS, Replay, skeleton
from tools.s3_pointer_report import write_csv, write_json


WINDOW_X = 1450
TRAJECTORIES, TRIALS = [], []


def pose(name="neutral", *, dx=100, tip_dx=0):
    hand = skeleton(name, dx=dx)
    for index in (8, 4):
        x, y, z = hand["landmarks"][index]
        hand["landmarks"][index] = (x + tip_dx / CALIBRATION.capture_size[0], y, z)
    return hand


TARGET_CENTER = CALIBRATION.map_pointer(pose()["landmarks"][8][:2])
TARGET = (*[coordinate - 6 for coordinate in TARGET_CENTER],
          *[coordinate + 6 for coordinate in TARGET_CENTER])


def inside(x, y):
    left, top, right, bottom = TARGET
    return left <= x < right and top <= y < bottom


class TraceReplay(Replay):
    def __init__(self, case, policy, scenario):
        super().__init__(case, anchor=AnchorAim(CALIBRATION, (16, 16), prefreeze=policy == "prefreeze"))
        self.scenario = f"prefreeze/{policy}/{scenario}"
        self.policy = policy
        self.trial = scenario

    def _snapshot(self, previous, actions, candidates=(), *, interval_ms=None, prior_count=None):
        super()._snapshot(previous, actions, candidates, interval_ms=interval_ms, prior_count=prior_count)
        fsm = self.fsm
        hand = fsm.selected if self.operation == "frame" else None
        tip_x, tip_y = CALIBRATION.map_pointer(hand.pointer) if hand else (None, None)
        palm_x, palm_y = fsm.anchor._palm(hand.palm) if hand else (None, None)
        filter_x, filter_y = fsm.filtered_point or (None, None)
        lock_x, lock_y = fsm.anchor.lock or (None, None)
        freeze_x, freeze_y = fsm.anchor.frozen_point or (None, None)
        x, y = fsm.pointer or (None, None)
        out_x, out_y = self.output.position
        TRAJECTORIES.append(dict(policy=self.policy, trial=self.trial, time_ms=(self.now_ns - BASE_NS) / 1e6,
                                 frame_id=self.frame_id if self.operation == "frame" else None,
                                 operation=self.operation, state=fsm.state, reason=fsm.reason,
                                 pinch_ratio=hand.thumb_distances[8] if hand else None,
                                 tip_x=tip_x, tip_y=tip_y, palm_x=palm_x, palm_y=palm_y,
                                 filter_x=filter_x, filter_y=filter_y, freeze_x=freeze_x, freeze_y=freeze_y,
                                 lock_x=lock_x, lock_y=lock_y, lock_reason=fsm.anchor.lock_reason,
                                 displayed_x=x, displayed_y=y, output_x=out_x, output_y=out_y,
                                 held=" ".join(self.safety.held)))


class PreFreezeTest(unittest.TestCase):
    def run_case(self, scenario, steps, edges, check):
        for policy in ("anchor", "prefreeze"):
            with self.subTest(policy=policy, trial=scenario):
                replay = TraceReplay(self, policy, scenario)
                self.assertTrue(replay.arm())
                for ms in (0, 63, 121, 181, 221, 261):
                    replay.frame(ms, pose())
                self.assertEqual(replay.fsm.pointer, TARGET_CENTER)
                start = len(TRAJECTORIES)
                for ms, sample in steps:
                    if sample == "tick":
                        replay.tick(ms)
                    elif sample == "stop":
                        replay.pause(ms, emergency=True)
                    elif sample is None:
                        replay.frame(ms)
                    else:
                        replay.frame(ms, sample)
                self.assertEqual(replay.edges(), [(ms, kind, Button.L) for ms, kind in edges])
                self.assertFalse(replay.safety.held)
                self.assertTrue(all(record.status == "dry_run" for _, record in replay.records))
                rows = {row["time_ms"]: row for row in TRAJECTORIES[start:]}
                check(policy, replay, rows)
                downs = [record for _, record in replay.records if record.event.kind == Kind.DOWN]
                TRIALS.append(dict(source="synthetic_landmarks_dry_run", policy=policy, trial=scenario, passed=1,
                                   down_count=len(downs), up_count=len(edges) - len(downs),
                                   target_left=TARGET[0] if scenario == "target_edge" else None,
                                   target_top=TARGET[1] if scenario == "target_edge" else None,
                                   target_right=TARGET[2] if scenario == "target_edge" else None,
                                   target_bottom=TARGET[3] if scenario == "target_edge" else None,
                                   before_in=1 if scenario == "target_edge" else None,
                                   first_down_in=int(inside(downs[0].event.x, downs[0].event.y))
                                   if scenario == "target_edge" else None))
                replay.close()

    def test_entry(self):
        args = arguments(["--dry-run", "--out", "unused", "--strategy", "prefreeze", "--pointer-filter", "ema"])
        self.assertEqual((args.strategy, args.pointer_filter), ("prefreeze", "ema"))

    def test_target_edge(self):
        def check(policy, replay, rows):
            if policy == "prefreeze":
                for ms in (301, 341):
                    self.assertEqual(rows[ms]["output_x"], TARGET_CENTER[0])
                    self.assertEqual(rows[ms]["freeze_x"], TARGET_CENTER[0])
                    self.assertGreater(rows[ms]["filter_x"], TARGET_CENTER[0] + 6)
                self.assertEqual(rows[381]["lock_reason"], "prefrozen")
            down = next(record.event for _, record in replay.records if record.event.kind == Kind.DOWN)
            self.assertEqual(inside(down.x, down.y), policy == "prefreeze")

        # A nearer right pair while the left pair is still open must not
        # erase the evidence that the left subsequently crossed its threshold.
        previous = pose()
        landmarks = previous["landmarks"]
        x, y, z = landmarks[8]
        landmarks[4] = (x + 26 / CALIBRATION.capture_size[0], y, z)
        landmarks[12] = (x + 49 / CALIBRATION.capture_size[0], y, z)
        self.run_case("target_edge", [(281, previous), (301, pose("band", tip_dx=30)), (341, pose("left", tip_dx=30)),
                                       (381, pose("left", tip_dx=30)), (421, pose()), (461, pose())],
                      [(381, Kind.DOWN), (461, Kind.UP)], check)

    def test_cancellation_and_return(self):
        def check(policy, replay, rows):
            if policy == "prefreeze":
                for ms in (301, 341, 381):
                    self.assertEqual(rows[ms]["output_x"], TARGET_CENTER[0])
                self.assertIsNone(rows[381]["freeze_x"])
                self.assertGreater(rows[421]["output_x"], rows[381]["output_x"])
                self.assertLess(rows[421]["output_x"], rows[421]["filter_x"])
                self.assertEqual(rows[481]["output_x"], round(rows[481]["filter_x"]))

        self.run_case("cancel", [(301, pose("band", tip_dx=30)), (341, pose("left", tip_dx=30)),
                                  (381, pose(tip_dx=30)), (421, pose(tip_dx=30)), (481, pose(tip_dx=30))],
                      [], check)

    def test_slow_pinch_and_timeout(self):
        def check(policy, replay, rows):
            if policy == "prefreeze":
                self.assertEqual(rows[461]["output_x"], TARGET_CENTER[0])
                self.assertEqual(rows[481]["output_x"], TARGET_CENTER[0])
                self.assertIsNone(rows[481]["freeze_x"])
                self.assertGreater(rows[521]["output_x"], TARGET_CENTER[0])
                self.assertLess(rows[521]["output_x"], rows[521]["filter_x"])
                self.assertIsNone(rows[561]["freeze_x"])
                self.assertEqual(rows[621]["lock_reason"], "prefreeze_follow")
                self.assertGreater(rows[621]["output_x"], TARGET_CENTER[0])

        steps = [(ms, pose("band", tip_dx=30)) for ms in (301, 341, 381, 421, 461, 481, 521, 561)]
        steps += [(581, pose("left", tip_dx=30)), (621, pose("left", tip_dx=30)), (661, pose()), (701, pose())]
        self.run_case("slow_timeout", steps, [(621, Kind.DOWN), (701, Kind.UP)], check)

    def test_double_click(self):
        def check(policy, replay, rows):
            points = [(record.event.x, record.event.y) for _, record in replay.records
                      if record.event.kind == Kind.DOWN]
            self.assertEqual(points, [TARGET_CENTER, TARGET_CENTER])
            self.assertLess(461 - 341, 500)

        steps = [(ms, pose(name)) for ms, name in (
            (281, "band"), (301, "left"), (341, "left"), (361, "neutral"), (401, "neutral"),
            (411, "neutral"), (421, "band"), (426, "left"), (461, "left"), (481, "neutral"), (521, "neutral"))]
        self.run_case("double_click", steps, [(341, Kind.DOWN), (401, Kind.UP), (461, Kind.DOWN), (521, Kind.UP)], check)

    def test_drag_and_cross_window_capture(self):
        def check(policy, replay, rows):
            self.assertEqual(rows[501]["reason"], "anchor_drag_takeover")
            self.assertEqual(rows[461]["output_x"], rows[501]["output_x"])
            self.assertEqual(rows[501]["output_x"], rows[501]["lock_x"])
            points = [rows[ms]["output_x"] for ms in (501, 531, 561, 591)]
            self.assertEqual(points, sorted(set(points)))
            self.assertLess(points[0], WINDOW_X)
            self.assertGreater(points[-1], WINDOW_X)
            for ms in (501, 531, 561, 591, 621):
                self.assertEqual(rows[ms]["held"], "L")
            self.assertEqual(rows[661]["output_x"], points[-1])
            self.assertLess(abs(rows[691]["output_x"] - rows[691]["filter_x"]),
                            abs(points[-1] - rows[691]["filter_x"]))

        steps = [(301, pose("band", tip_dx=30)), (341, pose("left", tip_dx=30)), (381, pose("left", tip_dx=30))]
        steps += [(ms, pose("left", dx=dx)) for ms, dx in (
            (421, 108), (461, 120), (501, 135), (531, 150), (561, 178), (591, 202))]
        steps += [(621, pose(dx=198)), (661, pose(dx=191)), (691, pose(dx=191)), (761, pose(dx=191))]
        self.run_case("drag_cross_window", steps, [(381, Kind.DOWN), (661, Kind.UP)], check)

    def test_short_loss_continues_drag_and_long_loss_releases_once(self):
        def check(policy, replay, rows):
            self.assertEqual(rows[561]["reason"], "lost_closed_rebase")
            self.assertEqual(rows[561]["output_x"], rows[501]["output_x"])
            self.assertEqual(rows[561]["held"], "L")
            self.assertGreater(rows[601]["output_x"], rows[561]["output_x"])
            for ms in (711, 780):
                self.assertEqual(rows[ms]["held"], "L")
            self.assertEqual(rows[781]["reason"], "loss_timeout")
            self.assertEqual(rows[781]["held"], "")

        steps = [(301, pose("band")), (341, pose("left")), (381, pose("left"))]
        steps += [(ms, pose("left", dx=dx)) for ms, dx in ((411, 110), (441, 125), (471, 140), (501, 155))]
        steps += [(521, None), (561, pose("left", dx=165)), (601, pose("left", dx=185)),
                  (711, "tick"), (780, "tick"), (781, "tick"), (901, "tick")]
        self.run_case("short_and_long_loss", steps, [(381, Kind.DOWN), (781, Kind.UP)], check)

    def test_emergency_stops_once(self):
        def check(policy, replay, rows):
            self.assertEqual(rows[415]["state"], "STOP")
            self.assertEqual(rows[415]["held"], "")
            self.assertEqual(rows[481]["state"], "STOP")
            up = next(record for _, record in replay.records if record.event.kind == Kind.UP)
            self.assertEqual(up.reason, "emergency_stop")

        self.run_case("emergency", [(301, pose("band")), (341, pose("left")), (381, pose("left")),
                                     (415, "stop"), (481, pose("left")), (581, "tick")],
                      [(381, Kind.DOWN), (415, Kind.UP)], check)


def tearDownModule():
    evidence = os.getenv("S5_PREFREEZE_EVIDENCE_DIR")
    if not evidence:
        return
    out = Path(evidence)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "同帧轨迹.csv", TRAJECTORIES)
    write_csv(out / "合成试次.csv", TRIALS)
    edges = [row for row in EVENT_ROWS if row["scenario"].startswith("prefreeze/")
             and row["kind"] in (Kind.DOWN, Kind.UP)]
    write_csv(out / "合成DownUp.csv", edges)
    write_json(out / "冻结协议.json", dict(source="synthetic_landmarks_dry_run",
               comparison=["anchor", "prefreeze"], pointer_filter="ema", shared_config=CONFIG,
               calibration=CALIBRATION.as_record(), drag_rectangle_px=[16, 16], simulated_window_x_px=WINDOW_X,
               anchor_settings=asdict(AnchorAim(CALIBRATION, (16, 16)).settings),
               target_rectangle_px=TARGET, clock="synthetic integer ms before dry-run send",
               trial_denominator_per_policy=len({row["trial"] for row in TRIALS}),
               formal_operator_trial_count=0))
