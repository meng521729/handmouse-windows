"""Regress palm hysteresis and a snapped hold under the direct strategy."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from handmouse.aim import AnchorAim
from handmouse.button_snap import ButtonSnap, MS, Target
from handmouse.events import Button, Kind
from handmouse.run import arguments
from test_fsm import CALIBRATION, Replay
from test_prefreeze import TARGET_CENTER, pose


class CachedButtons:
    def __init__(self, target):
        self.item = target

    def targets(self, **_):
        return (self.item,) if self.item else ()


class SnapTest(unittest.TestCase):
    def test_net_palm_exit_and_rearm(self):
        target = Target((1,), (94, 94, 106, 106), (100, 100), 2, 2)
        snap = ButtonSnap(CALIBRATION, CachedButtons(target))
        displayed = (90, 100)
        t = 0

        def aim(palm_x, free=(90, 100), preparing=False):
            nonlocal displayed, t
            t += 30 * MS
            displayed = snap.aim(free, free, (palm_x, 110), displayed, t,
                                 eligible=not preparing, preparing=preparing)
            return displayed

        for _ in range(6):
            aim(80)
        self.assertEqual(displayed, target.point)
        for offset in (4, -4) * 12:
            self.assertEqual(aim(80 + offset), target.point)
        for _ in range(6):
            self.assertEqual(aim(93, preparing=True), target.point)
        for _ in range(4):
            self.assertEqual(aim(93), target.point)
        self.assertEqual(snap.reason, "palm_exit")
        self.assertEqual(snap.jump_px, 0)
        for _ in range(18):
            aim(94)
        self.assertEqual(displayed, (90, 100))
        self.assertEqual(snap.blocked, target)
        aim(94, free=(57, 100))
        for _ in range(7):
            aim(94)
        self.assertEqual(snap.target, target)

    def test_direct_snapped_drag_and_lost_target_preserve_edges(self):
        x, y = TARGET_CENTER
        target = Target((1,), (x - 6, y - 6, x + 6, y + 6), (x + 3, y), 2, 2)
        discovery = CachedButtons(target)
        replay = Replay(self, button_snap=ButtonSnap(CALIBRATION, discovery),
                        snap_drag_aim=AnchorAim(CALIBRATION, (16, 16)))
        replay.arm()
        for ms in range(0, 390, 30):
            replay.frame(ms, pose())
        replay.frame(390, pose("band", tip_dx=20))
        replay.frame(420, pose("left", tip_dx=20))
        replay.frame(460, pose("left", tip_dx=20))
        self.assertEqual(replay.fsm.pointer, target.point)
        discovery.item = None
        for ms, dx in ((490, 104), (520, 111), (550, 120)):
            replay.frame(ms, pose("left", dx=dx))
        self.assertEqual(replay.fsm.reason, "anchor_drag_takeover")
        self.assertEqual(replay.fsm.pointer, target.point)
        replay.frame(580, pose("left", dx=135))
        self.assertGreater(replay.fsm.pointer[0], target.point[0])
        replay.tick(760)
        replay.tick(800)
        self.assertEqual(replay.edges(), [(460, Kind.DOWN, Button.L), (760, Kind.UP, Button.L)])
        self.assertFalse(replay.safety.held)

    def test_option_off_by_default_and_available_in_both_entries(self):
        self.assertFalse(arguments(["--dry-run", "--out", "unused"]).button_snap)
        for mode in ("--dry-run", "--live"):
            self.assertTrue(arguments([mode, "--button-snap", "--out", "unused"]).button_snap)

    def test_single_hand_candidate_is_optional(self):
        flags = ["--live", "--button-snap", "--out", "unused"]
        self.assertEqual(arguments(flags).hand_candidates, 2)
        self.assertEqual(arguments(flags + ["--hand-candidates", "1"]).hand_candidates, 1)

    @unittest.skipUnless(os.name == "nt", "Windows UI Automation worker")
    def test_scoped_cache_nearby_requires_full_coverage_but_keeps_attached_target(self):
        from handmouse.button_discovery import VerificationScope, WindowsButtons
        from handmouse.button_snap import Target

        discovery = WindowsButtons(CALIBRATION)
        discovery.user = SimpleNamespace(GetForegroundWindow=lambda: 7)
        discovery._foreground = 7
        scope = VerificationScope((100, 100), 72, (180, 115, 192, 127))
        local = Target((7, 1), (150, 110, 165, 125), (155, 115), 0, 7)
        attached = Target((7, 2), scope.keep_bounds, (185, 120), 0, 7)
        window = (0, 0, 300, 300)
        discovery._snapshot = 7, 0, 1, window, ((local, None), (attached, None)), scope
        with (patch("handmouse.button_discovery.monotonic_ns", return_value=2),
              patch.object(discovery, "_rect", return_value=window),
              patch.object(discovery, "_visible", return_value=True)):
            self.assertEqual(discovery.targets(refresh=False, near=((148, 120), 24)), (local,))
            self.assertEqual(discovery.targets(refresh=False, near=((149, 120), 24), keep=attached), (attached,))

    @unittest.skipUnless(os.name == "nt", "Windows UI Automation worker")
    def test_hard_timeout_cools_only_the_failed_foreground_window(self):
        from handmouse.button_discovery import DiscoverySettings, WindowsButtons

        discovery = WindowsButtons(CALIBRATION, settings=DiscoverySettings(refresh_ms=1))
        now = 0
        requests = iter(((0, 7), (10, 7), (600, 7), (620, 8), (640, 8), (2000, 7), (2010, 7)))
        attempted = []

        def next_request(_):
            nonlocal now
            value = next(requests, None)
            if value is None:
                discovery._request = None
                discovery._stop.set()
                return
            ms, window = value
            now = ms * MS
            discovery._request = window, now, discovery._epoch, None

        def query(_, window, _scope, _diagnostic):
            attempted.append((now // MS, window))
            if len(attempted) == 1:
                raise TimeoutError("test provider timed out")
            return None

        discovery._wake = SimpleNamespace(wait=next_request, clear=lambda: None)
        with (patch("handmouse.button_discovery.monotonic_ns", lambda: now),
              patch("handmouse.button_discovery.Popen", return_value=object()),
              patch.object(discovery, "_response", return_value="ready"),
              patch.object(discovery, "_query", side_effect=query),
              patch.object(discovery, "_close")):
            discovery._poll(Path(__file__))
        self.assertEqual(attempted, [(10, 7), (640, 8), (2010, 7)])
