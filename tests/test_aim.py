import unittest

from handmouse.aim import AnchorAim
from handmouse.events import Button, Kind
from test_fsm import CALIBRATION, Replay, skeleton, timestamp


class AnchorTest(unittest.TestCase):
    def strategy(self, anchor):
        replay = Replay(self, anchor=AnchorAim(CALIBRATION, (16, 16)) if anchor else None)
        replay.arm()
        for ms in (0, 63, 121, 181, 201, 221, 241, 261):
            replay.frame(ms, skeleton(dx=100))
        return replay

    def test_anchor_age_distance_and_replacement(self):
        aim = AnchorAim(CALIBRATION, (16, 16))
        for ms in (0, 20, 40, 60):
            aim.observe(timestamp(ms), (300, 400))
        aim.prepare(.47, timestamp(80))
        self.assertEqual(aim.begin(timestamp(120), (315, 400), (250, 260)), (300, 400))
        self.assertEqual((aim.lock_age_ms, aim.lock_reason), (60, "stable"))
        for age, point, reason in ((181, (315, 400), "prepare_expired"), (40, (350, 400), "anchor_too_far")):
            aim.reset()
            aim.observe(timestamp(220), (300, 400))
            aim.prepare(.41, timestamp(240))
            self.assertEqual(aim.begin(timestamp(240 + age), point, (250, 260)), point)
            self.assertEqual(aim.lock_reason, reason)
        aim.reset()
        aim.observe(timestamp(300), (300, 400))
        aim.prepare(.47, timestamp(320))
        aim.prepare(.72, timestamp(340))
        aim.observe(timestamp(340), (309, 400))
        aim.prepare(.47, timestamp(360))
        self.assertEqual(aim.begin(timestamp(400), (315, 400), (250, 260)), (309, 400))

    def test_down_up_pair_and_drag_crosses_a_window_boundary(self):
        for anchor in (False, True):
            with self.subTest(anchor=anchor):
                r = self.strategy(anchor)
                before = r.fsm.pointer
                for ms in (281, 301, 321):
                    r.frame(ms, skeleton("left", dx=100))
                down = next(row.event for _, row in r.records if row.event.kind == Kind.DOWN)
                if anchor:
                    self.assertEqual(down.x, before[0])
                for ms, dx in ((351, 104), (381, 116)):
                    r.frame(ms, skeleton("left", dx=dx))
                previous = r.fsm.pointer
                actions = r.frame(411, skeleton("left", dx=128))
                if anchor:
                    self.assertEqual(r.fsm.reason, "anchor_drag_takeover")
                    self.assertEqual(actions, ())
                    self.assertEqual(r.fsm.pointer, previous)
                for ms, dx in ((441, 140), (471, 165), (501, 200), (531, 235)):
                    r.frame(ms, skeleton("left", dx=dx))
                held_crossings = [row.event for _, row in r.records
                                  if row.event.kind == Kind.MOVE and row.held and row.event.x >= 1430]
                self.assertTrue(held_crossings)
                previous = r.fsm.pointer
                self.assertEqual(r.frame(561, skeleton(dx=227)), ())
                self.assertEqual(r.fsm.pointer, previous)
                r.frame(601, skeleton(dx=221))
                self.assertEqual(r.edges(), [(321, Kind.DOWN, Button.L), (601, Kind.UP, Button.L)])
                self.assertFalse(r.safety.held)

    def test_short_loss_rebases_active_drag_and_long_loss_releases_once(self):
        for anchor in (False, True):
            with self.subTest(anchor=anchor):
                r = self.strategy(anchor)
                for ms, dx in ((281, 100), (321, 100), (351, 112), (381, 124), (411, 136), (441, 153), (471, 171)):
                    r.frame(ms, skeleton("left", dx=dx))
                before = r.fsm.pointer
                self.assertEqual(r.frame(501), ())
                self.assertEqual(r.frame(551, skeleton("left", dx=188)), ())
                self.assertEqual(r.fsm.pointer, before)
                self.assertEqual(r.fsm.reason, "lost_closed_rebase")
                self.assertEqual(r.fsm.state, "DRAG" if anchor else "HELD")
                self.assertEqual(r.safety.held, (Button.L,))
                self.assertEqual(r.tick(730), ())
                r.tick(731)
                r.tick(901)
                self.assertEqual(r.edges(), [(321, Kind.DOWN, Button.L), (731, Kind.UP, Button.L)])
                self.assertFalse(r.safety.held)

    def test_release_ramp_starts_at_held_position_and_decays(self):
        aim = AnchorAim(CALIBRATION, (16, 16))
        aim.release(timestamp(100), (100, 200), (140, 220))
        self.assertEqual(aim.return_to_aim((140, 220), timestamp(100)), (100, 200))
        self.assertEqual(aim.return_to_aim((140, 220), timestamp(150)), (120, 210))
        self.assertEqual(aim.return_to_aim((140, 220), timestamp(200)), (140, 220))
