"""Focused regression coverage for realtime pointing, ownership, and mode isolation."""

from dataclasses import replace
from threading import Event
import unittest

from handmouse.events import Button, Kind
from handmouse.features import Calibration, Screen, hand_features
from handmouse.realtime import AsyncTargets, Display, calibrated_for_capture, preview_text, send_actions
from handmouse.realtime_control import MS, PersonalPointer, RealtimeControl, RealtimeSettings
from handmouse.safety import SafetyController
from handmouse.win_input import DryRunBackend, MouseOutput
from test_fsm import skeleton


CALIBRATION = Calibration((640,480), Screen(-1280,0,3200,1080,144,144),
                          "Right", "Right", True, (.15,.20,.85,.80), (.58,.53))


class RealtimeTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000 * MS
        self.control = RealtimeControl(CALIBRATION)
        self.control.reset(self.now)

    def sample(self, pose="neutral", x=0, y=0, dt=42, age=7, handedness="Right"):
        self.now += dt * MS
        features = None
        if pose is not None:
            candidate = skeleton(pose, dx=x, dy=y, handedness=handedness)
            features = hand_features(candidate["landmarks"], candidate["handedness"], 640,480)
        return self.control.step(self.now, self.now + age*MS, [features] if features else [])

    def samples(self, count, *args, **kwargs):
        return [action for _ in range(count) for action in self.sample(*args, **kwargs)]

    @staticmethod
    def edges(actions):
        return [(action.kind, action.button) for action in actions if action.kind in (Kind.DOWN, Kind.UP)]

    def test_starts_moving_when_already_pinched_requires_observed_open(self):
        self.assertEqual(self.sample("left")[0].kind, Kind.MOVE)
        self.assertEqual(self.edges(self.samples(4,"left")), [])
        self.sample()
        self.assertEqual(self.edges(self.samples(4,"left")), [])
        self.samples(3)
        self.assertEqual(self.edges(self.samples(3,"left")), [(Kind.DOWN,Button.L)])
        self.assertEqual(self.edges(self.samples(3)), [(Kind.UP,Button.L)])

    def test_palm_preview_tracks_translation_without_running_gestures(self):
        self.control = RealtimeControl(CALIBRATION, palm_only=True, pointer_only=True)
        self.control.reset(self.now)
        first = self.sample("palm")
        self.assertEqual([action.kind for action in first], [Kind.MOVE])
        point = self.control.pointer
        for target in ((.15, .2), (.85, .8), (.5, .5)):
            self.now += 42 * MS
            hand = replace(self.control.hand, pointer=target)
            self.assertEqual(self.control.step(self.now, self.now, [hand]), [])
            self.assertEqual(self.control.pointer, point)
        actions = self.samples(22, "palm", x=45) + self.samples(5, "left", x=45)
        self.assertTrue(actions)
        self.assertTrue(all(action.kind == Kind.MOVE for action in actions))
        self.assertNotEqual(self.control.pointer, point)
        self.assertEqual(self.control.layer, "normal")

    def test_live_palm_can_click_after_natural_palm_dwell(self):
        self.control = RealtimeControl(CALIBRATION, palm_only=True)
        self.control.reset(self.now)
        self.samples(3)
        self.samples(22, "palm")
        self.samples(12, "palm", x=25)
        point = self.control.pointer
        close = self.samples(16, "left", x=25)
        self.assertEqual(self.control.layer, "normal")
        self.assertEqual(self.edges(close), [(Kind.DOWN, Button.L)])
        self.assertEqual(next(a.point for a in close if a.kind == Kind.DOWN), point)
        self.assertEqual(self.edges(self.samples(2, "palm", x=25)), [(Kind.UP, Button.L)])
        self.assertEqual(self.control.pointer, point)
        self.assertEqual(self.edges(self.samples(2, "palm", x=25)), [])

    def test_live_palm_layer_switch_respects_active_button(self):
        self.control = RealtimeControl(CALIBRATION, palm_only=True)
        self.control.reset(self.now)
        self.samples(4, "palm")
        self.assertEqual(self.edges(self.samples(3, "left")), [(Kind.DOWN, Button.L)])
        self.assertFalse(self.control.toggle_layer())
        self.assertEqual(self.edges(self.samples(3, "palm")), [(Kind.UP, Button.L)])
        self.assertTrue(self.control.toggle_layer())
        self.assertEqual(self.control.layer, "extended")
        self.samples(4, "palm")
        self.assertEqual(self.edges(self.samples(3, "left")), [(Kind.DOWN, Button.M)])

    def test_starting_palm_neither_blocks_movement_nor_changes_layer(self):
        self.assertEqual(self.sample("palm")[0].kind, Kind.MOVE)
        self.samples(21,"palm")
        self.assertEqual(self.control.layer, "normal")
        self.sample()
        self.samples(21,"palm")
        self.assertEqual(self.control.layer, "extended")
        self.samples(21,"palm")
        self.assertEqual(self.control.layer, "extended")

    def test_pointer_only_ignores_press_scroll_and_layer(self):
        self.control = RealtimeControl(CALIBRATION, pointer_only=True)
        self.control.reset(self.now)
        all_actions = self.samples(5) + self.samples(8,"left",x=20) + self.samples(30,"palm")
        all_actions += self.samples(12,"v",y=-20)
        self.assertTrue(all_actions)
        self.assertEqual({action.kind for action in all_actions}, {Kind.MOVE})
        self.assertEqual(self.control.layer, "normal")

    def test_dual_age_deadlines_late_hand_aims_without_edges(self):
        self.samples(4)
        moving = self.samples(6,"left", x=22, age=140)
        self.assertIn(Kind.MOVE, {action.kind for action in moving})
        self.assertFalse(self.edges(moving))
        frozen = self.control.pointer
        self.assertEqual(self.sample(x=60, age=220), [])
        self.assertEqual(self.control.pointer, frozen)

    def test_pre_arm_data_and_other_hand_cannot_send(self):
        candidate = skeleton()
        good = hand_features(candidate["landmarks"], "Right", 640,480)
        self.assertEqual(self.control.step(self.now-MS, self.now, [good]), [])
        self.assertEqual(self.sample(handedness="Left"), [])
        self.assertEqual(self.control.reason, "wrong_hand")
        self.assertEqual(self.sample()[0].kind,Kind.MOVE)

    def test_short_loss_rebases_drag_and_long_loss_releases_once(self):
        self.samples(3)
        self.samples(3,"left")
        for dx in range(4,35,4):
            self.sample("left", x=dx)
        self.assertIsNotNone(self.control.drag)
        keep = self.control.pointer
        self.sample(None)
        self.assertEqual(self.sample("left",x=39), [])
        self.assertEqual(self.control.pointer, keep)
        self.assertEqual(self.control.held, Button.L)
        released = self.control.tick(self.now + 200*MS)
        self.assertEqual(self.edges(released), [(Kind.UP,Button.L)])
        self.assertEqual(self.control.tick(self.now+350*MS), [])

    def test_ambiguity_after_loss_cannot_hold_forever(self):
        self.samples(3)
        self.samples(3,"left")
        self.sample(None)
        result = self.samples(7,"band")
        self.assertEqual(self.edges(result), [(Kind.UP,Button.L)])

    def test_right_extended_middle_back_forward_and_scroll_axes(self):
        self.samples(4)
        self.assertEqual(self.edges(self.samples(3,"middle")), [(Kind.DOWN,Button.R)])
        self.assertEqual(self.edges(self.samples(4)), [(Kind.UP,Button.R)])
        self.samples(8,"v")
        vertical = self.sample("v", y=-25)
        self.assertTrue(any(a.kind==Kind.WHEEL and a.delta>0 for a in vertical))
        self.assertFalse(any(a.kind==Kind.HWHEEL for a in self.sample("v",x=-25,y=-25)))
        self.samples(4)
        self.samples(21,"palm")
        self.samples(4)
        for pose, button in (("left",Button.M),("middle",Button.X1),("ring",Button.X2)):
            self.assertEqual(self.edges(self.samples(3,pose)), [(Kind.DOWN,button)])
            self.assertEqual(self.edges(self.samples(4)), [(Kind.UP,button)])
        self.samples(8,"v")
        horizontal = self.sample("v",x=-25)
        self.assertTrue(any(a.kind==Kind.HWHEEL and a.delta>0 for a in horizontal))

    def test_personal_three_points_display_transform_and_aspect(self):
        mapping = PersonalPointer(CALIBRATION, RealtimeSettings())
        self.assertEqual(tuple(round(x,4) for x in mapping.map_image((.85,.20))), (-1280.,0.))
        self.assertEqual(tuple(round(x,4) for x in mapping.map_image((.15,.80))), (1919.,1079.))
        self.assertEqual(tuple(round(x,4) for x in mapping.map_image((.42,.53))), (319.5,539.5))
        doubled, fallback = calibrated_for_capture(CALIBRATION,(1280,960))
        self.assertFalse(fallback)
        self.assertEqual(doubled.bounds,CALIBRATION.bounds)
        wider, fallback = calibrated_for_capture(CALIBRATION,(1280,720))
        self.assertTrue(fallback)
        self.assertEqual(wider.capture_size,(1280,720))

    def test_stalled_discovery_does_not_stop_follow_or_release(self):
        entered, unblock = Event(), Event()

        class BlockingDiscovery:
            def targets(self, **_):
                entered.set()
                unblock.wait(1)
                return ()

        from handmouse.button_snap import ButtonSnap
        sent = []
        try:
            with AsyncTargets(BlockingDiscovery()) as targets, SafetyController(
                MouseOutput(DryRunBackend(), on_send=sent.append), watchdog_seconds=3.
            ) as safety:
                self.control = RealtimeControl(CALIBRATION,snap=ButtonSnap(CALIBRATION,targets))
                self.control.reset(self.now)
                safety.arm()
                generation = safety.snapshot().generation
                send_actions(safety,self.samples(4),"open",generation)
                self.assertTrue(entered.wait(.3))
                send_actions(safety,self.samples(3,x=12),"move",generation)
                send_actions(safety,self.samples(3,"left",x=12),"close",generation)
                self.assertEqual(safety.held,(Button.L,))
                send_actions(safety,self.control.tick(self.now+200*MS),"timeout",generation)
                self.assertEqual(safety.held,())
                self.assertEqual(len([row for row in sent if row.event.kind == Kind.UP]),1)
                self.assertFalse(unblock.is_set())
                unblock.set()
        finally:
            unblock.set()

    def test_snap_disappearing_during_prepare_cancels_down(self):
        from handmouse.button_snap import ButtonSnap, Target

        class Discovery:
            target = None

            def targets(self, **_):
                return (self.target,) if self.target else ()

        discovery = Discovery()
        self.control.snap = ButtonSnap(CALIBRATION, discovery)
        self.sample()
        x, y = self.control.pointer
        target = Target((1,), (x, y-3, x+9, y+4), (x+5, y), 1, 1)
        discovery.target = target
        self.samples(6)
        self.assertEqual(self.control.pointer, target.point)
        self.sample("left")
        discovery.target = None
        self.assertEqual(self.edges(self.sample("left")), [])
        self.assertEqual(self.control.reason, "snap_target_expired")
        self.assertFalse(self.control.held)

    def test_missing_frame_does_not_reset_plausible_pointing(self):
        self.samples(3)
        previous = self.control.pointer
        moves = self.sample(x=20, dt=130)
        self.assertIn(Kind.MOVE, {a.kind for a in moves})
        self.assertNotEqual(self.control.pointer, previous)
        self.assertIsNone(self.control.recovery)
        self.assertEqual(self.edges(self.sample("left")), [])

    def test_bridge_stops_at_observed_target_and_cancels_on_loss(self):
        self.samples(4)
        self.sample(x=30)
        self.assertIsNotNone(self.control.bridge)
        target = self.control.bridge[3]
        self.control.tick(self.now+32*MS)
        self.assertEqual(self.control.pointer, tuple(round(v) for v in target))
        self.assertIsNone(self.control.bridge)
        self.sample(x=44)
        self.assertIsNotNone(self.control.bridge)
        self.sample(None, dt=15)
        frozen = self.control.pointer
        self.assertEqual(self.control.tick(self.now+45*MS), [])
        self.assertEqual(self.control.pointer, frozen)

    def test_preview_reports_actual_drag_scroll_and_loss_in_chinese(self):
        drag = Display(status="held", held=Button.L, dragging=True, reason="aim")
        self.assertEqual(preview_text(drag, pointer_only=False),
                         ("正在拖动", "按住左键移动，松开捏合结束拖动"))
        loss = replace(drag, status="lost", reason="no_valid_hand")
        self.assertEqual(preview_text(loss, pointer_only=False), ("暂时丢手", "指针停住，短暂保持左键"))
        scrolling = Display(status="tracking", reason="scroll", scroll_axis=Kind.HWHEEL)
        self.assertEqual(preview_text(scrolling, pointer_only=False), ("识别到双指", "横向滚动页面"))

    def test_preview_distinguishes_cursor_preview_and_pending_gesture(self):
        aiming = Display(status="tracking", reason="aim")
        self.assertEqual(preview_text(aiming, pointer_only=True), ("正在跟踪", "移动预览中的指针"))
        self.assertEqual(preview_text(aiming, pointer_only=False), ("正在跟踪", "移动系统指针"))
        pending = replace(aiming, pose="scroll")
        self.assertEqual(preview_text(pending, pointer_only=False),
                         ("识别到双指", "正在确认滚动手势，当前仍可指向"))


if __name__ == "__main__":
    unittest.main()
