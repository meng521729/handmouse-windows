"""Candidate pointer checks with synthetic capture times and landmark geometry."""

from dataclasses import replace
from math import expm1, tau
import unittest

from handmouse.events import Button, Kind
from handmouse.features import hand_features
from handmouse.fsm import DirectFSM, FSMSettings
from handmouse.pointer_filter import AdaptivePointer, AdaptiveSettings, PalmPointer, PalmSettings
from test_fsm import CALIBRATION, CONFIG, HEIGHT, Replay, WIDTH, skeleton, timestamp


class AdaptivePointerTest(unittest.TestCase):
    def test_isolated_spike_keeps_rest_cutoff_and_shared_axis_weight(self):
        settings = AdaptiveSettings()
        pointer = AdaptivePointer(settings)
        origin = (40.25, 72.5)
        pointer.update(origin, timestamp(0))
        spike = pointer.update((290.25, -52.5), timestamp(60))
        weight = -expm1(-tau * settings.min_cutoff_hz * 0.060)
        self.assertAlmostEqual(spike[0], origin[0] + 250 * weight)
        self.assertAlmostEqual(spike[1], origin[1] - 125 * weight)
        self.assertEqual(pointer.cutoff_hz, settings.min_cutoff_hz)
        pointer.update(origin, timestamp(123))
        self.assertEqual(pointer.speed_px_s, 0)

        # Unequal capture intervals still corroborate two forward velocities.
        pointer.update((50.25, 82.5), timestamp(187))
        self.assertEqual(pointer.cutoff_hz, settings.min_cutoff_hz)
        pointer.update((75.25, 107.5), timestamp(243))
        self.assertGreater(pointer.cutoff_hz, settings.min_cutoff_hz)
        self.assertLessEqual(pointer.cutoff_hz, settings.max_cutoff_hz)

    def test_brief_missing_observation_rebases_held_follow_and_long_gap_releases(self):
        replay = Replay(self, pointer_filter="adaptive", map_pointer_float=CALIBRATION.map_pointer_float)
        replay.prepare()
        self.assertAlmostEqual(replay.fsm.filtered_point[0], 218 / 640 * 2559)
        replay.frame(240, skeleton("left"))
        replay.frame(300, skeleton("left"))
        replay.frame(358, skeleton("left", dx=12))
        replay.frame(420, skeleton("left", dx=24))
        self.assertGreater(replay.fsm.filter_speed_px_s, 0)
        displayed = replay.fsm.pointer

        self.assertEqual(replay.frame(481), ())
        self.assertIsNone(replay.fsm.filtered_point)
        self.assertFalse(replay.fsm.filter_updated)
        self.assertEqual(replay.safety.held, (Button.L,))
        self.assertEqual(replay.frame(542, skeleton("left", dx=42)), ())
        self.assertEqual(replay.fsm.pointer, displayed)
        self.assertEqual(replay.fsm.filtered_point, displayed)
        self.assertEqual(replay.fsm.filter_speed_px_s, 0)
        replay.frame(601, skeleton("left", dx=68))
        self.assertGreater(replay.fsm.pointer[0], displayed[0])
        replay.frame(665, skeleton(dx=68))
        replay.frame(726, skeleton(dx=68))

        replay.frame(790, skeleton("left"))
        replay.frame(850, skeleton("left"))
        self.assertEqual(replay.tick(1029), ())
        self.assertIsNone(replay.fsm.filter_speed_px_s)
        replay.tick(1030)
        self.assertEqual(replay.edges(), [
            (300, Kind.DOWN, Button.L), (726, Kind.UP, Button.L),
            (850, Kind.DOWN, Button.L), (1030, Kind.UP, Button.L),
        ])
        self.assertEqual(replay.safety.held, ())


class PalmPointerTest(unittest.TestCase):
    def test_translation_and_local_offset_use_separate_capture_time_weights(self):
        calibration = replace(CALIBRATION, mirror=True)
        hand = hand_features(skeleton()["landmarks"], "Right", WIDTH, HEIGHT)
        pointer = PalmPointer(PalmSettings(), calibration)
        start = pointer.update(hand, timestamp(0))
        translation, relative = 5.5, 2.25
        moved = replace(hand, palm=(hand.palm[0] + translation, hand.palm[1]),
                        pointer=(hand.pointer[0] + (translation + relative) / WIDTH, hand.pointer[1]))
        first = pointer.update(moved, timestamp(31))
        self.assertEqual(pointer.update(hand, timestamp(31)), first)
        result = pointer.update(moved, timestamp(93))
        camera_change = -translation * expm1(-93 / 110) - relative * expm1(-93 / 220)
        self.assertAlmostEqual(result[0], start[0] - camera_change / WIDTH * 2559)
        self.assertAlmostEqual(result[1], start[1])

    def test_reanchor_keeps_the_previous_screen_position_under_mirror(self):
        calibration = replace(CALIBRATION, mirror=True, bounds=(0.2, 0.3, 0.8, 0.7))
        hand = hand_features(skeleton()["landmarks"], "Right", WIDTH, HEIGHT)
        pointer = PalmPointer(PalmSettings(), calibration)
        raw_position = pointer.update(hand, timestamp(0))
        last_position = (1000, 600)
        pointer.reanchor(last_position, timestamp(75))
        restart = pointer.update(hand, timestamp(75))
        for actual, expected in zip(restart, last_position):
            self.assertAlmostEqual(actual, expected)
        next_position = pointer.update(hand, timestamp(100))
        for actual, old, raw in zip(next_position, last_position, raw_position):
            self.assertAlmostEqual(actual, old - expm1(-25 / 220) * (raw - old))

    def test_sustained_local_motion_leaves_zone_even_when_all_steps_are_smaller(self):
        cal = CALIBRATION
        settings = FSMSettings.from_config(CONFIG)
        fsm = DirectFSM(replace(settings, palm=PalmSettings(dead_zone_px=3)), "Right",
                        cal.map_pointer, clamp_pointer=cal.clamp_pointer,
                        pointer_filter="palm", palm_calibration=cal)
        hand = hand_features(skeleton()["landmarks"], "Right", WIDTH, HEIGHT)
        fsm.arm(timestamp(0))
        for index in range(4):
            fsm.step(index, timestamp(index * 60), (hand,))
        start = fsm.pointer
        emitted = []
        for px in range(1, 17):
            tip = hand.pointer[0] + px / (cal.screen.width - 1), hand.pointer[1]
            actions = fsm.step(px + 3, timestamp((px + 3) * 60), (replace(hand, pointer=tip),))
            emitted.extend(action.x - start[0] for action in actions)
        self.assertEqual(emitted, [4, 8, 12])


if __name__ == "__main__":
    unittest.main()
