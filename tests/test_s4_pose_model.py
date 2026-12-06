from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from handmouse.features import HandFeatures, default_geometry
from handmouse.gestures import mode_candidates
from handmouse.pose_model import LABELS, PREPROCESS_VERSION, load_model, normalize_landmarks


def pose():
    raw = np.linspace(0.25, 0.75, 42).reshape(21, 2)
    raw[0], raw[5], raw[9], raw[17] = (0.50, 0.6), (0.35, 0.4), (0.48, 0.35), (0.60, 0.47)
    return raw


def fixture_export(path, bias=(0, 0, 0, 0)):
    np.savez(path, w1=np.zeros((42, 64), dtype=np.float32), b1=np.zeros(64, dtype=np.float32),
             w2=np.zeros((64, 32), dtype=np.float32), b2=np.zeros(32, dtype=np.float32),
             w3=np.zeros((32, 4), dtype=np.float32), b3=np.array(bias, dtype=np.float32),
             labels=LABELS, preprocess_version=PREPROCESS_VERSION, threshold=0.70, margin=0.0)


class PoseModelTests(unittest.TestCase):
    def test_normalization_preserves_pose_under_similarity_and_reflection(self):
        raw = pose()
        normalized = normalize_landmarks(raw)
        transform = np.array(((0, -1), (-1, 0)))
        mirrored = 0.5 * (raw @ transform) + (0.7, 0.65)
        np.testing.assert_allclose(normalize_landmarks(mirrored, image_size=(640, 480)), normalized, atol=1e-6)
        np.testing.assert_array_equal(normalized[0], (0, 0))
        self.assertAlmostEqual(normalized[9, 0], 0)
        self.assertGreater(normalized[9, 1], 0)
        self.assertGreater(normalized[5, 0], normalized[17, 0])
        with self.assertRaises(ValueError):
            normalize_landmarks(np.zeros((21, 2)))

    def test_export_load_and_confidence_rejection(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            fixture_export(path)
            model = load_model(path)
            rejected = model.predict(pose())
            self.assertFalse(rejected.accepted)
            self.assertEqual(rejected.probabilities, (0.25,) * 4)
            fixture_export(path, (0, 1000, 0, 0))
            model = load_model(path)
            accepted = model.predict(pose())
            self.assertEqual(accepted.label, "v")
            self.assertTrue(accepted.accepted)
            np.testing.assert_array_equal(model.predict_proba(np.stack([normalize_landmarks(pose())] * 2)),
                                          [[0, 1, 0, 0], [0, 1, 0, 0]])
            np.savez(path, labels=LABELS)
            with self.assertRaises(ValueError):
                load_model(path)

    def test_pose_override_keeps_pinch_gating_and_rejection(self):
        geometry = default_geometry()
        hand = HandFeatures("Right", (0, 0), 1, (0, 0), {8: 1, 12: 1, 16: 1, 20: 1},
                            (True, True, False, False), 1, (0, 0), 1, False)
        self.assertEqual(mode_candidates(hand, geometry), (True, False))
        self.assertEqual(mode_candidates(replace(hand, mode_label="rejected"), geometry), (False, False))
        self.assertEqual(mode_candidates(replace(hand, mode_label="palm"), geometry), (False, True))
        pinched = replace(hand, mode_label="palm", thumb_distances={8: 0.1, 12: 1, 16: 1, 20: 1})
        self.assertEqual(mode_candidates(pinched, geometry), (False, False))
