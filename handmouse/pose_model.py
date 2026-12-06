"""Shared S4 landmark preprocessing and a portable NumPy classifier."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from handmouse.features import hand_features


LABELS = ("point", "v", "palm", "other")
PALM_LABELS = ("other", "palm", "fist", "thumb")
PREPROCESS_VERSION = "wrist-mcp-axis-v1"
_PARAMETER_SHAPES = {
    "w1": (42, 64), "b1": (64,), "w2": (64, 32), "b2": (32,), "w3": (32, 4), "b3": (4,),
}


def normalize_landmarks(points, *, image_size=None):
    """Canonicalize normalized image xy into wrist-centered (21, 2) float32 points.

    Image-size metadata is validated when supplied. Both HaGRIDv2 and live xy
    retain the dimensionless x/width, y/height convention because the source
    annotations do not provide the frame aspect ratio.
    """
    if image_size is not None:
        size = np.asarray(image_size, dtype=np.float64)
        if size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any():
            raise ValueError("image_size must contain finite positive width and height")
    raw = np.asarray(points, dtype=np.float64)
    if raw.shape not in ((21, 2), (21, 3)) or not np.isfinite(raw[:, :2]).all():
        raise ValueError("expected 21 finite image xy landmarks")
    centered = raw[:, :2] - raw[0, :2]
    axis = centered[9]
    across_palm = centered[5] - centered[17]
    axis_length = np.linalg.norm(axis)
    scale = (axis_length + np.linalg.norm(across_palm)) / 2
    if not np.isfinite(scale) or min(axis_length, scale) <= 1e-7:
        raise ValueError("degenerate palm axis or scale")
    along = axis / axis_length
    lateral = np.array((along[1], -along[0]))
    orientation = across_palm @ lateral
    if abs(orientation) <= 1e-5 * scale:
        raise ValueError("ambiguous lateral palm orientation")
    if orientation < 0:
        lateral *= -1
    normalized = np.asarray(centered @ np.column_stack((lateral, along)) / scale, dtype=np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("landmark normalization produced nonfinite coordinates")
    return normalized


@dataclass(frozen=True, slots=True)
class PosePrediction:
    label: str
    confidence: float
    probabilities: tuple[float, ...]
    accepted: bool


@dataclass(frozen=True, slots=True)
class PoseModel:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    threshold: float
    margin: float
    labels: tuple[str, ...] = LABELS

    def predict_proba(self, normalized_landmarks):
        pose = np.asarray(normalized_landmarks, dtype=np.float32)
        if pose.shape[-2:] == (21, 2):
            pose = pose.reshape((*pose.shape[:-2], 42))
        if pose.ndim not in (1, 2) or pose.shape[-1] != 42 or not np.isfinite(pose).all():
            raise ValueError("expected finite normalized (21, 2) landmarks or flattened features")
        hidden1 = np.maximum(pose @ self.w1 + self.b1, 0)
        hidden2 = np.maximum(hidden1 @ self.w2 + self.b2, 0)
        logits = hidden2 @ self.w3 + self.b3
        if not np.isfinite(logits).all():
            raise ValueError("model produced nonfinite logits")
        scores = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return scores / scores.sum(axis=-1, keepdims=True)

    def predict(self, points, *, image_size=None):
        scores = self.predict_proba(normalize_landmarks(points, image_size=image_size))
        winner = int(scores.argmax())
        confidence = float(scores[winner])
        runner_up = float(np.partition(scores, -2)[-2])
        return PosePrediction(self.labels[winner], confidence, tuple(map(float, scores)),
                              confidence >= self.threshold and confidence - runner_up >= self.margin)


def load_model(path: Path, *, labels=LABELS) -> PoseModel:
    """Read a NumPy export with explicit label, shape, dtype and version checks."""
    with np.load(path, allow_pickle=False) as export:
        required = set(_PARAMETER_SHAPES) | {"labels", "preprocess_version", "threshold", "margin"}
        missing = required.difference(export.files)
        if missing:
            raise ValueError(f"pose export is missing {', '.join(sorted(missing))}")
        if export["labels"].shape != (len(labels),) or tuple(export["labels"]) != labels:
            raise ValueError(f"pose export must use label order {labels}")
        if export["preprocess_version"].item() != PREPROCESS_VERSION:
            raise ValueError("pose export uses a different landmark preprocessing version")
        weights = {name: export[name] for name in _PARAMETER_SHAPES}
        for name, value in weights.items():
            if (value.dtype != np.float32 or value.shape != _PARAMETER_SHAPES[name]
                    or not np.isfinite(value).all()):
                raise ValueError(f"invalid pose export parameter {name}")
            value.setflags(write=False)
        threshold = float(export["threshold"].item())
        margin = float(export["margin"].item())
        if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
            raise ValueError("pose confidence threshold and margin must be within [0, 1]")
    return PoseModel(**weights, threshold=threshold, margin=margin, labels=labels)


def classified_hand(landmarks, handedness, width, height, geometry, model=None):
    """Keep geometric tracking features and attach an optional static prediction."""
    hand = hand_features(landmarks, handedness, width, height, geometry)
    if hand is None or model is None:
        return hand, None
    try:
        prediction = model.predict(landmarks, image_size=(width, height))
    except ValueError:
        return replace(hand, mode_label="rejected"), None
    label = prediction.label if prediction.accepted else "rejected"
    return replace(hand, mode_label=label), prediction
