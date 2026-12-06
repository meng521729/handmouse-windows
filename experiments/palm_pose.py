"""Train the four-label S5 palm classifier from the frozen S4 person splits."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.static import (Dataset, HISTORY_FIELDS, check_isolation, file_hash, fit, fit_summary,
                                forward, initial_layer, input_hashes, read_manifest, timestamp, write_csv, write_json)
from handmouse.features import default_geometry, hand_features
from handmouse.palm_gestures import grip_pose, wide_palm
from handmouse.pose_model import PALM_LABELS, PREPROCESS_VERSION, load_model


POSITIVE = {"palm": "palm", "fist": "fist", "like": "thumb"}
PARAMETERS = ("w1", "b1", "w2", "b2", "w3", "b3")
NEGATIVES = {"four", "three", "ok", "little_finger", "two_up"}
SEED = 42


def dataset(root, manifests, groups):
    features, raw, rows, whole = [], [], [], []
    for group in groups:
        manifest = {row["sample_id"]: row for row in manifests[group]
                    if group.startswith("target") or row["raw_label"] in NEGATIVES}
        whole.extend(manifest.values())
        with np.load(root / f"{group}.npz", allow_pickle=False) as cached:
            for ident, encoded, points in zip(cached["sample_id"], cached["x"], cached["raw"], strict=True):
                if ident in manifest:
                    rows.append(manifest[ident])
                    features.append(encoded)
                    raw.append(points)
    y = np.array([PALM_LABELS.index(POSITIVE.get(row["raw_label"], "other")) for row in rows])
    return Dataset(whole, rows, np.asarray(features, dtype=np.float32), np.asarray(raw), y)


def balanced_orders(y, epochs):
    rng = np.random.default_rng(SEED)
    by_class = [np.flatnonzero(y == label) for label in range(len(PALM_LABELS))]
    count = max(map(len, by_class))
    for _ in range(epochs):
        indices = np.concatenate([rng.choice(group, size=count, replace=len(group) < count) for group in by_class])
        yield rng.permutation(indices)


def predict(scores, confidence, margin):
    winners = scores.argmax(axis=1)
    top = scores[np.arange(len(scores)), winners]
    runner_up = np.partition(scores, -2, axis=1)[:, -2]
    return np.where((top >= confidence) & (top-runner_up >= margin), winners, len(PALM_LABELS))


def metrics(truth, predicted):
    rejection = len(PALM_LABELS)
    matrix = np.bincount((rejection+1)*truth + predicted,
                         minlength=rejection*(rejection+1)).reshape(rejection, rejection+1)
    counts = []
    for i, label in enumerate(PALM_LABELS):
        support, called, true = int(matrix[i].sum()), int(matrix[:, i].sum()), int(matrix[i, i])
        counts.append(dict(label=label, support=support, predicted=called, correct=true,
                           precision=true/called if called else 0., recall=true/support, f1=2*true/(support+called)))
    passed = all(r["precision"] >= .90 and r["recall"] >= .80 for r in counts[1:]) and not matrix[3, 2]
    return dict(labels=(*PALM_LABELS, "rejected"), confusion=matrix.tolist(), classes=counts,
                macro_f1=float(np.mean([r["f1"] for r in counts])), passed=bool(passed))


def action_candidates(raw, predictions=None, *, height=640):
    geometry = default_geometry()
    result = []
    labels = (*PALM_LABELS, "rejected")
    for i, points in enumerate(raw):
        hand = hand_features(np.column_stack((points, np.zeros(21))), "Right", 640, height, geometry)
        label = labels[predictions[i]] if predictions is not None else None
        if hand and label is not None:
            hand = replace(hand, palm_label=label)
        pose = "palm" if hand and wide_palm(hand) else grip_pose(hand, geometry) if hand else None
        if pose not in PALM_LABELS:
            pose = "rejected" if label == "rejected" or hand is None else "other"
        result.append(labels.index(pose))
    return np.array(result)


def run(data, base_path, out):
    out.mkdir(parents=True)
    groups = ("target_train", "target_val", "source_train", "source_val")
    manifests = {group: read_manifest(data, group) for group in groups}
    check_isolation(manifests)
    train = dataset(data, manifests, ("target_train", "source_train"))
    val = dataset(data, manifests, ("target_val", "source_val"))
    rng = np.random.default_rng(SEED)
    head = initial_layer(rng, 32, len(PALM_LABELS))
    s4 = load_model(base_path)
    initial = {
        "scratch": (*initial_layer(rng, 42, 64), *initial_layer(rng, 64, 32), *head),
        "warm_start_s4": (*(getattr(s4, key) for key in PARAMETERS[:4]), *head),
    }
    orders = list(balanced_orders(train.y, 70))
    fits = {name: fit(train, val, params, (.001, .001, .001), orders, 12, "S5", name, SEED)
            for name, params in initial.items()}
    candidates = []
    for name, result in fits.items():
        scores = forward(val.x, result.params)[2]
        for threshold in (.50, .60, .70, .80, .90, .95):
            for margin in (.0, .12, .25):
                score = metrics(val.y, predict(scores, threshold, margin))
                candidates.append(dict(method=name, threshold=threshold, margin=margin, **score))
    best = max(candidates, key=lambda row: (row["passed"], row["macro_f1"], row["threshold"], row["margin"]))
    params = fits[best["method"]].params
    weights = out / "palm_gestures.npz"
    np.savez(weights, **dict(zip(PARAMETERS, params, strict=True)), labels=np.array(PALM_LABELS),
             preprocess_version=PREPROCESS_VERSION, threshold=best["threshold"], margin=best["margin"])
    write_json(out / "selection_lock.json", dict(locked_at=timestamp(), seed=SEED, selection=best,
               fits={name: fit_summary(result) for name, result in fits.items()}, training=train.info(),
               validation=val.info(), splits=input_hashes(data, groups), model_sha256=file_hash(weights),
               initial_s4_sha256=file_hash(base_path), validation_candidates=candidates))
    write_csv(out / "training.csv", HISTORY_FIELDS, (r for result in fits.values() for r in result.history))

    manifests["target_test"] = read_manifest(data, "target_test")
    check_isolation(manifests)
    test = dataset(data, manifests, ("target_test",))
    model = load_model(weights, labels=PALM_LABELS)
    scores = model.predict_proba(test.x)
    predictions = predict(scores, model.threshold, model.margin)
    geometry = action_candidates(test.raw)
    report = dict(test=test.info(), data_sha256=input_hashes(data, ("target_test",)),
                  raw_classes=Counter(row["raw_label"] for row in test.valid_rows),
                  model=metrics(test.y, predictions), geometry=metrics(test.y, geometry),
                  geometry_4_3=metrics(test.y, action_candidates(test.raw, height=480)),
                  model_action_candidates={f"640x{height}": metrics(test.y, action_candidates(test.raw, predictions, height=height))
                                           for height in (640, 480)})
    for raw in test.raw[:100]:
        model.predict(raw)
    elapsed = []
    for raw in np.concatenate([test.raw]*4):
        start = perf_counter_ns()
        model.predict(raw)
        elapsed.append((perf_counter_ns()-start)/1e6)
    report["pose_inference_ms"] = dict(n=len(elapsed), p50=float(np.median(elapsed)), p95=float(np.quantile(elapsed, .95)))
    write_json(out / "test.json", report)
    labels = (*PALM_LABELS, "rejected")
    columns = ("sample_id", "source_label", "truth", "model", "geometry", *PALM_LABELS)
    predictions_rows = (dict(zip(columns, (row["sample_id"], row["raw_label"], labels[truth],
                         labels[detected], labels[baseline], *map(float, probs)), strict=True))
                        for row, truth, detected, baseline, probs in
                        zip(test.valid_rows, test.y, predictions, geometry, scores, strict=True))
    write_csv(out / "predictions.csv", columns, predictions_rows)
    passed = report["model"]["passed"] and all(r["passed"] for r in report["model_action_candidates"].values())
    print(f"Selected {best['method']} threshold={model.threshold} margin={model.margin}. "
          f"Test macro-F1={report['model']['macro_f1']:.4f} model and candidate gates passed={passed}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--s4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(args.data, args.s4, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
