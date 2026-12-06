"""Train and compare static hand-shape classifiers on frozen HaGRIDv2 splits."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from handmouse.features import default_geometry, hand_features
from handmouse.gestures import is_open_palm, is_v
from handmouse.pose_model import LABELS, PREPROCESS_VERSION, load_model


METHODS = ("rules", "scratch", "frozen", "finetune")
LAYERS = ("encoder.first", "encoder.last", "head")
BATCH_SIZE = 64
BASE_LR = 0.001
TRANSFER_LR = 0.0001
REJECTION_THRESHOLD = 0.70
REJECTION_MARGIN = 0.0
VALIDATION_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)
VALID_STATUS = "valid"
UNEVALUATED = ""
HISTORY_FIELDS = (
    "stage", "method", "seed", "epoch", "train_loss", "train_accuracy",
    "val_loss", "val_accuracy", "val_macro_f1", "selected",
)
LAYER_FIELDS = (
    "method", "seed", "layer", "total_params", "trainable_params", "initialization",
    "learning_rate", "weight_l2_delta", "bias_l2_delta", "parameter_l2_delta",
    "initial_weight_sha256", "final_weight_sha256",
)
METRIC_FIELDS = (
    "method", "seed", "class", "precision", "recall", "f1", "support", "correct",
    "predicted", "manifest_support", "coverage", "valid_accuracy", "end_to_end_accuracy",
)
TIMEZONE = timezone(timedelta(hours=8))


@dataclass
class Dataset:
    manifest: list[dict]
    valid_rows: list[dict]
    x: np.ndarray
    raw: np.ndarray
    y: np.ndarray

    def info(self):
        return {
            "manifest_samples": len(self.manifest), "valid_samples": len(self.x),
            "users_in_manifest": len({row["user_id"] for row in self.manifest}),
            "users_with_valid_samples": len({row["user_id"] for row in self.valid_rows}),
        }


@dataclass
class Fit:
    params: list[np.ndarray]
    history: list[dict]
    best_epoch: int
    val_score: float
    batch_steps: int
    seconds: float


def timestamp():
    return datetime.now(TIMEZONE).isoformat(timespec="seconds")


def file_hash(path):
    with Path(path).open("rb") as file:
        return sha256(file.read()).hexdigest()


def array_hash(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(data, group):
    with (data / f"{group}.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    sample_ids = {row["sample_id"] for row in rows}
    images = {row["image_id"] for row in rows}
    if not rows or len(sample_ids) != len(rows) or len(images) != len(rows):
        raise ValueError(f"{group} must have nonempty, unique sample and image IDs")
    if any(not all(row[key] for key in ("sample_id", "image_id", "user_id")) for row in rows):
        raise ValueError(f"{group} has a missing identity")
    return rows


def check_isolation(manifests):
    users = {}
    images = {}
    counts = []
    for group, rows in manifests.items():
        group_users = {row["user_id"] for row in rows}
        group_images = {row["image_id"] for row in rows}
        for prior, prior_users in users.items():
            shared_users = group_users & prior_users
            shared_images = group_images & images[prior]
            if shared_users or shared_images:
                raise ValueError(f"split overlap {prior}/{group}: {len(shared_users)} people, "
                                 f"{len(shared_images)} images")
            counts.append({"group_a": prior, "group_b": group, "shared_users": 0,
                           "shared_images": 0})
        users[group] = group_users
        images[group] = group_images
    return counts


def read_dataset(data, group, manifest, labels):
    with np.load(data / f"{group}.npz", allow_pickle=False) as cache:
        x = cache["x"].astype(np.float32, copy=False)
        raw = cache["raw"]
        sample_ids = cache["sample_id"].tolist()
    valid_rows = [row for row in manifest if row["landmark_status"] == VALID_STATUS]
    valid_by_id = {row["sample_id"]: row for row in valid_rows}
    if len(sample_ids) != len(valid_rows) or set(sample_ids) != valid_by_id.keys():
        raise ValueError(f"{group} feature cache disagrees with the manifest")
    if x.shape != (len(sample_ids), 42) or raw.shape != (len(sample_ids), 21, 2):
        raise ValueError(f"{group} feature cache has an unexpected shape")
    if raw.dtype.kind != "f" or not (np.isfinite(x).all() and np.isfinite(raw).all()):
        raise ValueError(f"{group} feature cache contains non-finite points")
    if {row["label"] for row in valid_rows} != set(labels):
        raise ValueError(f"{group} must contain valid examples for each class")
    valid_rows = [valid_by_id[sample_id] for sample_id in sample_ids]
    y = np.asarray([labels.index(row["label"]) for row in valid_rows], dtype=np.int64)
    return Dataset(manifest, valid_rows, x, raw, y)


def initial_layer(rng, inputs, outputs):
    weights = rng.standard_normal((inputs, outputs), dtype=np.float32)
    weights *= np.float32(np.sqrt(2.0 / inputs))
    return [weights, np.zeros(outputs, dtype=np.float32)]


def layer_data(params, index):
    return params[2 * index:2 * index + 2]


def forward(x, params):
    w1, b1, w2, b2, w3, b3 = params
    first = np.maximum(x @ w1 + b1, 0.0)
    second = np.maximum(first @ w2 + b2, 0.0)
    logits = second @ w3 + b3
    logits -= logits.max(axis=1, keepdims=True)
    exponentials = np.exp(logits)
    return first, second, exponentials / exponentials.sum(axis=1, keepdims=True)


def log_loss(probabilities, target):
    return float(-np.log(probabilities[np.arange(len(target)), target].clip(1e-30)).mean())


def matrix(y, prediction, classes):
    return np.bincount(classes * y + prediction, minlength=classes ** 2).reshape(classes, classes)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def matrix_stats(cm):
    true_count = cm.sum(axis=1)
    predicted_count = cm.sum(axis=0)
    correct = cm.diagonal()
    precision = divide(correct, predicted_count)
    recall = divide(correct, true_count)
    f1 = divide(2 * correct, true_count + predicted_count)
    return true_count, predicted_count, correct, precision, recall, f1


def permutations(seed, train_size, max_epochs):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 401]))
    return [rng.permutation(train_size).astype("<i8") for _ in range(max_epochs)]


def gradients(x, y, params, learning_rates):
    first, second, errors = forward(x, params)
    errors[np.arange(len(y)), y] -= 1
    errors /= len(y)
    result = {4: second.T @ errors, 5: errors.sum(axis=0)}
    if learning_rates[1]:
        errors = (errors @ params[4].T) * (second > 0)
        result[2] = first.T @ errors
        result[3] = errors.sum(axis=0)
    if learning_rates[0]:
        errors = (errors @ params[2].T) * (first > 0)
        result[0] = x.T @ errors
        result[1] = errors.sum(axis=0)
    return result


def fit(train, validation, initial, learning_rates, ordered_epochs, patience, stage, method, seed):
    started = perf_counter()
    params = [param.copy() for param in initial]
    first_moments = [np.zeros_like(param) for param in params]
    second_moments = [np.zeros_like(param) for param in params]
    best = None
    best_score = -1.0
    best_epoch = 0
    history = []
    step = 0
    for epoch, ordering in enumerate(ordered_epochs, start=1):
        for start in range(0, len(ordering), BATCH_SIZE):
            indices = ordering[start:start + BATCH_SIZE]
            step += 1
            for index, gradient in gradients(
                train.x[indices], train.y[indices], params, learning_rates,
            ).items():
                mean = first_moments[index]
                mean *= 0.9
                mean += 0.1 * gradient
                variance = second_moments[index]
                variance *= 0.999
                variance += 0.001 * gradient ** 2
                mean_hat = mean / (1 - 0.9 ** step)
                variance_hat = variance / (1 - 0.999 ** step)
                params[index] -= learning_rates[index // 2] * mean_hat / (
                    np.sqrt(variance_hat) + 1e-8
                )
        _, _, train_scores = forward(train.x, params)
        _, _, val_scores = forward(validation.x, params)
        val_predictions = val_scores.argmax(axis=1)
        val_f1 = float(matrix_stats(matrix(validation.y, val_predictions, len(params[-1])))[-1].mean())
        if val_f1 > best_score:
            best_score = val_f1
            best_epoch = epoch
            best = [param.copy() for param in params]
        history.append({
            "stage": stage, "method": method, "seed": seed, "epoch": epoch,
            "train_loss": log_loss(train_scores, train.y),
            "train_accuracy": float((train_scores.argmax(axis=1) == train.y).mean()),
            "val_loss": log_loss(val_scores, validation.y),
            "val_accuracy": float((val_predictions == validation.y).mean()),
            "val_macro_f1": val_f1,
        })
        if epoch - best_epoch >= patience:
            break
    for row in history:
        row["selected"] = int(row["epoch"] == best_epoch)
    fit_result = Fit(best, history, best_epoch, best_score, step, perf_counter() - started)
    print(f"{method} seed={seed} best_epoch={best_epoch} epochs={len(history)} "
          f"val_macro_f1={best_score:.8f} batches={step} seconds={fit_result.seconds:.3f}", flush=True)
    return fit_result


def save_model(path, params, labels, *, threshold=REJECTION_THRESHOLD):
    keys = ("w1", "b1", "w2", "b2", "w3", "b3")
    np.savez(
        path, **dict(zip(keys, params, strict=True)), labels=np.asarray(labels),
        preprocess_version=np.asarray(PREPROCESS_VERSION),
        threshold=np.asarray(threshold), margin=np.asarray(REJECTION_MARGIN),
    )


def fit_summary(result):
    return {
        "best_epoch": result.best_epoch, "val_macro_f1": result.val_score,
        "epochs_run": len(result.history), "batch_steps": result.batch_steps,
        "seconds": result.seconds,
    }


def input_hashes(directory, groups):
    return {f"{group}.{extension}": file_hash(directory / f"{group}.{extension}")
            for group in groups for extension in ("csv", "npz")}


def train_source(args):
    manifests = {group: read_manifest(args.data, group) for group in ("source_train", "source_val")}
    audit = check_isolation(manifests)
    labels = tuple(sorted({row["label"] for row in manifests["source_train"]}))
    if len(labels) < 2:
        raise ValueError("source pretraining requires at least two auxiliary labels")
    datasets = {group: read_dataset(args.data, group, rows, labels)
                for group, rows in manifests.items()}
    train = datasets["source_train"]
    validation = datasets["source_val"]
    rng = np.random.default_rng(args.seed)
    initial = initial_layer(rng, 42, 64) + initial_layer(rng, 64, 32)
    initial += initial_layer(rng, 32, len(labels))
    result = fit(train, validation, initial, (BASE_LR,) * 3,
                 permutations(args.seed, len(train.x), args.max_epochs),
                 args.patience, "source", "pretrain", args.seed)
    _, _, probabilities = forward(validation.x, result.params)
    cm = matrix(validation.y, probabilities.argmax(axis=1), len(labels))
    support, predicted, correct, precision, recall, f1 = matrix_stats(cm)
    output = args.out / "encoder.npz"
    save_model(output, result.params, labels)
    write_csv(args.out / "history.csv", HISTORY_FIELDS, result.history)
    write_json(args.out / "source_metrics.json", {
        "run_id": args.run_id, "seed": args.seed, "labels": labels, "architecture": [42, 64, 32, len(labels)],
        "preprocess_version": PREPROCESS_VERSION, "checkpoint_sha256": file_hash(output),
        "inputs": input_hashes(args.data, manifests), "isolation": audit,
        "groups": {group: dataset.info() for group, dataset in datasets.items()},
        "training": {
            "max_epochs": args.max_epochs, "patience": args.patience, "batch_size": BATCH_SIZE,
            "learning_rate": BASE_LR, "optimizer": "Adam", "activation": "ReLU",
            "loss": "unweighted cross-entropy", "selection": "earliest highest validation macro-F1",
        },
        "validation_accuracy": float(correct.sum() / support.sum()),
        "validation_confusion_matrix": cm.tolist(), "selection": fit_summary(result),
        "validation_by_class": {
            label: {
                "support": int(support[index]), "predicted": int(predicted[index]),
                "correct": int(correct[index]), "precision": float(precision[index]),
                "recall": float(recall[index]), "f1": float(f1[index]),
            }
            for index, label in enumerate(labels)
        },
    })


def load_encoder(path, data):
    metadata = json.loads(path.with_name("source_metrics.json").read_text(encoding="utf-8"))
    checkpoint_hash = file_hash(path)
    if metadata["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("source checkpoint does not match its training metadata")
    if metadata["inputs"] != input_hashes(data, ("source_train", "source_val")):
        raise ValueError("source checkpoint was produced with different auxiliary data")
    with np.load(path, allow_pickle=False) as archive:
        if archive["preprocess_version"].item() != PREPROCESS_VERSION:
            raise ValueError("source checkpoint preprocessing differs")
        encoder = [archive[key] for key in ("w1", "b1", "w2", "b2")]
    shapes = ((42, 64), (64,), (64, 32), (32,))
    for param, shape in zip(encoder, shapes, strict=True):
        if param.shape != shape or param.dtype != np.float32 or not np.isfinite(param).all():
            raise ValueError("source encoder contains invalid parameters")
    return encoder, checkpoint_hash


def rules_candidates():
    # Candidate zero reuses the existing deployed geometry thresholds.
    defaults = default_geometry()
    swept = (
        (155, 0.65, 145, 0.42, 0.25, 0.42),
        (145, 0.65, 135, 0.35, 0.20, 0.35),
        (150, 0.70, 140, 0.38, 0.22, 0.38),
        (160, 0.70, 150, 0.45, 0.27, 0.45),
        (150, 0.85, 130, 0.30, 0.15, 0.30),
        (140, 0.55, 130, 0.32, 0.18, 0.30),
    )
    keys = ("finger_angle_deg", "finger_span_scales", "thumb_angle_deg",
            "v_gap_scales", "palm_gap_scales", "pinch_open")
    if tuple(defaults[key] for key in keys) != swept[0]:
        raise ValueError("deployed geometry thresholds changed; review the rule grid")
    return [dict(zip(keys, values, strict=True), min_palm_scale_px=0) for values in swept]


def rule_prediction(x, geometry):
    # The same isotropic scale and translation for all x/y positions preserves
    # angles and distance ratios and satisfies the realtime extractor's range.
    points = x.reshape(21, 2)
    points = (points - points.min(axis=0)) / np.ptp(points, axis=0).max()
    points_3d = [(float(a), float(b), 0.0) for a, b in points]
    hand = hand_features(points_3d, "Right", 1, 1, geometry)
    if hand.extended == (True, False, False, False):
        return LABELS.index("point")
    if is_v(hand, geometry):
        return LABELS.index("v")
    if is_open_palm(hand, geometry):
        return LABELS.index("palm")
    return LABELS.index("other")


def run_rules(dataset, geometry):
    return np.asarray([rule_prediction(x, geometry) for x in dataset.x], dtype=np.int64)


def select_rules(validation, output):
    results = []
    for candidate, geometry in enumerate(rules_candidates()):
        predictions = run_rules(validation, geometry)
        cm = matrix(validation.y, predictions, len(LABELS))
        results.append({"candidate": candidate, "val_macro_f1": float(matrix_stats(cm)[-1].mean()),
                        "val_accuracy": float((predictions == validation.y).mean()), **geometry})
    selected = max(results, key=lambda row: row["val_macro_f1"])
    rows = [dict(row, selected=int(row is selected)) for row in results]
    write_csv(output / "rules_selection.csv", rows[0].keys(), rows)
    return selected


def layer_checks(method, seed, initial, final, learning_rates):
    rows = []
    for index, (name, rate) in enumerate(zip(LAYERS, learning_rates, strict=True)):
        before_w, before_b = layer_data(initial, index)
        after_w, after_b = layer_data(final, index)
        weight_delta = float(np.linalg.norm(after_w.astype(np.float64) - before_w))
        bias_delta = float(np.linalg.norm(after_b.astype(np.float64) - before_b))
        total = before_w.size + before_b.size
        before_hash = array_hash(before_w, before_b)
        after_hash = array_hash(after_w, after_b)
        if not rate and before_hash != after_hash:
            raise ValueError(f"frozen layer changed: {method} {seed} {name}")
        if rate and weight_delta <= 0:
            raise ValueError(f"trainable layer did not change: {method} {seed} {name}")
        rows.append({
            "method": method, "seed": seed, "layer": name, "total_params": total,
            "trainable_params": total if rate else 0,
            "initialization": "source_checkpoint" if method != "scratch" and index < 2 else "random",
            "learning_rate": rate, "weight_l2_delta": weight_delta, "bias_l2_delta": bias_delta,
            "parameter_l2_delta": float(np.hypot(weight_delta, bias_delta)),
            "initial_weight_sha256": before_hash, "final_weight_sha256": after_hash,
        })
    return rows


def select_export_threshold(result, validation, output):
    probabilities = forward(validation.x, result.params)[-1]
    winner = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    classes = len(LABELS)
    rows = []
    for threshold in VALIDATION_THRESHOLDS:
        accepted = confidence >= threshold
        prediction = np.where(accepted, winner, classes)
        cm = matrix(validation.y, prediction, classes + 1)
        f1 = matrix_stats(cm)[-1][:classes]
        rows.append({
            "threshold": threshold, "accepted": int(accepted.sum()),
            "valid_validation_hands": len(accepted), "validation_macro_f1": float(f1.mean()),
        })
    winner_row = max(rows, key=lambda row: row["validation_macro_f1"])
    write_csv(output, (*rows[0], "selected"),
              [{**row, "selected": int(row is winner_row)} for row in rows])
    return winner_row["threshold"]


def export_candidate(path, result, validation, *, threshold=REJECTION_THRESHOLD):
    save_model(path, result.params, LABELS, threshold=threshold)
    model = load_model(path)
    fixed = []
    for class_index in range(len(LABELS)):
        indexes = np.flatnonzero(validation.y == class_index)
        fixed.append(min(indexes, key=lambda i: validation.valid_rows[i]["sample_id"]))
    before = forward(validation.x[fixed], result.params)[-1]
    after = model.predict_proba(validation.x[fixed])
    if not np.array_equal(before.argmax(axis=1), after.argmax(axis=1)):
        raise ValueError("deployment export changed the predicted label")
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)
    rows = []
    probability_fields = [f"{stage}_p_{label}" for stage in ("before", "after") for label in LABELS]
    for index, (p_before, p_after) in enumerate(zip(before, after, strict=True)):
        raw_prediction = model.predict(validation.raw[fixed[index]])
        if raw_prediction.label != LABELS[p_before.argmax()]:
            raise ValueError("raw deployment preprocessing changed the predicted label")
        np.testing.assert_allclose(p_before, raw_prediction.probabilities, rtol=0, atol=1e-6)
        rows.append({
            "sample_id": validation.valid_rows[fixed[index]]["sample_id"],
            "true_label": LABELS[validation.y[fixed[index]]],
            "before_label": LABELS[p_before.argmax()], "after_label": LABELS[p_after.argmax()],
            "raw_pipeline_label": raw_prediction.label,
            "raw_pipeline_max_abs_diff": float(np.abs(p_before - raw_prediction.probabilities).max()),
            "accepted_at_runtime_threshold": int(raw_prediction.accepted),
            "max_abs_probability_diff": float(np.abs(p_before - p_after).max()),
            **dict(zip(probability_fields, map(float, (*p_before, *p_after)), strict=True)),
        })
    write_csv(path.with_name("export_parity.csv"), rows[0].keys(), rows)


def score_test(test, evaluations):
    metrics = []
    confusions = []
    predictions = []
    manifest_support = np.asarray([sum(row["label"] == label for row in test.manifest)
                                   for label in LABELS])
    for method, seed, predicted, probabilities in evaluations:
        fields = {"method": method, "seed": seed}
        cm = matrix(test.y, predicted, len(LABELS))
        support, predicted_count, correct, precision, recall, f1 = matrix_stats(cm)
        for index, label in enumerate((*LABELS, "macro")):
            macro = label == "macro"
            num_valid = int(support.sum() if macro else support[index])
            num_manifest = int(manifest_support.sum() if macro else manifest_support[index])
            num_correct = int(correct.sum() if macro else correct[index])
            metrics.append({
                **fields, "class": label, "precision": float(precision.mean() if macro else precision[index]),
                "recall": float(recall.mean() if macro else recall[index]),
                "f1": float(f1.mean() if macro else f1[index]),
                "support": num_valid, "correct": num_correct,
                "predicted": int(predicted_count.sum() if macro else predicted_count[index]),
                "manifest_support": num_manifest, "coverage": num_valid / num_manifest,
                "valid_accuracy": num_correct / num_valid,
                "end_to_end_accuracy": num_correct / num_manifest,
            })
        confusions.extend({
            **fields, "true_label": true, "predicted_label": guess, "count": int(cm[i, j]),
        } for i, true in enumerate(LABELS) for j, guess in enumerate(LABELS))
        by_id = {row["sample_id"]: index for index, row in enumerate(test.valid_rows)}
        for row in test.manifest:
            index = by_id.get(row["sample_id"])
            scores = [UNEVALUATED] * len(LABELS) if index is None or probabilities is None else probabilities[index]
            predictions.append({
                **fields, **{key: row[key] for key in (
                    "sample_id", "user_id", "image_id", "hand_index", "raw_label", "landmark_status",
                )},
                "true_label": row["label"],
                "predicted_label": UNEVALUATED if index is None else LABELS[predicted[index]],
                **dict(zip((f"p_{label}" for label in LABELS), scores, strict=True)),
            })
        print(f"test {method} seed={seed or 'deterministic'} macro_f1={f1.mean():.8f} "
              f"correct={correct.sum()}/{len(test.x)} end_to_end={correct.sum()}/{len(test.manifest)}",
              flush=True)
    return metrics, confusions, predictions


def train_target(args):
    prior = ("source_train", "source_val", "target_train", "target_val")
    manifests = {group: read_manifest(args.data, group) for group in prior}
    check_isolation(manifests)
    source_labels = {row["raw_label"] for group in prior[:2] for row in manifests[group]}
    target_labels = {row["raw_label"] for group in prior[2:] for row in manifests[group]}
    if source_labels & target_labels:
        raise ValueError("source and target share raw labels")
    train = read_dataset(args.data, "target_train", manifests["target_train"], LABELS)
    validation = read_dataset(args.data, "target_val", manifests["target_val"], LABELS)
    encoder, source_sha256 = load_encoder(args.source_checkpoint, args.data)
    rule_settings = select_rules(validation, args.out)
    methods = {
        "scratch": (BASE_LR, BASE_LR, BASE_LR),
        "frozen": (0.0, 0.0, BASE_LR),
        "finetune": (0.0, TRANSFER_LR, BASE_LR),
    }
    targets = {}
    layers = []
    history = []
    checks = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        head = initial_layer(rng, 32, len(LABELS))
        scratch = initial_layer(rng, 42, 64) + initial_layer(rng, 64, 32)
        ordered_epochs = permutations(seed, len(train.x), args.max_epochs)
        heads = {"seed": seed, "batch_permutations_sha256": array_hash(*ordered_epochs)}
        for method, learning_rates in methods.items():
            initial = (scratch if method == "scratch" else encoder) + head
            heads[f"{method}_head_sha256"] = array_hash(*layer_data(initial, 2))
            result = fit(train, validation, initial, learning_rates, ordered_epochs,
                         args.patience, "target", method, seed)
            path = args.out / f"{method}_{seed}.npz"
            save_model(path, result.params, LABELS)
            targets[(method, seed)] = (path, result)
            layers.extend(layer_checks(method, seed, initial, result.params, learning_rates))
            history.extend(result.history)
        if len({heads[f"{method}_head_sha256"] for method in methods}) != 1:
            raise ValueError(f"head initializations differ at seed {seed}")
        checks.append(heads)

    selected_model = args.out / "model.npz"
    export_result = targets[("finetune", 42)][1]
    threshold = REJECTION_THRESHOLD
    if args.select_rejection:
        threshold = select_export_threshold(export_result, validation, args.out / "rejection_selection.csv")
    export_candidate(selected_model, export_result, validation, threshold=threshold)
    write_csv(args.out / "history.csv", HISTORY_FIELDS, history)
    write_csv(args.out / "layer_changes.csv", LAYER_FIELDS, layers)
    write_csv(args.out / "heads.csv", checks[0].keys(), checks)

    lock = args.out / "selection_lock.json"
    write_json(lock, {
        "run_id": args.run_id, "locked_at": timestamp(), "labels": LABELS,
        "selection": "strictly larger validation macro-F1; first candidate or epoch wins ties",
        "validation_rule_candidate": rule_settings, "training_seeds": args.seeds,
        "max_epochs": args.max_epochs, "patience": args.patience, "batch_size": BATCH_SIZE,
        "adam": {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8},
        "learning_rates": methods,
        "source_checkpoint_sha256": source_sha256, "development_inputs": input_hashes(args.data, prior),
        "trained_targets": [
            {"method": method, "seed": seed, "checkpoint": path.name, "sha256": file_hash(path),
             **fit_summary(result)}
            for (method, seed), (path, result) in targets.items()
        ],
        "export": {"method": "finetune", "seed": 42, "checkpoint": selected_model.name,
                   "sha256": file_hash(selected_model), "parity_split": "target_val",
                   "threshold": threshold, "margin": REJECTION_MARGIN,
                   "threshold_selection": "target_val macro-F1 with rejection" if args.select_rejection
                   else "fixed runtime default"},
    })
    print(f"locked validation decisions sha256={file_hash(lock)}; opening target test now", flush=True)

    manifests["target_test"] = read_manifest(args.data, "target_test")
    isolation = check_isolation(manifests)
    if source_labels & {row["raw_label"] for row in manifests["target_test"]}:
        raise ValueError("source and test share raw labels")
    test = read_dataset(args.data, "target_test", manifests["target_test"], LABELS)
    evaluations = [("rules", "", run_rules(test, rule_settings), None)]
    for (method, seed), (_, result) in targets.items():
        probabilities = forward(test.x, result.params)[-1]
        evaluations.append((method, seed, probabilities.argmax(axis=1), probabilities))
    metrics, confusion, predictions = score_test(test, evaluations)
    write_csv(args.out / "metrics.csv", METRIC_FIELDS, metrics)
    write_csv(args.out / "confusion.csv", confusion[0].keys(), confusion)
    write_csv(args.out / "predictions.csv", predictions[0].keys(), predictions)
    write_json(args.out / "group_counts.json", {
        "run_id": args.run_id, "selection_lock_sha256": file_hash(lock),
        "test_inputs": input_hashes(args.data, ("target_test",)), "isolation": isolation,
        "groups": {name: dataset.info() for name, dataset in (
            ("target_train", train), ("target_val", validation), ("target_test", test),
        )},
    })


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--methods", required=True, nargs="+", choices=("pretrain", *METHODS))
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--select-rejection", action="store_true",
                        help="select the deployment rejection threshold on target validation")
    parser.add_argument("--seed", type=int, default=42, help="auxiliary pretraining seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="target seeds")
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.max_epochs <= 40 or not 1 <= args.patience <= 5:
        parser.error("require 1 <= --max-epochs <= 40 and 1 <= --patience <= 5")
    if args.methods == ["pretrain"]:
        return args
    if tuple(args.methods) != METHODS or not args.source_checkpoint:
        parser.error("target evaluation requires --methods rules scratch frozen finetune and --source-checkpoint")
    if len(set(args.seeds)) != len(args.seeds) or 42 not in args.seeds:
        parser.error("target seeds must be unique and include primary seed 42")
    return args


def main():
    args = parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError(f"output directory is not empty: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    environment = {
        "run_id": args.run_id, "started_at": timestamp(), "python": sys.version,
        "numpy": np.__version__, "platform": platform.platform(),
        "openblas_num_threads": os.environ["OPENBLAS_NUM_THREADS"],
        "source_sha256": file_hash(Path(__file__)),
        "arguments": sys.argv[1:],
    }
    print(f"run_id={args.run_id} python={platform.python_version()} numpy={np.__version__}", flush=True)
    write_json(args.out / "runtime.json", environment)
    status = "failed"
    try:
        if args.methods == ["pretrain"]:
            train_source(args)
        else:
            train_target(args)
        status = "complete"
    finally:
        environment.update(finished_at=timestamp(), seconds=perf_counter() - started, status=status)
        write_json(args.out / "runtime.json", environment)


if __name__ == "__main__":
    main()
