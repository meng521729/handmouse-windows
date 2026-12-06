"""Adapt the public HaGRID 384p image archive to the S4 trainer."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import zipfile

import cv2
import mediapipe
import numpy as np

from handmouse.pose_model import PREPROCESS_VERSION, normalize_landmarks
from handmouse.vision import DEFAULT_MODEL_PATH, HandTracker, draw_landmarks, write_image
from tools.prepare_hagrid import (
    TARGET, Sample, assert_isolation, keyed_rank, make_quota, person_partition,
    select, unique_keys, write_dicts, write_outputs,
)

REVISION = "40b00da827c57b98efb5bc73f5abf49307c713d4"
ZIP_HASH = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
MODEL_HASH = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
SOURCE = ("four", "three", "ok", "call", "dislike", "two_up")
PRIMARY = (*SOURCE, *(label for label in TARGET if label != "no_gesture"))
GROUPS = (
    ("source_train", 3, 350, 24), ("source_val", 1, 90, 8),
    ("target_train", 4, 360, 24), ("target_val", 1, 120, 12),
    ("target_test", 1, 150, 12),
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def valid_box(box):
    if not isinstance(box, list) or len(box) != 4:
        return False
    if not all(isinstance(value, (float, int)) and np.isfinite(value) for value in box):
        return False
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 1.000001 and y + h <= 1.000001


def scan(archive):
    images, annotations = defaultdict(list), {}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            images[path.stem].append(name)
        if path.suffix == ".json" and path.parent.name == "ann_train_val" and path.stem in PRIMARY:
            if path.stem in annotations:
                raise ValueError(f"duplicate annotation member for {path.stem}")
            annotations[path.stem] = name
    if annotations.keys() != set(PRIMARY):
        raise ValueError(f"missing source or target annotation members: {set(PRIMARY) - annotations.keys()}")
    members, candidates, archive_counts = {}, [], {}
    for primary in PRIMARY:
        annotation = annotations[primary]
        content = archive.read(annotation)
        rows = json.loads(content, object_pairs_hook=unique_keys)
        counts = Counter()
        eligible_people = defaultdict(set)
        for image_id, row in rows.items():
            paths = images.get(image_id, ())
            if not paths:
                counts["annotation_without_image_in_subset"] += 1
                continue
            if len(paths) != 1 or PurePosixPath(paths[0]).parent.name != f"train_val_{primary}":
                counts["duplicate_or_mismatched_image_member"] += 1
                continue
            counts["image_uuid_joined"] += 1
            user = row.get("user_id")
            if not isinstance(user, str) or not user.strip():
                counts["missing_user_id"] += 1
                continue
            labels, boxes = row.get("labels"), row.get("bboxes")
            if (not isinstance(labels, list) or not isinstance(boxes, list)
                    or not 1 <= len(labels) == len(boxes) <= 2
                    or any(not valid_box(box) for box in boxes)):
                counts["invalid_hand_labels_or_boxes"] += 1
                continue
            if [label for label in labels if label != "no_gesture"] != [primary]:
                counts["ambiguous_primary_label"] += 1
                continue
            members[image_id] = (paths[0], tuple(map(tuple, boxes)), tuple(labels))
            counts[f"eligible_images_with_{len(boxes)}_boxes"] += 1
            for hand, (label, box) in enumerate(zip(labels, boxes, strict=True)):
                if label == "no_gesture" and primary in SOURCE:
                    counts["source_side_hand_out_of_scope"] += 1
                    continue
                counts[f"eligible_hands_{label}"] += 1
                eligible_people[label].add(user)
                candidates.append(Sample(image_id, hand, user, label, "train_val", annotation,
                                         tuple(box), "pending", None, None))
        archive_counts[primary] = {
            "annotation_file": annotation, "annotation_sha256": sha256(content).hexdigest(),
            "annotation_rows": len(rows), "counts": dict(counts),
            "eligible_people_by_label": {label: len(users) for label, users in eligible_people.items()},
            "image_without_annotation": sum(
                image_id not in rows for image_id, paths in images.items()
                if len(paths) == 1 and PurePosixPath(paths[0]).parent.name == f"train_val_{primary}"
            ),
        }
    return members, candidates, archive_counts


def choose(candidates, seed, pilot):
    pools = defaultdict(list)
    seen = set()
    for sample in candidates:
        if sample.sample_id in seen:
            raise ValueError(f"duplicate annotation after join: {sample.sample_id}")
        seen.add(sample.sample_id)
        if (person_partition(seed, "hagrid384-pilot", sample.user_id) < 2) != pilot:
            continue
        bucket = person_partition(seed, "hagrid384-five-groups", sample.user_id)
        for group, buckets, _, _ in GROUPS:
            if bucket < buckets:
                pools[group, sample.raw_label].append(sample)
                break
            bucket -= buckets
    groups, planned = {}, []
    used_images = set()
    for group, _, formal_quota, pilot_quota in GROUPS:
        labels = {label: label for label in SOURCE} if group.startswith("source") else TARGET
        groups[group] = []
        person_counts = Counter()
        for raw_label, label in labels.items():
            quota = pilot_quota if pilot else formal_quota
            if label == "other":
                quota //= 3
            pool = pools[group, raw_label]
            selected = select(pool, n=quota, seed=seed, namespace=f"hagrid384/{group}/{raw_label}",
                              person_counts=person_counts, label=label, used_images=used_images)
            groups[group].extend((sample, label) for sample in selected)
            planned.append((group, raw_label, label, quota, pool, selected))
    return groups, planned


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    area = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(0, min(ay + ah, by + bh) - max(ay, by))
    return area / (aw * ah + bw * bh - area)


def match(boxes, hand_index, observations):
    if not observations:
        return "no_valid_detection", None, None
    envelopes = []
    for observation in observations:
        points = np.asarray(observation.landmarks)[:, :2]
        envelopes.append((*points.min(axis=0), *np.ptp(points, axis=0)))
    overlaps = np.array([[iou(box, envelope) for envelope in envelopes] for box in boxes])
    index = int(overlaps[hand_index].argmax())
    score = float(overlaps[hand_index, index])
    if score < 0.35:
        return "low_iou", None, score
    alternatives = np.concatenate((np.delete(overlaps[hand_index], index),
                                   np.delete(overlaps[:, index], hand_index)))
    if alternatives.size and score - alternatives.max() < 0.10:
        return "ambiguous_match", None, score
    return "valid", index, score


def extract(archive, tracker, member, sample):
    name, boxes, _ = member
    image_bytes = archive.read(name)
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return "decode_failed", None, None, None, None, 0, sha256(image_bytes).hexdigest()
    observations = tracker.detect_candidates(image)
    status, index, score = match(boxes, sample.hand_index, observations)
    observation = observations[index] if index is not None else None
    return status, image, observation, score, index, len(observations), sha256(image_bytes).hexdigest()


def overlay(image, observation, member, sample, score, output):
    _, boxes, labels = member
    height, width = image.shape[:2]
    output_image = draw_landmarks(image, observation)
    for index, ((x, y, w, h), label) in enumerate(zip(boxes, labels, strict=True)):
        chosen = index == sample.hand_index
        color = (0, 210, 255) if chosen else (255, 175, 90)
        start = (round(x * width), round(y * height))
        cv2.rectangle(output_image, start, (round((x + w) * width), round((y + h) * height)), color, 2)
        title = f"{label} IoU {score:.2f}" if chosen else label
        text_width = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0]
        origin = (max(1, min(start[0], width - text_width - 3)), max(15, start[1] - 4))
        cv2.putText(output_image, title, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(output_image, title, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
    write_image(output, output_image)


def prepare(args):
    if args.out.exists() or args.evidence.exists():
        raise ValueError("data and evidence directories must be new")
    if digest(args.archive) != ZIP_HASH or digest(args.model) != MODEL_HASH:
        raise ValueError("archive or landmarker SHA-256 differs from the frozen protocol")
    args.evidence.mkdir(parents=True)
    with zipfile.ZipFile(args.archive) as archive:
        members, candidates, archive_counts = scan(archive)
        groups, planned = choose(candidates, args.seed, args.pilot)
        intersections = assert_isolation(groups)
        opposite, _ = choose(candidates, args.seed, not args.pilot)
        cross = {
            key: len({getattr(sample, key) for rows in groups.values() for sample, _ in rows}
                     & {getattr(sample, key) for rows in opposite.values() for sample, _ in rows})
            for key in ("user_id", "image_id", "sample_id")
        }
        if any(cross.values()):
            raise ValueError(f"pilot/formal overlap: {cross}")
        write_json(args.evidence / "archive_audit.json", archive_counts)
        print(f"joined candidate hands={len(candidates)}; selected "
              f"{ {group: len(rows) for group, rows in groups.items()} }", flush=True)
        extraction, examples = [], {}
        cv2.setNumThreads(1)
        with HandTracker(args.model, num_hands=2) as tracker:
            for group, rows in groups.items():
                started_count = len(extraction)
                for sample, _ in rows:
                    member = members[sample.image_id]
                    status, image, observation, score, index, count, image_hash = extract(archive, tracker, member, sample)
                    if status == "valid":
                        raw = np.asarray(observation.landmarks, dtype=np.float32)[:, :2]
                        try:
                            sample.features = normalize_landmarks(raw).reshape(42)
                        except ValueError:
                            status = "invalid_normalization"
                        else:
                            sample.raw = raw
                    sample.landmark_status = status
                    extraction.append({
                        "group": group, "sample_id": sample.sample_id, "raw_label": sample.raw_label,
                        "user_id": sample.user_id, "image_member": member[0], "image_sha256": image_hash,
                        "annotated_hands": len(member[1]), "detections": count, "selected_detection_index": index,
                        "iou": score, "status": status,
                        "width": image.shape[1] if image is not None else None,
                        "height": image.shape[0] if image is not None else None,
                    })
                    if group == "target_train" and status == "valid" and sample.raw_label not in examples:
                        filename = f"train_{sample.raw_label}.png"
                        overlay(image, observation, member, sample, score, args.evidence / filename)
                        examples[sample.raw_label] = {**extraction[-1], "file": filename,
                                                      "annotations": list(zip(member[2], member[1], strict=True))}
                group_count = Counter(row["status"] for row in extraction[started_count:])
                print(f"{group}: {dict(group_count)}", flush=True)
    quotas = []
    for group, raw_label, label, quota, pool, selected in planned:
        row = make_quota(group, raw_label, label, quota, pool, pool, selected)
        row["pool_people"] = len({sample.user_id for sample in pool})
        row["selected_valid_people"] = len({sample.user_id for sample in selected if sample.landmark_status == "valid"})
        row["pool_missing_or_invalid"] = ""
        row["pool_valid"] = ""
        row["selected_coverage"] = row["selected_valid"] / len(selected) if selected else 0
        quotas.append(row)
    audit = {
        "run_id": args.out.name, "dataset_revision": REVISION, "archive_sha256": ZIP_HASH,
        "landmarker_sha256": MODEL_HASH, "mediapipe": mediapipe.__version__, "opencv": cv2.__version__,
        "preprocessing": PREPROCESS_VERSION, "seed": args.seed, "pilot": args.pilot,
        "source_raw_labels": SOURCE, "target_raw_labels": TARGET,
        "pilot_formal_intersections": cross, "manifest_intersections": intersections,
    }
    write_dicts(args.evidence / "extraction.csv", extraction)
    write_json(args.evidence / "training_overlays.json", examples)
    write_outputs(args.out, groups, quotas, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
