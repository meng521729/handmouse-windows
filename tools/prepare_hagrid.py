"""Prepare participant-disjoint HaGRIDv2 hand manifests from public annotations."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import csv
import json
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np

from handmouse.pose_model import normalize_landmarks


ANNOTATIONS_URL = (
    "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
    "hagrid_v2/annotations_with_landmarks/annotations.zip"
)
TARGET = {"one": "point", "peace": "v", "palm": "palm", "fist": "other", "like": "other", "no_gesture": "other"}
SOURCE = ("four", "three", "ok", "little_finger", "dislike", "two_up")
SPLITS = ("train", "val", "test")
FIELDS = (
    "sample_id", "image_id", "hand_index", "user_id", "raw_label", "label", "split",
    "landmark_status", "official_split", "annotation_file", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
)


@dataclass(slots=True)
class Sample:
    image_id: str
    hand_index: int
    user_id: str
    raw_label: str
    official_split: str
    annotation_file: str
    bbox: tuple[float, ...]
    landmark_status: str
    raw: np.ndarray | None
    features: np.ndarray | None

    @property
    def sample_id(self):
        return f"{self.image_id}:{self.hand_index}"

    def row(self, label, split):
        return (
            self.sample_id, self.image_id, self.hand_index, self.user_id, self.raw_label,
            label, split, self.landmark_status, self.official_split, self.annotation_file, *self.bbox,
        )


def keyed_rank(seed, namespace, value):
    return int.from_bytes(sha256(f"{seed}/{namespace}/{value}".encode()).digest()[:8], "big")


def person_partition(seed, namespace, user_id):
    return keyed_rank(seed, namespace, user_id) % 10


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object keys in annotation input")
    return result


def find_inputs(path, required):
    if path.is_dir():
        files = {}
        for file in path.rglob("*.json"):
            key = tuple(file.parts[-2:])
            if key in required:
                if key in files:
                    raise ValueError(f"duplicate annotation file: {key}")
                files[key] = file
        missing = required - files.keys()
        if missing:
            raise FileNotFoundError(f"missing annotation files: {sorted(missing)}")
        for key in sorted(required):
            file = files[key]
            yield key, file.relative_to(path).as_posix(), file.read_bytes(), None
        return
    with zipfile.ZipFile(path) as archive:
        members = {}
        for member in archive.infolist():
            key = tuple(PurePosixPath(member.filename).parts[-2:])
            if key in required:
                if key in members:
                    raise ValueError(f"duplicate archive annotation member: {key}")
                members[key] = member
        missing = required - members.keys()
        if missing:
            raise FileNotFoundError(f"missing annotation archive members: {sorted(missing)}")
        for key in sorted(required):
            member = members[key]
            yield key, member.filename, archive.read(member), f"{member.CRC:08x}"


def validated_landmarks(value):
    if value is None or (isinstance(value, list) and not value):
        return "missing", None, None
    try:
        raw = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return "malformed", None, None
    if raw.shape != (21, 2) or not np.isfinite(raw).all():
        return "malformed", None, None
    try:
        features = normalize_landmarks(raw).reshape(42)
    except ValueError:
        return "degenerate", None, None
    return "valid", raw, features


def parse_single_hand(image_id, row, split, raw_label, member, counts):
    counts["images"] += 1
    if not isinstance(row, dict):
        counts["malformed_image_record"] += 1
        return None
    labels, boxes, landmarks = (row.get(key) for key in ("labels", "bboxes", "hand_landmarks"))
    if not isinstance(labels, list) or not isinstance(boxes, list):
        counts["malformed_label_or_bbox_list"] += 1
        return None
    counts["listed_labels"] += len(labels)
    counts["listed_boxes"] += len(boxes)
    counts["listed_landmark_sets"] += len(landmarks or []) if isinstance(landmarks, list) else 0
    if len(labels) != len(boxes):
        counts["label_bbox_count_mismatch"] += 1
        return None
    if row.get("united_label") or row.get("united_bbox"):
        counts["combined_gesture"] += 1
        return None
    if len(labels) != 1:
        counts["zero_or_multi_hand_image"] += 1
        if isinstance(landmarks, list) and len(labels) == len(landmarks):
            counts["excluded_equal_multiplicity"] += 1
        return None
    if labels[0] != raw_label:
        counts["single_hand_label_filename_mismatch"] += 1
        return None
    user_id = row.get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        counts["missing_user_id"] += 1
        return None
    try:
        bbox = tuple(float(value) for value in boxes[0])
    except (TypeError, ValueError, OverflowError):
        counts["invalid_bbox"] += 1
        return None
    if len(bbox) != 4 or not np.isfinite(bbox).all() or bbox[2] <= 0 or bbox[3] <= 0:
        counts["invalid_bbox"] += 1
        return None
    if landmarks is None or landmarks == []:
        status, raw, features = "missing", None, None
    elif isinstance(landmarks, list) and len(landmarks) == 1:
        status, raw, features = validated_landmarks(landmarks[0])
    else:
        status, raw, features = "landmark_count_mismatch", None, None
    counts[status] += 1
    if raw is not None:
        lower = np.asarray(bbox[:2])
        upper = lower + bbox[2:]
        inside = ((lower <= raw) & (raw <= upper)).all(axis=1)
        counts["landmarks_inside_bbox_at_least_16"] += int(inside.sum() >= 16)
        counts["landmark_sets_outside_unit_frame"] += int((raw.min() < 0) or (raw.max() > 1))
    return Sample(image_id, 0, user_id, raw_label, split, member, bbox, status, raw, features)


def scan_annotations(path, pilot):
    selected_splits = ("train",) if pilot else SPLITS
    required = {(split, f"{label}.json") for split in selected_splits for label in TARGET}
    required.update(("train", f"{label}.json") for label in SOURCE)
    samples, file_audit = [], []
    image_occurrences, image_splits, person_splits = Counter(), defaultdict(set), defaultdict(set)
    for (split, filename), member, content, crc in find_inputs(path, required):
        rows = json.loads(content, object_pairs_hook=unique_keys)
        if not isinstance(rows, dict):
            raise ValueError(f"expected image-id keyed annotation object in {member}")
        raw_label = Path(filename).stem
        counts = Counter()
        fields = Counter()
        for image_id, row in rows.items():
            image_occurrences[image_id] += 1
            image_splits[image_id].add(split)
            if isinstance(row, dict):
                fields.update(row.keys())
                user_id = row.get("user_id")
                if isinstance(user_id, str) and user_id.strip():
                    person_splits[user_id].add(split)
            sample = parse_single_hand(image_id, row, split, raw_label, member, counts)
            if sample is not None:
                samples.append(sample)
        file_audit.append({
            "member": member, "official_split": split, "raw_label": raw_label,
            "bytes": len(content), "sha256": sha256(content).hexdigest(), "zip_crc32": crc,
            "fields": dict(sorted(fields.items())), "counts": dict(sorted(counts.items())),
        })
        print(f"{member}: {len(rows)} records, {counts['valid']} valid single hands", flush=True)
    repeated_images = {image_id for image_id, count in image_occurrences.items() if count > 1}
    cross_split_images = {image_id for image_id, splits in image_splits.items() if len(splits) > 1}
    cross_split_people = {user_id for user_id, splits in person_splits.items() if len(splits) > 1}
    exclusions = Counter()
    eligible = []
    for sample in samples:
        if sample.image_id in repeated_images:
            exclusions["repeated_image_candidates"] += 1
        elif sample.user_id in cross_split_people:
            exclusions["cross_official_split_person_candidates"] += 1
        else:
            eligible.append(sample)
    duplicates = {
        "repeated_image_ids": len(repeated_images),
        "cross_official_split_image_ids": len(cross_split_images),
        "cross_official_split_user_ids": len(cross_split_people),
        "excluded_candidates": dict(exclusions),
    }
    return eligible, file_audit, duplicates


def select(pool, *, n, seed, namespace, person_counts, label, used_images):
    ordered = sorted(pool, key=lambda sample: (keyed_rank(seed, namespace, sample.sample_id), sample.sample_id))
    chosen = []
    for sample in ordered:
        if len(chosen) == n:
            break
        key = (sample.user_id, label)
        if person_counts[key] < 5 and sample.image_id not in used_images:
            chosen.append(sample)
            person_counts[key] += 1
            used_images.add(sample.image_id)
    return chosen


def grouped_samples(samples, *, seed, pilot, reserved_people):
    target_pools, source_pools = defaultdict(list), defaultdict(list)
    for sample in samples:
        if sample.user_id in reserved_people:
            continue
        if sample.raw_label in TARGET:
            split = sample.official_split
            if pilot:
                bucket = person_partition(seed, "pilot-target", sample.user_id)
                split = "train" if bucket < 6 else "val" if bucket < 8 else "test"
            target_pools[split, sample.raw_label].append(sample)
        else:
            source_pools[sample.raw_label].append(sample)
    groups, quotas = {}, []
    used_images, target_people = set(), set()
    target_limits = (24, 12, 12) if pilot else (600, 150, 200)
    for split, limit in zip(SPLITS, target_limits):
        group = f"target_{split}"
        other_n, extra = divmod(limit, 3)
        person_counts = Counter()
        groups[group] = []
        for label_i, (raw_label, label) in enumerate(TARGET.items()):
            pool = target_pools[split, raw_label]
            requested = other_n + int(label_i - 3 < extra) if label == "other" else limit
            chosen = select(pool, n=requested, seed=seed, namespace=f"{group}/{raw_label}",
                            person_counts=person_counts, label=label, used_images=used_images)
            groups[group].extend((sample, label) for sample in chosen)
            target_people.update(sample.user_id for sample in chosen)
            quotas.append(make_quota(group, raw_label, label, requested, pool, pool, chosen))
    for split, limit in zip(("train", "val"), (24, 8) if pilot else (800, 200)):
        group = f"source_{split}"
        groups[group] = []
        person_counts = Counter()
        for label in SOURCE:
            pool = [
                sample for sample in source_pools[label]
                if (person_partition(seed, "source", sample.user_id) < 8) == (split == "train")
            ]
            matching = [sample for sample in pool if sample.user_id not in target_people]
            valid = [sample for sample in matching if sample.landmark_status == "valid"]
            chosen = select(valid, n=limit, seed=seed, namespace=f"{group}/{label}",
                            person_counts=person_counts, label=label, used_images=used_images)
            groups[group].extend((sample, label) for sample in chosen)
            quotas.append(make_quota(group, label, label, limit, pool, matching, chosen))
    return groups, quotas


def make_quota(group, raw_label, label, requested, pool, eligible, chosen):
    valid_eligible = sum(sample.landmark_status == "valid" for sample in eligible)
    valid_chosen = sum(sample.landmark_status == "valid" for sample in chosen)
    return {
        "group": group, "raw_label": raw_label, "label": label, "requested": requested,
        "pool_hands": len(pool), "pool_after_person_exclusion": len(eligible),
        "pool_missing_or_invalid": len(eligible) - valid_eligible,
        "pool_valid": valid_eligible, "selected_hands": len(chosen), "selected_valid": valid_chosen,
        "selected_missing_or_invalid": len(chosen) - valid_chosen,
        "selected_people": len({sample.user_id for sample in chosen}),
        "short_of_quota": requested - len(chosen),
    }


def assert_isolation(groups):
    intersections = []
    for lhs, rhs in combinations(groups, 2):
        left = [sample for sample, _ in groups[lhs]]
        right = [sample for sample, _ in groups[rhs]]
        counts = {key: len({getattr(sample, key) for sample in left} & {getattr(sample, key) for sample in right})
                  for key in ("user_id", "image_id", "sample_id")}
        if any(counts.values()):
            raise ValueError(f"leakage between {lhs} and {rhs}: {counts}")
        intersections.append({"group_a": lhs, "group_b": rhs, **counts})
    for group, rows in groups.items():
        samples = [sample for sample, _ in rows]
        counts = Counter((sample.user_id, label) for sample, label in rows)
        if len({sample.image_id for sample in samples}) != len(samples) or max(counts.values(), default=0) > 5:
            raise ValueError(f"duplicate image or per-person cap violation in {group}")
    return intersections


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def write_dicts(path, rows):
    fields = tuple(rows[0])
    write_csv(path, fields, ([row[field] for field in fields] for row in rows))


def write_outputs(out, groups, quotas, audit):
    out.mkdir(parents=True, exist_ok=False)
    merged = {"target": [], "source": []}
    for group, rows in groups.items():
        task, split = group.split("_")
        manifest = [sample.row(label, split) for sample, label in rows]
        merged[task].extend(manifest)
        write_csv(out / f"{group}.csv", FIELDS, manifest)
        valid = [sample for sample, _ in rows if sample.landmark_status == "valid"]
        np.savez_compressed(
            out / f"{group}.npz",
            sample_id=np.asarray([sample.sample_id for sample in valid], dtype=str),
            raw=np.asarray([sample.raw for sample in valid], dtype=np.float32).reshape(-1, 21, 2),
            x=np.asarray([sample.features for sample in valid], dtype=np.float32).reshape(-1, 42),
        )
    for task, rows in merged.items():
        write_csv(out / f"{task}_manifest.csv", FIELDS, rows)
    write_dicts(out / "split_statistics.csv", quotas)
    write_dicts(out / "intersections.csv", audit["manifest_intersections"])
    examples = {}
    for sample, label in groups["target_train"]:
        if sample.landmark_status == "valid" and sample.raw_label not in examples:
            examples[sample.raw_label] = {
                "sample_id": sample.sample_id, "annotation_file": sample.annotation_file, "label": label,
                "bbox": sample.bbox, "raw": sample.raw.tolist(), "x": sample.features.reshape(21, 2).tolist(),
            }
    (out / "normalization_examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    audit["output_sha256"] = {file.name: sha256(file.read_bytes()).hexdigest() for file in sorted(out.iterdir())}
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path, help="official ZIP or extracted directory")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true", help="small participant-separated pilot within official train")
    parser.add_argument("--exclude-manifests", nargs="*", type=Path, default=(), help="optional pilot CSVs to reserve")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    reserved = set()
    for path in args.exclude_manifests:
        with path.open(encoding="utf-8", newline="") as stream:
            reserved.update(row["user_id"] for row in csv.DictReader(stream))
    samples, files, duplicates = scan_annotations(args.annotations, args.pilot)
    groups, quotas = grouped_samples(samples, seed=args.seed, pilot=args.pilot, reserved_people=reserved)
    audit = {
        "reference_annotation_url": ANNOTATIONS_URL, "annotation_input": str(args.annotations),
        "seed": args.seed, "pilot": args.pilot,
        "target_classes": TARGET, "source_classes": SOURCE, "reserved_people": len(reserved),
        "excluded_manifests": {str(path): sha256(path.read_bytes()).hexdigest() for path in args.exclude_manifests},
        "files": files, "input_duplicate_audit": duplicates, "manifest_intersections": assert_isolation(groups),
        "groups": {
            group: {"hands": len(rows), "people": len({sample.user_id for sample, _ in rows}),
                    "status_counts": dict(Counter(sample.landmark_status for sample, _ in rows))}
            for group, rows in groups.items()
        },
    }
    write_outputs(args.out, groups, quotas, audit)
    print(json.dumps(audit["groups"], indent=2), flush=True)
    expected_groups = {"target": set(TARGET.values()), "source": set(SOURCE)}
    missing = {group: sorted(expected_groups[group.split("_")[0]] -
               {label for sample, label in rows if sample.landmark_status == "valid"})
               for group, rows in groups.items()}
    if any(missing.values()):
        raise SystemExit(f"missing valid classes: {missing}")


if __name__ == "__main__":
    main()
