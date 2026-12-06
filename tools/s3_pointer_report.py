"""Recompute S3 pointer traces from saved observations with a log-only backend."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from dataclasses import dataclass
from hashlib import file_digest
import json
from math import dist
from pathlib import Path
from statistics import median

from handmouse.events import Kind
from handmouse.features import Calibration, DEFAULT_CONFIG, hand_features, load_config
from handmouse.fsm import Action, DirectFSM, FSMSettings
from handmouse.win_input import DryRunBackend, MouseOutput
from tools.s3_pointer_fixture import MS, SEGMENT_FIELDS, make_fixture


PHASES = ("AIM", "CLOSING", "HELD")
PASS_FRAMES = {"hand", "no_hand", "read_failed"}
FRACTIONS = (.25, .5, .75)
ACCEPTED = {"dry_run", "sent"}
METRIC_FIELDS = (
    "segment_id", "split", "action", "policy", "phase", "frame_count", "paired_frames",
    "loss_frames", "clipped_frames", "held_offset_frames", "freeze_frames", "longest_freeze_ms",
    "filter_update_frames", "move_count", "output_radial_p95_px", "raw_radial_p95_px",
    "updated_output_radial_p95_px", "tip_radial_p95_image_px", "tip_minus_palm_p95_image_px",
    "tip_minus_mcp_p95_image_px", "target_offset_px", "final_target_error_px",
    "raw_crossings", "output_crossings", "paired_crossings", "raw_missed", "output_missed",
    "raw_crossing_ms", "output_crossing_ms", "additional_delay_ms", "median_delay_ms", "p95_delay_ms",
    "target_entry_ms", "target_arrival_ms", "target_reached", "overshoot_count",
    "max_overshoot_px", "down_count", "up_count", "rebase_jump_px", "spike_excursion_px",
)
EVENT_FIELDS = ("policy", "operation", "frame_id", "captured_ns", "replay_ns", "sequence",
                "kind", "button", "reason", "x", "y", "delta", "status", "held")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields=None):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    lower = int(index)
    return values[lower] + (index - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])


def center_of(points):
    return tuple(median(axis) for axis in zip(*points))


def radial_p95(points):
    if len(points) < 2:
        return None
    center = center_of(points)
    return percentile([dist(point, center) for point in points], .95)


def read_point(row, stem):
    x, y = row.get(f"{stem}_x"), row.get(f"{stem}_y")
    return (float(x), float(y)) if x not in (None, "") and y not in (None, "") else None


def store_point(row, stem, point):
    x, y = point if point is not None else (None, None)
    row[f"{stem}_x"], row[f"{stem}_y"] = x, y


@dataclass(frozen=True)
class Segment:
    key: str
    split: str
    action: str
    start: int
    end: int
    settle: float
    origin: tuple[float, float] | None
    target: tuple[float, float] | None
    radius: float | None

    @classmethod
    def from_row(cls, row):
        segment = cls(row["segment_id"], row["split"], row["action"], int(row["start_ns"]),
                      int(row["end_ns"]), float(row.get("settle_ms") or 0), read_point(row, "from"),
                      read_point(row, "target"), float(row["radius_px"]) if row.get("radius_px") else None)
        if not (segment.key and segment.split in ("dev", "holdout")
                and segment.action in ("static", "slow", "fast", "drag", "spike", "gap")
                and 0 <= segment.settle * MS < segment.end - segment.start):
            raise ValueError(f"invalid segment {segment.key!r}")
        if segment.radius is not None and segment.radius <= 0:
            raise ValueError(f"nonpositive target radius for {segment.key}")
        return segment


def frame_events(events):
    """Join actual source submissions using RunJournal's source frame identifier."""
    by_frame = defaultdict(list)
    for row in events:
        source = row.get("source", "")
        if row.get("record_type") == "send" and source.startswith("frame:"):
            by_frame[int(source.split(":", 1)[1])].append(row)
    return by_frame


def source_controls(events):
    """Controls recorded between frames. Periodic idle ticks are absent in old logs."""
    controls = set()
    for row in events:
        source, record_type = row.get("source", ""), row.get("record_type")
        if record_type == "fsm" and source == "safety":
            controls.add((int(row["monotonic_ns"]), "safety", row["status"]))
        elif record_type == "fsm" and source.startswith("tick_after:"):
            controls.add((int(row["monotonic_ns"]), "tick", ""))
    return sorted(controls)


def fsm_for(config, calibration, policy):
    return DirectFSM(FSMSettings.from_config(config), calibration.handedness, calibration.map_pointer,
                     clamp_pointer=calibration.clamp_pointer, mirror=calibration.mirror,
                     hover_lock=False, pointer_filter="ema" if policy == "A" else "adaptive",
                     map_pointer_float=calibration.map_pointer_float)


def replay(frames, events, config, calibration, policy, first_arm=None, *, fsm=None):
    """Replay the production geometry/FSM, submitting its actions to the log backend."""
    if fsm is None:
        fsm = fsm_for(config, calibration, policy)
    backend = MouseOutput(DryRunBackend())
    controls = source_controls(events)
    event_lookup = frame_events(events)
    timed = [(int(row["captured_ns"]), int(row["frame_id"])) for row in frames]
    prev_capture = None
    prev_step_capture = None
    prev_generation = None
    control_index = 0
    clock_kinds = Counter()
    trace, submissions = [], []
    width, height = calibration.capture_size
    if first_arm is not None:
        fsm.arm(first_arm)

    def submit(actions, operation, now, frame_id=None, capture=None):
        records = []
        for action in actions:
            record = backend.send(action.kind, action.x, action.y, action.button, action.delta,
                                  case=operation, reason=action.reason)
            event = record.event
            row = dict(policy=policy, operation=operation, frame_id=frame_id, captured_ns=capture,
                       replay_ns=now, sequence=event.seq, kind=event.kind, button=event.button,
                       reason=record.reason, x=event.x, y=event.y, delta=event.delta,
                       status=record.status, held=" ".join(record.held))
            records.append(row)
        submissions.extend(records)
        return records

    def apply_control(when, kind, state):
        if kind == "tick":
            submit(fsm.tick(when), "tick", when)
            return
        if state == "REARM":
            fsm.arm(when)
        elif state in ("PAUSED", "STOP"):
            for button in backend.held:
                # Cleanup is driven by the recorded safety boundary, outside pointer FSM.
                submit([Action(Kind.UP, *backend.position, button=button,
                               reason=f"replay_safety_{state.lower()}")], "safety", when)
            fsm.reset(when, stopped=state == "STOP", reason=f"replay_safety_{state.lower()}")

    for raw, (captured, frame_id) in zip(frames, timed):
        clock = "recorded_step_ns" if raw.get("step_ns") else "finished_ns_proxy"
        now = max(captured, int(raw.get("step_ns") or raw.get("finished_ns") or captured))
        if raw["status"] in PASS_FRAMES:
            while control_index < len(controls) and controls[control_index][0] <= now:
                apply_control(*controls[control_index])
                control_index += 1
            generation = raw.get("generation")
            if not controls and first_arm is None and generation != prev_generation:
                state = raw.get("safety_state")
                if state == "armed":
                    fsm.arm(min(now, captured + int(raw.get("reason") == "pre_arm_capture")))
                elif state in ("paused", "stopped", "closed"):
                    apply_control(captured, "safety", "PAUSED" if state == "paused" else "STOP")
                prev_generation = generation

        row = dict(policy=policy, frame_id=frame_id, captured_ns=captured, step_ns=now, step_clock=clock,
                   capture_dt_ms=None if prev_capture is None else (captured - prev_capture) / MS,
                   processed_capture_dt_ms=None, status=raw["status"], state_before=fsm.state,
                   state_after=fsm.state, phase=None, reason=raw.get("error") or raw["status"],
                   loss_reason=None, selection_reason=None, selected_index=None, layer=fsm.layer,
                   selected_hand=None, index_extended=None, middle_extended=None, index_pinch_scales=None,
                   middle_pinch_scales=None, raw_clipped=None, held_offset_applied=None,
                   filter_updated=0, filter_speed_px_s=None, filter_cutoff_hz=None,
                   recorded_state=raw.get("state"), recorded_held=raw.get("system_held"),
                   replay_held=" ".join(backend.held), fsm_held=fsm.held, last_valid_ns=None,
                   loss_deadline_ns=None, source_safety_state=raw.get("safety_state"),
                   source_generation=raw.get("generation"), update_without_move=0,
                   replay_move_seq=None, replay_event_sequences=None, recorded_move_seq=None,
                   recorded_move_status=None, recorded_move_attempts=0, recorded_move_ns=None)
        before = fsm.state
        hand = None
        new_records = []
        if raw["status"] in PASS_FRAMES:
            clock_kinds[clock] += 1
            row["processed_capture_dt_ms"] = None if prev_step_capture is None else (captured - prev_step_capture) / MS
            prev_step_capture = captured
            candidates = json.loads(raw.get("candidates_json") or "[]")
            features = tuple(hand_features(candidate["landmarks"], candidate["handedness"], width, height,
                                           config["geometry"]) for candidate in candidates)
            actions = fsm.step(frame_id, captured, features, now_ns=now)
            new_records = submit(actions, "frame", now, frame_id, captured)
            # The stale/pre-arm paths may leave a previous selection intact.
            if fsm.fresh_for_heartbeat and fsm.selected_index is not None:
                hand = fsm.selected
                candidate = candidates[fsm.selected_index]
            phase = ("CLOSING" if fsm.reason.startswith("pinch_confirmed") else
                     "HELD" if fsm.reason == "pinch_released" else fsm.state)
            row.update(state_before=before, state_after=fsm.state, reason=fsm.reason, phase=phase,
                       loss_reason=fsm.loss_reason, selection_reason=fsm.selection_reason, layer=fsm.layer,
                       selected_index=fsm.selected_index if hand is not None else None,
                       filter_updated=int(fsm.filter_updated), filter_speed_px_s=fsm.filter_speed_px_s,
                       filter_cutoff_hz=fsm.filter_cutoff_hz, replay_held=" ".join(backend.held),
                       fsm_held=fsm.held, last_valid_ns=fsm.last_valid_ns, loss_deadline_ns=fsm.loss_deadline_ns)
        prev_capture = captured

        mapped = tip = palm = mcp = unclamped = raw_integer = None
        if hand is not None:
            tip = (hand.pointer[0] * width, hand.pointer[1] * height)
            palm = hand.palm
            mcp = (candidate["landmarks"][5][0] * width, candidate["landmarks"][5][1] * height)
            unclamped = calibration.map_pointer_unclamped(hand.pointer)
            mapped = calibration.map_pointer_float(hand.pointer)
            raw_integer = calibration.map_pointer(hand.pointer)
            row.update(selected_hand=hand.handedness, index_extended=int(hand.extended[0]),
                       middle_extended=int(hand.extended[1]), index_pinch_scales=hand.thumb_distances[8],
                       middle_pinch_scales=hand.thumb_distances[12], raw_clipped=int(mapped != unclamped))
        submitted = next((record for record in new_records if record["kind"] == Kind.MOVE and
                          record["status"] == "dry_run"), None)
        original_moves = [record for record in event_lookup.get(frame_id, ()) if record.get("kind") == "move"]
        observed = next((record for record in original_moves if record.get("status") in ACCEPTED), None)
        row.update(replay_event_sequences=" ".join(str(record["sequence"]) for record in new_records),
                   replay_move_seq=submitted["sequence"] if submitted else None,
                   update_without_move=int(bool(row["filter_updated"] and submitted is None)),
                   recorded_move_seq=observed["sequence"] if observed else None,
                   recorded_move_status=observed["status"] if observed else None,
                   recorded_move_attempts=len(original_moves),
                   recorded_move_ns=observed["monotonic_ns"] if observed else None)
        follow_input = fsm.filter_input if row["filter_updated"] else None
        reference = raw_integer if policy == "A" else mapped
        if follow_input is not None and reference is not None and fsm.pointer_filter != "palm":
            row["held_offset_applied"] = int(dist(follow_input, reference) > 0.000001 and phase == "HELD")
        for key, point in (
            ("tip_image_px", tip), ("palm_image_px", palm), ("mcp_image_px", mcp),
            ("tip_minus_palm_image_px", tuple(a - b for a, b in zip(tip, palm)) if tip else None),
            ("tip_minus_mcp_image_px", tuple(a - b for a, b in zip(tip, mcp)) if tip else None),
            ("raw_unclamped_px", unclamped), ("raw_screen_px", mapped),
            ("baseline_input_px", raw_integer), ("filter_input_px", follow_input),
            ("filter_float_px", fsm.filtered_point if raw["status"] in PASS_FRAMES else None),
            ("output_px", fsm.pointer if raw["status"] in PASS_FRAMES else None),
            ("replay_move_px", (submitted["x"], submitted["y"]) if submitted else None),
            ("recorded_output_px", read_point(raw, "pointer")),
            ("recorded_move_px", (observed["x"], observed["y"]) if observed else None),
            ("recorded_cursor_px", read_point(raw, "cursor")),
        ):
            store_point(row, key, point)
        trace.append(row)

    for control in controls[control_index:]:
        apply_control(*control)
    return trace, submissions, {"clock_counts": dict(clock_kinds), "final_held": [str(key) for key in backend.held]}


def segment_frames(trace, segment):
    return [row for row in trace if row["status"] in PASS_FRAMES
            and segment.start + segment.settle * MS < row["captured_ns"] <= segment.end]


def longest_freeze(rows, max_gap_ms):
    first = previous = None
    longest = 0
    for row in rows:
        time = row["captured_ns"]
        frozen = row["phase"] in PHASES and not row["filter_updated"] and row["output_px_x"] is not None
        if frozen:
            if first is None or time - previous > max_gap_ms * MS:
                first = time
            longest = max(longest, time - first)
        else:
            first = None
        previous = time
    return longest / MS


def project(point, origin, direction):
    return (point[0] - origin[0]) * direction[0] + (point[1] - origin[1]) * direction[1]


def crossing_times(samples, thresholds, max_gap_ms):
    """First below-to-at/above crossing, with linear interpolation and no gap bridging."""
    found = [None] * len(thresholds)
    previous = None
    for time, value in samples:
        if value is not None and previous is not None:
            when, before = previous
            if 0 < time - when <= max_gap_ms:
                for index, threshold in enumerate(thresholds):
                    if found[index] is None and before < threshold <= value:
                        found[index] = when + (time - when) * (threshold - before) / (value - before)
        previous = (time, value) if value is not None else None
    return found


def target_arrival(samples, target, radius, max_gap_ms):
    previous = entry = arrival = None
    for time, point in samples:
        inside = point is not None and dist(point, target) <= radius
        if inside and time > 0:
            if entry is None:
                entry = time
            if arrival is None and previous is not None and 0 < time - previous <= max_gap_ms:
                arrival = previous
        previous = time if inside and time > 0 else None
    return entry, arrival


def movement_metrics(rows, segment, max_gap_ms, prior=None):
    if segment.origin is None or segment.target is None:
        return {}
    length = dist(segment.origin, segment.target)
    if not length:
        return {}
    direction = tuple((target - origin) / length for origin, target in zip(segment.origin, segment.target))
    paths = {}
    for name in ("raw_screen_px", "output_px"):
        points = []
        for row in ([prior, *rows] if prior is not None else rows):
            time = (row["captured_ns"] - segment.start) / MS
            point = read_point(row, name) if row["phase"] in PHASES and row["selected_index"] is not None else None
            points.append((time, point))
        paths[name] = points
    distances = {name: [(time, project(point, segment.origin, direction) if point is not None else None)
                        for time, point in points] for name, points in paths.items()}
    raw, output = (crossing_times(distances[name], [length * fraction for fraction in FRACTIONS], max_gap_ms)
                   for name in ("raw_screen_px", "output_px"))
    delays = [None if a is None or b is None else b - a for a, b in zip(raw, output)]
    valid_delays = [value for value in delays if value is not None]
    edge = length + (segment.radius or 0)
    beyond = 0
    overshoot = 0
    previous = None
    for time, value in distances["output_px"]:
        if value is not None:
            if time > 0:
                overshoot = max(overshoot, value - length)
            if (value > edge and previous is not None and previous[1] <= edge
                    and 0 < time - previous[0] <= max_gap_ms):
                beyond += 1
        previous = (time, value) if value is not None else None
    entry, arrival = (target_arrival(paths["output_px"], segment.target, segment.radius, max_gap_ms)
                      if segment.radius is not None else (None, None))
    return dict(raw_crossings=sum(value is not None for value in raw),
                output_crossings=sum(value is not None for value in output), paired_crossings=len(valid_delays),
                raw_missed=3 - sum(value is not None for value in raw),
                output_missed=3 - sum(value is not None for value in output),
                raw_crossing_ms=json.dumps(raw), output_crossing_ms=json.dumps(output),
                additional_delay_ms=json.dumps(delays), median_delay_ms=percentile(valid_delays, .5),
                p95_delay_ms=percentile(valid_delays, .95), target_entry_ms=entry, target_arrival_ms=arrival,
                target_reached=int(arrival is not None) if segment.radius is not None else None,
                overshoot_count=beyond, max_overshoot_px=overshoot)


def position_metrics(rows, *, phase, target, max_gap_ms):
    paired = [row for row in rows if row["phase"] in PHASES and row["raw_screen_px_x"] is not None
              and row["output_px_x"] is not None]
    output = [read_point(row, "output_px") for row in paired]

    def jitter(key, selected=paired):
        return radial_p95([read_point(row, key) for row in selected])

    return dict(phase=phase, frame_count=len(rows), paired_frames=len(paired),
                loss_frames=sum(row["phase"] == "LOST" or row["reason"] in
                                ("no_valid_hand", "observation_gap", "stale_capture", "read_failed") for row in rows),
                clipped_frames=sum(bool(row["raw_clipped"]) for row in rows),
                held_offset_frames=sum(bool(row["held_offset_applied"]) for row in rows),
                freeze_frames=sum(not row["filter_updated"] for row in paired),
                longest_freeze_ms=longest_freeze(rows, max_gap_ms),
                filter_update_frames=sum(row["filter_updated"] for row in rows),
                move_count=sum(row["replay_move_seq"] is not None for row in rows),
                output_radial_p95_px=radial_p95(output), raw_radial_p95_px=jitter("raw_screen_px"),
                updated_output_radial_p95_px=jitter("output_px", [row for row in paired if row["filter_updated"]]),
                tip_radial_p95_image_px=jitter("tip_image_px"),
                tip_minus_palm_p95_image_px=jitter("tip_minus_palm_image_px"),
                tip_minus_mcp_p95_image_px=jitter("tip_minus_mcp_image_px"),
                target_offset_px=dist(center_of(output), target) if output and target is not None else None,
                final_target_error_px=dist(output[-1], target) if output and target is not None else None)


def grouped_metrics(traces, submissions, segments, max_gap_ms):
    metrics = []
    for segment in segments:
        for policy, trace in traces.items():
            rows = segment_frames(trace, segment)
            before = next((row for row in reversed(trace) if row["captured_ns"] <= segment.start
                           and row["status"] in PASS_FRAMES), None)
            eligible_events = [event for event in submissions[policy]
                               if segment.start < (event["captured_ns"] or event["replay_ns"]) <= segment.end]
            common = dict(segment_id=segment.key, split=segment.split, action=segment.action, policy=policy)
            aggregate = position_metrics(rows, phase="ALL", target=segment.target, max_gap_ms=max_gap_ms)
            if segment.action in ("slow", "fast", "drag"):
                aggregate.update(movement_metrics(rows, segment, max_gap_ms, prior=before))
            if segment.action in ("drag", "gap"):
                aggregate["down_count"] = sum(event["kind"] == Kind.DOWN for event in eligible_events)
                aggregate["up_count"] = sum(event["kind"] == Kind.UP for event in eligible_events)
            if segment.action == "drag":
                aggregate["rebase_jump_px"] = next((dist(read_point(rows[i - 1], "output_px"),
                                                       read_point(row, "output_px"))
                                                   for i, row in enumerate(rows) if i and row["reason"] ==
                                                   "lost_closed_rebase" and rows[i-1]["output_px_x"] is not None), None)
            if segment.action == "spike" and before and before["output_px_x"] is not None:
                start = read_point(before, "output_px")
                aggregate["spike_excursion_px"] = max((dist(start, read_point(row, "output_px")) for row in rows
                                                        if row["output_px_x"] is not None), default=None)
            metrics.append(common | aggregate)
            for phase in PHASES:
                phase_rows = [row for row in rows if row["phase"] == phase]
                if phase_rows:
                    metrics.append(common | position_metrics(phase_rows, phase=phase, target=segment.target,
                                                             max_gap_ms=max_gap_ms))
    return metrics


def headline(metrics):
    result = {}
    for split in sorted({row["split"] for row in metrics}):
        result[split] = {}
        for policy in ("A", "B"):
            whole = [row for row in metrics if row["phase"] == "ALL" and row["policy"] == policy and row["split"] == split]
            static = [row for row in whole if row["action"] == "static" and row["output_radial_p95_px"] is not None]
            fast = [row for row in whole if row["action"] == "fast" and "additional_delay_ms" in row]
            slow = [row for row in whole if row["action"] == "slow" and row.get("target_reached") is not None]
            delays = [value for row in fast for value in json.loads(row["additional_delay_ms"]) if value is not None]
            result[split][policy] = dict(static_segments_with_two_points=len(static),
                                        static_p95_median_px=percentile([row["output_radial_p95_px"] for row in static], .5),
                                        fast_trials=len(fast), fast_thresholds_paired=len(delays),
                                        fast_raw_thresholds_missed=sum(row["raw_missed"] for row in fast),
                                        fast_output_thresholds_missed=sum(row["output_missed"] for row in fast),
                                        fast_delay_p95_ms=percentile(delays, .95), fine_targets_reached=
                                        sum(row["target_reached"] for row in slow), fine_trials=len(slow))
    return result


def select_partition(frames, events, segments, partition):
    if partition != "dev":
        return frames, events
    end = max(segment.end for segment in segments)
    return ([row for row in frames if int(row["captured_ns"]) <= end],
            [row for row in events if int(row["monotonic_ns"]) <= end])


def development_grid(frames, events, config, calibration, segments):
    """Score registered settings on the provided development intervals only."""
    if not segments or any(segment.split != "dev" for segment in segments):
        raise ValueError("grid selection requires explicitly marked development segments")
    frames, events = select_partition(frames, events, segments, "dev")
    a_trace, a_events, _ = replay(frames, events, config, calibration, "A")
    max_gap = config["timing"]["max_frame_gap_ms"]
    step_gaps = [row["processed_capture_dt_ms"] for row in a_trace if row["processed_capture_dt_ms"] is not None]
    frame_period = median([gap for gap in step_gaps if gap > 0])
    trials = []
    for floor in (.45, .60, .75):
        for beta in (.005, .0075, .010):
            trial_config = deepcopy(config)
            trial_config.setdefault("pointer", {})["adaptive"] = dict(
                min_cutoff_hz=floor, beta_per_px=beta, derivative_cutoff_hz=1.3, max_cutoff_hz=7)
            b_trace, b_events, _ = replay(frames, events, trial_config, calibration, "B")
            report = headline(grouped_metrics({"A": a_trace, "B": b_trace}, {"A": a_events, "B": b_events},
                                              segments, max_gap))["dev"]
            a, b = report["A"], report["B"]
            static_delta = (b["static_p95_median_px"] - a["static_p95_median_px"]
                            if a["static_p95_median_px"] is not None and b["static_p95_median_px"] is not None else None)
            fast_delta = (b["fast_delay_p95_ms"] - a["fast_delay_p95_ms"]
                          if a["fast_delay_p95_ms"] is not None and b["fast_delay_p95_ms"] is not None else None)
            eligible = (static_delta is not None and a["static_segments_with_two_points"] == b["static_segments_with_two_points"]
                        and fast_delta is not None and fast_delta <= frame_period
                        and a["fast_thresholds_paired"] == b["fast_thresholds_paired"]
                        and a["fine_trials"] > 0 and b["fine_targets_reached"] >= a["fine_targets_reached"])
            fields = dict(min_cutoff_hz=floor, beta_per_px=beta, derivative_cutoff_hz=1.3, max_cutoff_hz=7,
                          frame_period_ms=frame_period, b_minus_a_static_px=static_delta,
                          b_minus_a_fast_ms=fast_delta, eligible=int(eligible))
            fields.update({f"{policy.lower()}_{name}": value for policy, data in report.items()
                           for name, value in data.items()})
            trials.append(fields)
    winner = min((trial for trial in trials if trial["eligible"]),
                 key=lambda trial: trial["b_static_p95_median_px"], default=None)
    for trial in trials:
        trial["lowest_static_of_eligible"] = int(trial is winner)
    return trials


def source_reproduction(a_trace):
    observed = [row for row in a_trace if row["recorded_state"]]
    fields = Counter(
        frames_with_recorded_state=len(observed),
        recorded_state_mismatches=sum(row["recorded_state"] != row["state_after"] for row in observed),
        recorded_output_point_mismatches=sum(read_point(row, "recorded_output_px") != read_point(row, "output_px")
                                             for row in observed),
        recorded_held_mismatches=sum(row["recorded_held"] != row["replay_held"] for row in observed),
    )
    for status in ("dry_run", "sent"):
        rows = [row for row in a_trace if row["recorded_move_status"] == status]
        fields[f"recorded_{status}_moves"] = len(rows)
        fields[f"recorded_{status}_move_point_mismatches"] = sum(
            read_point(row, "recorded_move_px") != read_point(row, "replay_move_px") for row in rows)
    fields["replay_moves_without_recorded_move"] = sum(row["replay_move_seq"] is not None
                                                        and row["recorded_move_seq"] is None for row in observed)
    fields["recorded_unaccepted_move_frames"] = sum(row["recorded_move_attempts"] > 0
                                                     and row["recorded_move_seq"] is None for row in observed)
    return dict(fields)


def timing_summary(frames, a_trace):
    capture_times = [int(row["captured_ns"]) for row in frames if row.get("read_ok") == "1" or row.get("read_ok") == 1]
    processed = [row for row in a_trace if row["status"] in ("hand", "no_hand")]
    gaps = [(later["captured_ns"] - earlier["captured_ns"]) / MS for earlier, later in zip(processed, processed[1:])]
    seconds = (capture_times[-1] - capture_times[0]) / 1e9 if len(capture_times) >= 2 else None
    return dict(read_successes=len(capture_times), processed_frames=len(processed),
                status_counts=dict(Counter(row["status"] for row in a_trace)), capture_observed_span_s=seconds,
                capture_fps_interval=(len(capture_times) - 1) / seconds if seconds else None,
                processed_frames_per_capture_span=len(processed) / seconds if seconds else None,
                processed_dt_p50_ms=percentile(gaps, .50), processed_dt_p95_ms=percentile(gaps, .95),
                processed_dt_max_ms=max(gaps, default=None))


def track_loss(traces, submissions):
    fields = ("policy", "frame_id", "captured_ns", "step_ns", "processed_capture_dt_ms", "state_before",
              "state_after", "phase", "reason", "loss_reason", "last_valid_ns", "loss_deadline_ns",
              "selected_index", "output_px_x", "output_px_y", "filter_updated", "filter_speed_px_s",
              "replay_held", "replay_event_sequences", "recorded_held", "recorded_move_seq")
    rows = []
    for trace in traces.values():
        nearby = set()
        for i, row in enumerate(trace):
            if (row["state_after"] == "LOST" and row["replay_held"]) or row["reason"] in (
                    "lost_closed_rebase", "loss_timeout", "lost_open_confirmed"):
                nearby.update(range(max(0, i - 2), min(len(trace), i + 3)))
        rows.extend({key: trace[i][key] for key in fields} for i in sorted(nearby))
    timed_out = [event for events in submissions.values() for event in events if event["reason"] == "loss_timeout"]
    return fields, rows, timed_out


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--frames", type=Path, help="RunJournal full keypoint/frame CSV")
    modes.add_argument("--synthetic", action="store_true", help="generate and retain a deterministic fixture")
    parser.add_argument("--events", type=Path, help="RunJournal sender events for actual Move join and safety clocks")
    intervals = parser.add_mutually_exclusive_group()
    intervals.add_argument("--segments", type=Path, help="monotonic cue intervals using the capture CSV schema")
    intervals.add_argument("--observed-only", action="store_true", help="legacy capture without marked intervals")
    parser.add_argument("--part", choices=("dev", "holdout", "all"), default="all")
    parser.add_argument("--grid", action="store_true", help="write only the registered dev parameter table")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.frames and not (args.segments or args.observed_only):
        parser.error("recorded frames need --segments or explicit --observed-only")
    if args.synthetic and (args.events or args.segments or args.observed_only):
        parser.error("the synthetic input already defines event context and segments")
    if args.observed_only and args.part != "all":
        parser.error("unmarked input has no development/holdout partition")
    if args.grid and not (args.segments and args.part == "dev"):
        parser.error("the parameter grid needs --segments and --part dev")
    return args


def main(argv=None):
    args = arguments(argv)
    config = load_config(args.config)
    calibration = Calibration.load(args.calibration)
    if config.get("pointer", {}).get("smoothing_ms") != 110:
        raise ValueError("the comparison fixes A at 110 ms")
    args.out.mkdir(parents=True, exist_ok=True)
    first_arm = None
    if args.synthetic:
        frames, interval_rows, fixture = make_fixture(calibration)
        write_csv(args.out / "frames.csv", frames)
        write_json(args.out / "synthetic_fixture.json", fixture)
        args.frames = args.out / "frames.csv"
        first_arm = fixture["first_arm_ns"]
        evidence = "synthetic_landmark_replay"
    else:
        frames = read_csv(args.frames)
        interval_rows = read_csv(args.segments) if args.segments else []
        evidence = "operator_trace_replay_unmarked" if args.observed_only else "operator_trace_replay_marked"
    events = read_csv(args.events) if args.events else []
    if not frames:
        raise ValueError("recording contains no raw frames")
    interval_rows = [row for row in interval_rows if args.part == "all" or row["split"] == args.part]
    segments = [Segment.from_row(row) for row in interval_rows]
    if not segments and not args.observed_only:
        raise ValueError("no completed action intervals for the selected partition")
    if len({segment.key for segment in segments}) != len(segments):
        raise ValueError("segment IDs must be unique")
    if args.grid:
        trials = development_grid(frames, events, config, calibration, segments)
        write_csv(args.out / "开发选参.csv", trials)
        print(json.dumps(next((trial for trial in trials if trial["lowest_static_of_eligible"]), None),
                         ensure_ascii=False))
        return

    frames, events = select_partition(frames, events, segments, args.part)
    interval_path = args.out / "动作区间.csv"
    if not args.segments or interval_path.resolve() != args.segments.resolve():
        write_csv(interval_path, interval_rows, SEGMENT_FIELDS)
    traces, submissions, details = {}, {}, {}
    for policy in ("A", "B"):
        traces[policy], submissions[policy], details[policy] = replay(frames, events, config, calibration, policy, first_arm)
    max_gap = config["timing"]["max_frame_gap_ms"]
    metrics = grouped_metrics(traces, submissions, segments, max_gap)
    write_csv(args.out / "逐段指标.csv", metrics, METRIC_FIELDS)
    phase_metrics = [dict(policy=policy, **position_metrics([row for row in trace if row["phase"] == phase],
                                                          phase=phase, target=None, max_gap_ms=max_gap))
                     for policy, trace in traces.items() for phase in PHASES]
    write_csv(args.out / "状态分组.csv", phase_metrics, METRIC_FIELDS)

    def export_frames():
        for paired in zip(*traces.values()):
            time = paired[0]["captured_ns"]
            marks = [segment.key for segment in segments if segment.start < time <= segment.end]
            if args.part == "all" or marks:
                for row in paired:
                    yield dict(evidence=evidence, segment_ids=" ".join(marks), **row)

    trace_fields = ["evidence", "segment_ids", *traces["A"][0].keys()]
    write_csv(args.out / "同帧轨迹.csv", export_frames(), trace_fields)
    write_csv(args.out / "回放事件.csv", [event for events in submissions.values() for event in events], EVENT_FIELDS)
    fields, loss_rows, timeouts = track_loss(traces, submissions)
    write_csv(args.out / "丢手与恢复.csv", loss_rows, fields)
    sources = {name: {"path": str(path), "sha256": digest(path)} for name, path in (
        ("frames", args.frames), ("events", args.events), ("segments", args.segments),
        ("config", args.config), ("calibration", args.calibration)) if path is not None}
    a_edges, b_edges = ([tuple(row[key] for key in ("frame_id", "replay_ns", "kind", "button", "reason", "status"))
                         for row in submissions[policy] if row["kind"] in (Kind.DOWN, Kind.UP)] for policy in ("A", "B"))
    left, top, right, bottom = calibration.bounds
    width, height = calibration.capture_size
    screen = calibration.screen
    summary = dict(evidence=evidence, partition=args.part, sources=sources, calibration=calibration.as_record(),
                   affine_gain_screen_px_per_camera_px=[(screen.width - 1) / ((right - left) * width),
                                                        (screen.height - 1) / ((bottom - top) * height)],
                   config=config, recorded_timing=timing_summary(frames, traces["A"]),
                   policies=details, headline=headline(metrics),
                   baseline_source_comparison=source_reproduction(traces["A"]) if args.events else None,
                   replay_move_count={policy: sum(row["replay_move_seq"] is not None for row in trace)
                                      for policy, trace in traces.items()},
                   fsm_edges_identical=(a_edges == b_edges), edge_count={"A": len(a_edges), "B": len(b_edges)},
                   replay_backend_status={policy: dict(Counter(row["status"] for row in sent))
                                          for policy, sent in submissions.items()}, loss_timeouts=timeouts)
    write_json(args.out / "对照汇总.json", summary)
    from tools.s3_pointer_plot import plot_comparison
    plot_comparison(args.out / "策略对照.png", traces, metrics, segments, evidence, max_gap)
    print(json.dumps({"evidence": evidence, "headline": summary["headline"],
                      "baseline_source_comparison": summary["baseline_source_comparison"],
                      "edge_count": summary["edge_count"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
