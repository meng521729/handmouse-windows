"""Preview the Stage 1 hand skeleton and save the underlying frame records."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import traceback

import cv2

from handmouse.camera import CameraError, LatestCamera
from handmouse.vision import DEFAULT_MODEL_PATH, HandTracker, draw_landmarks, read_image, write_image


FRAME_COLUMNS = (
    "frame_id", "read_started_ns", "captured_ns", "read_ms", "read_ok", "processed",
    "has_hand", "status", "inference_ms", "processing_finished_ns", "timestamp_ms",
    "landmark_count", "handedness", "handedness_score", "landmarks_json", "error",
)
WINDOW_NAME = "Hand Landmarker | Esc / Q: quit"


def frame_record(frame_id, read_started_ns, captured_ns, read_ok, error=None):
    return {
        "frame_id": frame_id,
        "read_started_ns": read_started_ns,
        "captured_ns": captured_ns,
        "read_ms": (captured_ns - read_started_ns) / 1_000_000,
        "read_ok": int(read_ok),
        "processed": 0,
        "status": "skipped" if read_ok else "read_failed",
        "error": error,
    }


def process_frame(tracker, frame, row, timestamp_ms=None):
    try:
        hand = tracker.detect(frame, timestamp_ms=timestamp_ms)
    except (Exception, KeyboardInterrupt) as exc:
        row.update(status="processing_failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        row["processing_finished_ns"] = time.perf_counter_ns()
    row.update(
        processed=1,
        has_hand=int(hand.has_hand),
        status="hand" if hand.has_hand else "no_hand",
        inference_ms=hand.inference_ms,
        timestamp_ms=hand.timestamp_ms,
        landmark_count=len(hand.landmarks),
        handedness=hand.handedness,
        handedness_score=hand.handedness_score,
        landmarks_json=json.dumps(hand.landmarks, separators=(",", ":"), allow_nan=False),
    )
    return hand


def percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


def summarize(rows, *, video):
    processed = [row for row in rows if row["processed"]]
    read_frames = sum(row["read_ok"] for row in rows)
    valid_frames = sum(row["has_hand"] for row in processed)
    start = rows[0]["read_started_ns"] if rows else None
    end = max(
        (max(row["captured_ns"], row.get("processing_finished_ns", 0)) for row in rows),
        default=None,
    )
    duration = (end - start) / 1_000_000_000 if rows else None
    latencies = sorted(row["inference_ms"] for row in processed)
    transitions = []
    previous = None
    if video:
        for row in processed:
            present = bool(row["has_hand"])
            if present != previous:
                transitions.append({
                    "frame_id": row["frame_id"],
                    "seconds_since_first_read_start": (row["captured_ns"] - start) / 1_000_000_000,
                    "has_hand": present,
                })
                previous = present
    return {
        "counts": {
            "read_attempts": len(rows),
            "read_frames": read_frames,
            "read_failures": len(rows) - read_frames,
            "skipped_frames": sum(row["status"] == "skipped" for row in rows),
            "processing_failures": sum(row["status"] == "processing_failed" for row in rows),
            "processed_frames": len(processed),
            "valid_hand_frames": valid_frames,
            "no_hand_frames": len(processed) - valid_frames,
        },
        "measurement": {
            "clock": "time.perf_counter_ns",
            "start_ns": start,
            "end_ns": end,
            "duration_s": duration,
            "start_rule": "read_started_ns of the first recorded read attempt",
            "end_rule": "maximum captured_ns or processing_finished_ns in frames.csv",
            "fps_rule": "camera only: processed_frames or read_frames divided by duration_s",
            "valid_hand_ratio_rule": "valid_hand_frames / processed_frames (including no-hand frames)",
            "inference_percentile_rule": "linear interpolation at (n - 1) * q over processed frames",
        },
        "processed_fps": len(processed) / duration if video and duration else None,
        "read_fps": read_frames / duration if video and duration else None,
        "valid_hand_ratio": valid_frames / len(processed) if processed else None,
        "inference_ms_p50": percentile(latencies, 0.5),
        "inference_ms_p95": percentile(latencies, 0.95),
        "hand_presence_transitions": transitions,
    }


def run_image(args, summary, record):
    with HandTracker(args.model) as tracker:
        started = time.perf_counter_ns()
        try:
            frame = read_image(args.image)
        except Exception as exc:
            record(frame_record(1, started, time.perf_counter_ns(), False, f"{type(exc).__name__}: {exc}"))
            raise
        row = frame_record(1, started, time.perf_counter_ns(), True)
        summary["observed_frame_size"] = {"width": frame.shape[1], "height": frame.shape[0]}
        try:
            hand = process_frame(tracker, frame, row)
        finally:
            record(row)
        overlay = draw_landmarks(frame, hand, mirror=args.mirror)
        write_image(args.out / "overlay.png", overlay)


def show_frame(frame, hand, frame_id, seconds, *, mirror):
    display = draw_landmarks(frame, hand, mirror=mirror)
    label = (hand.handedness or "hand") if hand.has_hand else "no hand"
    hud = f"{seconds:.1f}s | frame {frame_id} | {label} | inference {hand.inference_ms:.1f} ms"
    cv2.putText(display, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(display, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW_NAME, display)


def consume_samples(samples, tracker, record, summary):
    display = None
    pending_error = None
    for sample in samples:
        row = frame_record(sample.frame_id, sample.read_started_ns, sample.captured_ns, sample.read_ok, sample.error)
        try:
            if sample.frame is not None and pending_error is None:
                height, width = sample.frame.shape[:2]
                summary.setdefault("observed_frame_size", {"width": width, "height": height})
                hand = process_frame(tracker, sample.frame, row, sample.captured_ns // 1_000_000)
                display = sample, hand
        except (Exception, KeyboardInterrupt) as exc:
            pending_error = exc
        finally:
            record(row)
    if pending_error is not None:
        raise pending_error
    return display


def run_camera(args, summary, record):
    camera = LatestCamera(args.camera, width=args.width, height=args.height, fps=args.fps, backend=args.backend)
    window_shown = False
    try:
        with HandTracker(args.model, video=True) as tracker:
            try:
                camera.start()
                started = time.perf_counter()
                deadline = started + args.seconds
                while time.perf_counter() < deadline:
                    timeout = min(0.05, max(0.0, deadline - time.perf_counter()))
                    samples = camera.take(timeout)
                    display = consume_samples(samples, tracker, record, summary)
                    if display is not None and not args.headless:
                        sample, hand = display
                        show_frame(sample.frame, hand, sample.frame_id, time.perf_counter() - started, mirror=args.mirror)
                        window_shown = True
                    if window_shown:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            summary["status"] = "stopped_early"
                            break
                    if not camera.running:
                        raise CameraError(camera.error or "Camera capture stopped before the requested duration.")
            finally:
                camera.close()
    finally:
        summary["camera"] = camera.info
        summary["camera"]["error"] = camera.error
        for sample in camera.drain():
            record(frame_record(sample.frame_id, sample.read_started_ns, sample.captured_ns, sample.read_ok, sample.error))
        if window_shown:
            cv2.destroyAllWindows()
    if camera.error:
        raise CameraError(camera.error)
    if "observed_frame_size" not in summary:
        raise CameraError("The camera opened, but no readable frame was available for processing.")


def positive_number(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int, metavar="INDEX")
    parser.add_argument("--out", type=Path, required=True, help="a new evidence directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--seconds", type=positive_number, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=positive_number, default=30.0)
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "any"), default="auto")
    parser.add_argument("--headless", action="store_true", help="save camera measurements without a preview window")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, help="flip the display horizontally (default: camera only)")
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be a nonnegative device index")
    if args.mirror is None:
        args.mirror = args.camera is not None
    return args


def main(argv=None):
    args = parse_args(argv)
    video = args.camera is not None
    try:
        args.out.mkdir(parents=True)
    except OSError as exc:
        print(f"Cannot create a new output directory: {exc}", file=sys.stderr)
        return 1

    summary = {
        "mode": "VIDEO" if video else "IMAGE",
        "source": {"camera_index": args.camera} if video else {"image": str(args.image.resolve())},
        "model_path": str(args.model.resolve()),
        "delegate": "CPU",
        "inference_mirrored": False,
        "display_mirrored": args.mirror,
        "headless": args.headless if video else None,
        "requested_seconds": args.seconds if video else None,
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "completed",
        "error": None,
    }
    rows = []
    exit_code = 0
    with (args.out / "frames.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=FRAME_COLUMNS)
        writer.writeheader()
        output.flush()

        def record(row):
            writer.writerow(row)
            rows.append(row)

        try:
            if video:
                run_camera(args, summary, record)
            else:
                run_image(args, summary, record)
        except KeyboardInterrupt:
            summary.update(status="interrupted", error="KeyboardInterrupt")
            print("Preview interrupted.", file=sys.stderr)
            exit_code = 130
        except Exception as exc:
            summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            exit_code = 1
    summary.update(summarize(rows, video=video))
    summary["finished_at"] = datetime.now().astimezone().isoformat()
    summary_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
