"""Record three personal comfort points with the camera and no input injection."""

import argparse
from collections import deque
import csv
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from math import dist, isfinite
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import traceback

import cv2

from handmouse.camera import CameraError, LatestCamera
from handmouse.features import Calibration, DEFAULT_CONFIG, Point, Screen, display_point, hand_features, load_config
from handmouse.vision import DEFAULT_MODEL_PATH, HandTracker, draw_landmarks
from handmouse.win_input import set_per_monitor_v2


WINDOW = "Hand mouse calibration"
STEPS = ("Upper left", "Lower right", "Center")
MIN_SPAN = 0.15
STABILITY_WINDOW_NS = 300_000_000
STALE_NS = 140_000_000
MIN_STILL_NS = 95_000_000
MAX_SPREAD = 0.03
FRAME_COLUMNS = ("frame_id", "captured_ns", "read_ok", "status", "candidate_count", "handedness", "error")


def primary_screen() -> Screen:
    set_per_monitor_v2()
    user32 = ct.WinDLL("user32", use_last_error=True)
    user32.GetSystemMetrics.argtypes = (ct.c_int,)
    user32.GetSystemMetrics.restype = ct.c_int
    user32.GetDpiForSystem.argtypes = ()
    user32.GetDpiForSystem.restype = wt.UINT
    dpi = user32.GetDpiForSystem()
    return Screen(0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1), dpi, dpi)


@dataclass(frozen=True, slots=True)
class Sample:
    frame_id: int
    captured_ns: int
    raw: Point
    handedness: str


def _still_position(recent: deque[Sample], now_ns: int) -> Point | None:
    if (
        len(recent) < 3 or now_ns - recent[-1].captured_ns > STALE_NS
        or recent[-1].captured_ns - recent[0].captured_ns < MIN_STILL_NS
    ):
        return None
    position = tuple(median(sample.raw[axis] for sample in recent) for axis in (0, 1))
    return position if max(dist(position, sample.raw) for sample in recent) <= MAX_SPREAD else None


def _calibration_from_points(points, capture_size, screen, handedness, dominant, mirror):
    left, top = points[0]
    right, bottom = points[1]
    if right - left < MIN_SPAN or bottom - top < MIN_SPAN:
        raise ValueError("Move the lower-right sample farther right and down")
    center_x, center_y = points[2]
    if not (left < center_x < right and top < center_y < bottom):
        raise ValueError("Hold the center sample inside the two corners")
    return Calibration(capture_size, screen, handedness, dominant, mirror, (left, top, right, bottom), points[2])


def _show(frame, observation, mirror, dominant, step, stable, feedback, points):
    if observation is None:
        shown = cv2.flip(frame, 1) if mirror else frame.copy()
    else:
        shown = draw_landmarks(frame, observation, mirror=mirror)
    height, width = shown.shape[:2]
    for index, point in enumerate(points):
        pixel = (round(point[0] * (width - 1)), round(point[1] * (height - 1)))
        cv2.drawMarker(shown, pixel, (255, 220, 70), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(shown, str(index + 1), (pixel[0] + 8, pixel[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 70), 1, cv2.LINE_AA)
    title = "Press L or R to select your physical dominant hand" if dominant is None else (
        f"{step + 1}/3  {STEPS[step]}  |  Physical hand: {dominant}"
    )
    guide = "Hold the index tip steady, then press Space" if not stable else "Steady: press Space to record"
    cv2.rectangle(shown, (0, 0), (width, 94), (20, 24, 29), cv2.FILLED)
    for offset, line in enumerate((title, guide, feedback, "Backspace resets  |  Esc quits")):
        cv2.putText(shown, line, (10, 19 + 22 * offset), cv2.FONT_HERSHEY_SIMPLEX, 0.49,
                    (200, 236, 205) if offset == 1 and stable else (245, 245, 245), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, shown)


def _sample_camera(args, camera, screen, geometry, journal, frames, summary):
    dominant = args.handedness
    points = []
    selected_label = None
    feedback = "Start in your comfortable pointing area"
    recent = deque()
    preview = None
    capture_size = None
    last_observation = None
    counts = summary["counts"]

    with HandTracker(args.model, video=True, num_hands=2) as tracker:
        camera.start()
        deadline = perf_counter_ns() + int(args.seconds * 1_000_000_000)
        while perf_counter_ns() < deadline:
            for read in camera.take(0.04):
                counts["reads"] += 1
                row = dict(frame_id=read.frame_id, captured_ns=read.captured_ns, read_ok=int(read.read_ok),
                           status="skipped" if read.read_ok else "read_failed", error=read.error)
                try:
                    if not read.read_ok:
                        counts["read_failures"] += 1
                        recent.clear()
                    if read.frame is None:
                        continue
                    height, width = read.frame.shape[:2]
                    if capture_size is None:
                        capture_size = (width, height)
                        summary["capture_size"] = capture_size
                    elif capture_size != (width, height):
                        raise CameraError("The capture size changed during calibration")

                    candidates = tracker.detect_candidates(read.frame, read.captured_ns // 1_000_000)
                    counts["inferences"] += 1
                    preview = read.frame
                    last_observation = candidates[0] if len(candidates) == 1 else None
                    row.update(candidate_count=len(candidates), status="no_unique_hand")
                    if last_observation is None:
                        recent.clear()
                        continue
                    row["handedness"] = last_observation.handedness
                    hand = hand_features(last_observation.landmarks, last_observation.handedness, width, height, geometry)
                    if hand is None or (selected_label is not None and hand.handedness != selected_label):
                        recent.clear()
                        row["status"] = "invalid_or_different_hand"
                        continue
                    row["status"] = "unique_hand"
                    counts["valid_frames"] += 1
                    if recent and (
                        recent[-1].handedness != hand.handedness
                        or read.captured_ns - recent[-1].captured_ns > STALE_NS
                    ):
                        recent.clear()
                    recent.append(Sample(read.frame_id, read.captured_ns, hand.pointer, hand.handedness))
                    while read.captured_ns - recent[0].captured_ns > STABILITY_WINDOW_NS:
                        recent.popleft()
                except Exception as exc:
                    row.update(status="error", error=str(exc))
                    raise
                finally:
                    frames.writerow(row)

            if not camera.running:
                raise CameraError(camera.error or "Camera stopped during calibration")
            if preview is None:
                continue

            stable = _still_position(recent, perf_counter_ns()) is not None
            _show(preview, last_observation, args.mirror, dominant, len(points), stable, feedback, points)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None, "cancelled"
            if key in (ord("l"), ord("L"), ord("r"), ord("R")) and not points:
                dominant = "Left" if chr(key).lower() == "l" else "Right"
                recent.clear()
            if key == 8:
                points.clear()
                selected_label = None
                recent.clear()
                feedback = "Samples reset"
                journal({"kind": "reset", "monotonic_ns": perf_counter_ns()})
            if key != 32:
                continue

            now_ns = perf_counter_ns()
            raw = _still_position(recent, now_ns)
            event = {"kind": "capture", "monotonic_ns": now_ns, "step": STEPS[len(points)],
                     "dominant_hand": dominant, "recent_frames": [asdict(sample) for sample in recent]}
            if dominant is None or raw is None:
                feedback = "Choose your hand and hold the index tip steady"
                journal({**event, "accepted": False, "reason": feedback})
                continue
            displayed = display_point(raw, args.mirror)
            event.update(raw=raw, displayed=displayed, handedness=recent[-1].handedness)
            try:
                if not all(0 <= value <= 1 for value in displayed):
                    raise ValueError("Keep the index tip inside the camera image")
                if len(points) == 1 and (displayed[0] - points[0][0] < MIN_SPAN or displayed[1] - points[0][1] < MIN_SPAN):
                    raise ValueError("Move the lower-right sample farther right and down")
                if len(points) == 2:
                    calibration = _calibration_from_points(
                        [*points, displayed], capture_size, screen, selected_label, dominant, args.mirror,
                    )
                    journal({**event, "accepted": True})
                    return calibration, "completed"
            except ValueError as exc:
                feedback = str(exc)
                journal({**event, "accepted": False, "reason": feedback})
                continue
            selected_label = recent[-1].handedness
            points.append(displayed)
            recent.clear()
            feedback = f"Saved {event['step'].lower()}. Move to the next point."
            journal({**event, "accepted": True})
    return None, "timed_out"


def _read_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--camera", type=int, metavar="INDEX")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "any"))
    parser.add_argument("--out", type=Path, help="new run directory for calibration.json and raw records")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--handedness", choices=("Left", "Right"), type=str.title, help="your physical dominant hand")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction)
    parser.add_argument("--seconds", type=float, default=120, help="maximum time to collect three points")
    args = parser.parse_args(argv)
    if not isfinite(args.seconds) or args.seconds <= 0 or (args.camera is not None and args.camera < 0):
        parser.error("provide a positive finite duration and a nonnegative camera index")
    if args.out is None:
        stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
        args.out = Path("runs/s3") / f"S3-calibration-{stamp}"
    return args


def main(argv=None):
    args = _read_args(argv)
    args.out.mkdir(parents=True)
    summary = {
        "started_at": datetime.now().astimezone().isoformat(),
        "source": "personal camera calibration",
        "model": str(args.model.resolve()),
        "config_path": str(args.config.resolve()),
        "status": "error",
        "counts": {"reads": 0, "read_failures": 0, "inferences": 0, "valid_frames": 0},
    }
    camera = None
    code = 1
    try:
        config = load_config(args.config)
        camera_config = config["camera"]
        args.mirror = camera_config["mirror"] if args.mirror is None else args.mirror
        summary.update(inference_mirrored=False, mirror=args.mirror)
        screen = primary_screen()
        summary["screen"] = asdict(screen)
        camera = LatestCamera(
            camera_config["index"] if args.camera is None else args.camera,
            camera_config["width"], camera_config["height"], camera_config["fps"],
            camera_config["backend"] if args.backend is None else args.backend,
        )
        print("Open the calibration window. Choose your physical hand with L/R, then hold each point and press Space.", flush=True)

        with (args.out / "captures.jsonl").open("w", encoding="utf-8") as journal_file, (
            args.out / "frames.csv"
        ).open("w", newline="", encoding="utf-8") as frames_file:
            frames = csv.DictWriter(frames_file, fieldnames=FRAME_COLUMNS)
            frames.writeheader()

            def journal(record):
                journal_file.write(json.dumps(record, allow_nan=False) + "\n")
                journal_file.flush()

            try:
                calibration, status = _sample_camera(args, camera, screen, config["geometry"], journal, frames, summary)
            finally:
                camera.close()
                for read in camera.drain():
                    summary["counts"]["reads"] += 1
                    summary["counts"]["read_failures"] += not read.read_ok
                    frames.writerow(dict(frame_id=read.frame_id, captured_ns=read.captured_ns, read_ok=int(read.read_ok),
                                         status="shutdown", error=read.error))
            summary["status"] = status
            if camera.error:
                raise CameraError(camera.error)
            if calibration is not None:
                target = args.out / "calibration.json"
                target.write_text(json.dumps(calibration.as_record(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
                summary["calibration"] = str(target)
                print(f"Calibration saved: {target}")
                code = 0
            else:
                print(f"Calibration {status}; collect all three points in a new run.", file=sys.stderr)
    except KeyboardInterrupt:
        summary.update(status="interrupted", error="KeyboardInterrupt")
        code = 130
    except Exception as exc:
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if camera is not None:
            summary["camera"] = {**camera.info, "error": camera.error}
        cv2.destroyAllWindows()
        summary["finished_at"] = datetime.now().astimezone().isoformat()
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
