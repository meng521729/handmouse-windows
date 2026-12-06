"""Drive the hand mouse with either a log-only or Win32 output."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic_ns
import traceback

from handmouse.events import Button, Kind
from handmouse.safety import GlobalHotkeys, SafetyController
from handmouse.win_input import DryRunBackend, MouseOutput, Win32Backend, _user32, set_per_monitor_v2


FRAME_COLUMNS = (
    "frame_id", "read_started_ns", "captured_ns", "finished_ns", "read_ok", "status", "error",
    "inference_ms", "candidates_json", "selected_index", "selected_hand", "selection_reason", "last_valid_ns", "fresh",
    "state", "layer", "reason", "loss_reason", "loss_deadline_ns", "raw_pointer_x", "raw_pointer_y",
    "pointer_x", "pointer_y",
    "fsm_held", "system_held", "safety_state", "generation", "event_sequences", "hover_remaining_ms",
    "step_ns", "phase_before", "capture_dt_ms", "selected_dt_ms",
    "tip_image_x", "tip_image_y", "map_unclipped_x", "map_unclipped_y", "map_clipped",
    "filter_input_x", "filter_input_y", "filtered_x", "filtered_y", "filter_updated",
    "filter_speed_px_s", "filter_cutoff_hz",
    "close_started_ns", "anchor_x", "anchor_y", "anchor_age_ms", "anchor_reason",
    "prepare_started_ns", "prefreeze_x", "prefreeze_y",
    "snap_phase", "snap_reason", "snap_target", "snap_palm_dx", "snap_palm_dy", "snap_jump_px",
)
EVENT_COLUMNS = (
    "monotonic_ns", "completed_ns", "record_type", "source", "reason", "sequence", "kind",
    "button", "x", "y", "delta", "status", "api_count", "winerror", "system_held", "detail",
    "last_heartbeat_ns", "previous_left_down_seq", "down_interval_ms", "down_dx", "down_dy",
    "double_click_eligible",
)


@dataclass(frozen=True)
class DoubleClickMetrics:
    time_ms: int
    width_px: int
    height_px: int
    drag_width_px: int
    drag_height_px: int

    @classmethod
    def windows(cls):
        user32 = _user32()
        user32.GetDoubleClickTime.argtypes = ()
        user32.GetDoubleClickTime.restype = wt.UINT
        user32.GetSystemMetrics.argtypes = (ct.c_int,)
        user32.GetSystemMetrics.restype = ct.c_int
        return cls(user32.GetDoubleClickTime(), *(user32.GetSystemMetrics(i) for i in (36, 37, 68, 69)))

    def inside(self, dx, dy):
        return 2 * abs(dx) <= self.width_px and 2 * abs(dy) <= self.height_px

    def outside_drag(self, dx, dy):
        return 2 * abs(dx) >= self.drag_width_px or 2 * abs(dy) >= self.drag_height_px


class RunJournal:
    def __init__(self, frames, events, metrics):
        self._lock = Lock()
        self._frames_file, self._events_file = frames, events
        self.frames = csv.DictWriter(frames, fieldnames=FRAME_COLUMNS)
        self.events = csv.DictWriter(events, fieldnames=EVENT_COLUMNS)
        self.frames.writeheader()
        self.events.writeheader()
        self.frame_counts = Counter()
        self.event_counts = Counter()
        self.trigger_counts = Counter()
        self.last_edge = "-"
        self._metrics = metrics
        self._left_down = None
        self._left_up = False
        self._moved = False
        self._last_capture_ns = None
        self._last_selected_ns = None

    def _click_fields(self, event):
        previous = self._left_down
        fields = {}
        if event.kind == Kind.MOVE and previous is not None:
            dx, dy = event.x - previous.x, event.y - previous.y
            if not self._left_up:
                self._moved |= self._metrics.outside_drag(dx, dy)
            elif not self._metrics.inside(dx, dy):
                self._moved = True
        elif event.button == Button.L and event.kind == Kind.UP:
            self._left_up = True
        elif event.button == Button.L and event.kind == Kind.DOWN:
            if previous is not None:
                dx, dy = event.x - previous.x, event.y - previous.y
                elapsed = (event.monotonic_ns - previous.monotonic_ns) / 1_000_000
                fields = dict(previous_left_down_seq=previous.seq, down_interval_ms=elapsed,
                              down_dx=dx, down_dy=dy, double_click_eligible=int(
                                  self._left_up and not self._moved and self._metrics.inside(dx, dy)
                                  and elapsed <= self._metrics.time_ms))
            self._left_down, self._left_up, self._moved = event, False, False
        return fields

    def send(self, record):
        event = record.event
        with self._lock:
            self.event_counts[f"{event.kind}:{record.status}"] += 1
            fields = {}
            if record.status in ("dry_run", "sent"):
                fields = self._click_fields(event)
                if event.kind in (Kind.DOWN, Kind.UP):
                    self.last_edge = f"#{event.seq} {event.button} {event.kind} ({record.reason})"
            self.events.writerow(dict(
                monotonic_ns=event.monotonic_ns, completed_ns=record.completed_ns, record_type="send",
                source=record.case, reason=record.reason, sequence=event.seq, kind=event.kind,
                button=event.button, x=event.x, y=event.y, delta=event.delta, status=record.status,
                api_count=record.api_count, winerror=record.winerror, system_held=" ".join(record.held),
                detail=record.detail, **fields,
            ))
            self._events_file.flush()

    def safety(self, record):
        with self._lock:
            self.trigger_counts[record.reason] += 1
            if record.reason in ("arm", "cleanup_complete", "cleanup_incomplete"):
                self._left_down, self._left_up, self._moved = None, False, False
            self.events.writerow(dict(
                monotonic_ns=record.monotonic_ns, record_type="safety", source=record.case,
                reason=record.reason, status=record.state, system_held=" ".join(record.held),
                last_heartbeat_ns=record.last_heartbeat_ns,
            ))
            self._events_file.flush()

    def transition(self, source, now, state, reason, held):
        with self._lock:
            self.events.writerow(dict(monotonic_ns=now, record_type="fsm", source=source,
                                      reason=reason, status=state, system_held=" ".join(held)))
            self._events_file.flush()

    def frame(self, record):
        with self._lock:
            self.frame_counts[record["status"]] += 1
            captured = record["captured_ns"]
            if self._last_capture_ns is not None:
                record["capture_dt_ms"] = (captured - self._last_capture_ns) / 1_000_000
            self._last_capture_ns = captured
            if record.get("selected_index") is not None and record.get("fresh"):
                if self._last_selected_ns is not None:
                    record["selected_dt_ms"] = (captured - self._last_selected_ns) / 1_000_000
                self._last_selected_ns = captured
            self.frames.writerow(record)
            self._frames_file.flush()


class DirectSession:
    """Keep gesture state and the output ledger in sync across hotkey generations."""

    def __init__(self, fsm, safety, log):
        self.fsm, self.safety, self.log = fsm, safety, log
        self._lock = Lock()
        self._generation = None
        self._latest_inference_ns = None

    def _sync(self):
        safety = self.safety.snapshot()
        if safety.generation != self._generation:
            self._generation = safety.generation
            if safety.state == "armed":
                self.fsm.arm(safety.changed_ns)
            else:
                self.fsm.reset(safety.changed_ns, stopped=safety.state in ("closed", "stopped"),
                               reason=f"safety_{safety.state}")
            self._latest_inference_ns = None
            self.log.transition("safety", safety.changed_ns, self.fsm.state, self.fsm.reason, safety.held)
        return safety

    def _send(self, actions, source, generation):
        sequences = []
        for action in actions:
            result = self.safety.emit(
                action.kind, action.x, action.y, action.button, action.delta, case=source,
                reason=action.reason, generation=generation,
            )
            if result is None:
                break
            sequences.append(result.event.seq)
            if result.status not in ("sent", "dry_run"):
                if result.status != "failed":
                    self.safety.pause(f"ledger_{result.status}")
                break
        return sequences

    def tick(self):
        with self._lock:
            safety = self._sync()
            if safety.state != "armed":
                return
            now = monotonic_ns()
            previous = self.fsm.state
            actions = self.fsm.tick(now)
            source = f"tick_after:{self.fsm.frame_id}"
            self._send(actions, source, safety.generation)
            after = self._sync()
            if self.fsm.state != previous and after.generation == safety.generation:
                self.log.transition(source, now, self.fsm.state, self.fsm.reason, after.held)

    def step(self, frame_id, captured_ns, candidates, *, inference=True):
        with self._lock:
            safety = self._sync()
            now = monotonic_ns()
            new_inference = (
                inference and safety.state == "armed" and safety.changed_ns <= captured_ns <= now
                and (self._latest_inference_ns is None or captured_ns > self._latest_inference_ns)
            )
            phase_before = self.fsm.state
            actions = self.fsm.step(frame_id, captured_ns, candidates, now_ns=now)
            if new_inference:
                self._latest_inference_ns = captured_ns
                # Idle transport reports completed inference even when the FSM discards
                # a late frame. An owned button still needs fresh, continuous hand evidence.
                if not safety.held or self.fsm.fresh_for_heartbeat:
                    self.safety.heartbeat(generation=safety.generation)
            sequences = self._send(actions, f"frame:{frame_id}", safety.generation)
            after = self._sync()
            return dict(self._status(after, sequences), step_ns=now, phase_before=phase_before)

    def _status(self, safety, sequences):
        pointer = self.fsm.pointer
        input_x, input_y = self.fsm.filter_input or (None, None)
        filtered_x, filtered_y = self.fsm.filtered_point or (None, None)
        selected = self.fsm.selected
        anchor = self.fsm.anchor
        snap = self.fsm.button_snap
        palm_dx, palm_dy = (snap.palm_delta if snap else None) or (None, None)
        anchor_x, anchor_y = anchor.lock if anchor is not None and anchor.lock is not None else (None, None)
        frozen_x, frozen_y = (anchor.frozen_point if anchor is not None else None) or (None, None)
        raw_pointer = self.fsm.map_pointer(selected.pointer) if selected is not None else (None, None)
        return dict(
            state=self.fsm.state, layer=self.fsm.layer, reason=self.fsm.reason,
            raw_pointer_x=raw_pointer[0], raw_pointer_y=raw_pointer[1],
            pointer_x=None if pointer is None else pointer[0], pointer_y=None if pointer is None else pointer[1],
            safety_state=safety.state, generation=safety.generation, system_held=" ".join(safety.held),
            fsm_held=self.fsm.held, selected_index=self.fsm.selected_index,
            selected_hand=selected.handedness if selected is not None else None,
            selection_reason=self.fsm.selection_reason,
            last_valid_ns=self.fsm.last_valid_ns, fresh=int(self.fsm.fresh_for_heartbeat),
            loss_deadline_ns=self.fsm.loss_deadline_ns, loss_reason=self.fsm.loss_reason,
            event_sequences=" ".join(str(seq) for seq in sequences),
            hover_remaining_ms=self.fsm.hover_remaining_ms,
            filter_input_x=input_x, filter_input_y=input_y, filtered_x=filtered_x, filtered_y=filtered_y,
            filter_updated=int(self.fsm.filter_updated), filter_cutoff_hz=self.fsm.filter_cutoff_hz,
            filter_speed_px_s=self.fsm.filter_speed_px_s,
            close_started_ns=self.fsm.close_started_ns, anchor_x=anchor_x, anchor_y=anchor_y,
            anchor_age_ms=anchor.lock_age_ms if anchor is not None else None,
            anchor_reason=anchor.lock_reason if anchor is not None else None,
            prepare_started_ns=anchor.prepare_since if anchor is not None else None,
            prefreeze_x=frozen_x, prefreeze_y=frozen_y,
            snap_phase=snap.phase if snap else None, snap_reason=snap.reason if snap else None,
            snap_target=":".join(map(str, snap.target.key)) if snap and snap.target else None,
            snap_palm_dx=palm_dx, snap_palm_dy=palm_dy, snap_jump_px=snap.jump_px if snap else None,
        )

    def status(self):
        with self._lock:
            return self._status(self._sync(), ())


class Preview:
    """A click-through HUD so desktop applications retain focus and capture."""

    def __init__(self, screen):
        import tkinter as tk

        self.tk = tk
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("Hand mouse · direct")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.90)
        self.root.geometry(f"360x326+{max(0, screen.width - 368)}+8")
        self.image = tk.Label(self.root, bg="#16191e", borderwidth=0)
        self.image.pack(fill="both", expand=True)
        self.status = tk.Label(self.root, bg="#16191e", fg="white", justify="left", anchor="w",
                               font=("Consolas", 10), padx=8, pady=6)
        self.status.pack(fill="x")
        self.photo = None
        self.root.update_idletasks()
        self._set_click_through()
        self.root.deiconify()
        self.root.update_idletasks()

    def _set_click_through(self):
        user32 = _user32()
        user32.GetAncestor.argtypes, user32.GetAncestor.restype = (wt.HWND, wt.UINT), wt.HWND
        inner = self.root.winfo_id()
        wrapper = user32.GetAncestor(inner, 2) or inner  # GA_ROOT
        get_style, set_style = user32.GetWindowLongPtrW, user32.SetWindowLongPtrW
        get_style.argtypes, get_style.restype = (wt.HWND, ct.c_int), ct.c_ssize_t
        set_style.argtypes, set_style.restype = (wt.HWND, ct.c_int, ct.c_ssize_t), ct.c_ssize_t
        exstyle = get_style(wrapper, -20)  # GWL_EXSTYLE
        ct.set_last_error(0)
        result = set_style(wrapper, -20, exstyle | 0x08000000 | 0x00000020)  # NOACTIVATE, TRANSPARENT
        if not result and ct.get_last_error():
            raise ct.WinError(ct.get_last_error())

    def show(self, frame, observation, mirror):
        import cv2

        from handmouse.vision import draw_landmarks

        if observation is None:
            display = cv2.flip(frame, 1) if mirror else frame
        else:
            display = draw_landmarks(frame, observation, mirror=mirror)
        height, width = display.shape[:2]
        size = (max(1, min(360, round(270 * width / height))), max(1, min(270, round(360 * height / width))))
        display = cv2.resize(display, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        ppm = f"P6\n{size[0]} {size[1]}\n255\n".encode("ascii") + rgb.tobytes()
        self.photo = self.tk.PhotoImage(data=ppm, format="PPM")
        self.image.configure(image=self.photo)

    def update(self, state, edge, dwell, fps, position):
        held = state.get("system_held") or "-"
        x, y = position if position is not None else (state.get("pointer_x"), state.get("pointer_y"))
        hover_ms = state.get("hover_remaining_ms", 0)
        pointer_status = f"Pointer {x},{y}  held {held}  dwell {dwell:.0%}"
        if hover_ms:
            pointer_status = f"Hover {math.ceil(hover_ms / 100) / 10:.1f}s  {x},{y}  held {held}"
        self.status.configure(text=(
            f"{state.get('safety_state', 'paused')} / {state.get('state', '-')} / {state.get('layer', '-')}  "
            f"{fps:.1f} FPS\n"
            f"{pointer_status}\n"
            f"{edge}\nF8 pause/resume | Ctrl+Alt+F12 stop"
        ))
        self.root.update()

    def close(self):
        self.root.destroy()


def frame_row(sample):
    return dict(frame_id=sample.frame_id, read_started_ns=sample.read_started_ns,
                captured_ns=sample.captured_ns, read_ok=int(sample.read_ok), error=sample.error,
                status="skipped" if sample.read_ok else "read_failed")


def run_camera(args, config, calibration, session, journal, summary, hotkeys, pose_model=None):
    from handmouse.camera import CameraError, LatestCamera
    from handmouse.pose_model import classified_hand
    from handmouse.vision import HandTracker

    width, height = calibration.capture_size
    camera = LatestCamera(args.camera, width=width, height=height, fps=config["camera"]["fps"],
                          backend=args.backend)
    preview = None
    study = None
    state = {}
    started = monotonic_ns()
    processed = 0
    try:
        with HandTracker(args.model, video=True, num_hands=args.hand_candidates) as tracker:
            camera.start()
            started = monotonic_ns()
            if args.pointer_short_study:
                from handmouse.pointer_short_study import PointerShortStudy

                study = PointerShortStudy(calibration.screen, args.out)
            elif args.pointer_study:
                from handmouse.pointer_study import PointerStudy

                study = PointerStudy(calibration.screen, args.out / "动作区间.csv")
            while session.safety.state != "stopped":
                if hotkeys is not None and hotkeys.error is not None:
                    raise hotkeys.error
                if args.seconds is not None and monotonic_ns() - started >= args.seconds * 1_000_000_000:
                    summary["stop_reason"] = "duration"
                    break
                if args.stop_file is not None and args.stop_file.is_file():
                    summary["stop_reason"] = "stop_file"
                    break
                for sample in camera.take(0.02):
                    row = frame_row(sample)
                    try:
                        if sample.frame is None:
                            if not sample.read_ok:
                                state = session.step(sample.frame_id, sample.captured_ns, (), inference=False)
                                row.update(state)
                                if args.pointer_short_study:
                                    study.observe(row, state)
                            continue
                        h, w = sample.frame.shape[:2]
                        if (w, h) != (width, height):
                            raise CameraError(f"captured {w}×{h}, calibration requires {width}×{height}")
                        infer_started = monotonic_ns()
                        observations = tracker.detect_candidates(sample.frame, sample.captured_ns // 1_000_000)
                        inference_ms = (monotonic_ns() - infer_started) / 1_000_000
                        features = tuple(classified_hand(obs.landmarks, obs.handedness, w, h,
                                                         config["geometry"], pose_model)[0]
                                         for obs in observations)
                        row.update(inference_ms=inference_ms,
                                   status="hand" if any(features) else "no_hand",
                                   candidates_json=json.dumps([asdict(obs) for obs in observations],
                                                              separators=(",", ":"), allow_nan=False))
                        if not processed and args.arm_dry_run and not session.safety.arm("dry_operator"):
                            raise RuntimeError("could not arm the diagnostic dry-run")
                        state = session.step(sample.frame_id, sample.captured_ns, features)
                        row.update(state)
                        index = state["selected_index"]
                        if index is not None:
                            tip_x, tip_y = features[index].pointer
                            mapped = calibration.map_pointer_unclamped((tip_x, tip_y))
                            row.update(tip_image_x=tip_x * w, tip_image_y=tip_y * h,
                                       map_unclipped_x=mapped[0], map_unclipped_y=mapped[1],
                                       map_clipped=int(calibration.clamp_pointer(mapped) != mapped))
                        if args.pointer_short_study:
                            study.observe(row, state)
                        processed += 1
                        if preview is None and not args.headless and study is None:
                            preview = Preview(calibration.screen)
                        if preview is not None:
                            selected = observations[index] if index is not None else None
                            if selected is None and observations:
                                selected = observations[0]
                            preview.show(sample.frame, selected, calibration.mirror)
                    except (Exception, KeyboardInterrupt) as error:
                        row.update(status="processing_failed", error=f"{type(error).__name__}: {error}")
                        raise
                    finally:
                        row["finished_ns"] = monotonic_ns()
                        journal.frame(row)
                if preview is not None:
                    backend = session.safety.output.backend
                    position = backend.cursor() if isinstance(backend, Win32Backend) else None
                    elapsed = max(0.001, (monotonic_ns() - started) / 1_000_000_000)
                    preview.update(session.status(), journal.last_edge, session.fsm.dwell_progress,
                                   processed / elapsed, position)
                if study is not None:
                    if args.pointer_short_study:
                        study.update(state, session.safety.state)
                    else:
                        study.update(state)
                    if study.done:
                        summary["stop_reason"] = "study_completed" if study.completed else "study_cancelled"
                        break
                if not camera.running:
                    raise CameraError(camera.error or "camera capture stopped")
            if session.safety.state == "stopped":
                summary["stop_reason"] = "emergency_stop"
    finally:
        session.safety.pause("camera_exit")
        camera.close()
        for sample in camera.drain():
            journal.frame(frame_row(sample))
        summary["camera"] = camera.info
        summary["camera"]["error"] = camera.error
        summary["processed_frames"] = processed
        summary["camera_elapsed_s"] = (monotonic_ns() - started) / 1_000_000_000
        summary["processed_fps"] = processed / summary["camera_elapsed_s"] if processed else None
        if preview is not None:
            preview.close()
        if study is not None:
            study.close()
    if camera.error and summary.get("stop_reason") != "emergency_stop":
        raise CameraError(camera.error)
    if not processed and summary.get("stop_reason") != "emergency_stop":
        raise CameraError("no frames were available for inference")


def new_run(args, metrics, *, button_discovery=None):
    from handmouse.aim import AnchorAim
    from handmouse.calibrate import primary_screen
    from handmouse.features import Calibration, load_config
    from handmouse.fsm import DirectFSM, FSMSettings

    set_per_monitor_v2()
    config = load_config(args.config)
    screen = primary_screen()
    if args.uncalibrated:
        camera = config["camera"]
        calibration = Calibration(capture_size=(camera["width"], camera["height"]), screen=screen,
                                  handedness="Right", dominant_hand="Right", mirror=camera["mirror"],
                                  bounds=(0.15, 0.15, 0.85, 0.85), center=(0.5, 0.5))
    else:
        calibration = Calibration.load(args.calibration)
        if calibration.screen != screen:
            raise ValueError("primary screen size or DPI changed, recalibrate before running")
    settings = FSMSettings.from_config(config)
    anchor = None
    snap = snap_drag_aim = None
    drag_rectangle = metrics.drag_width_px, metrics.drag_height_px
    if args.strategy != "direct":
        anchor = AnchorAim(calibration, drag_rectangle, prefreeze=args.strategy == "prefreeze")
    if args.button_snap:
        from handmouse.button_discovery import WindowsButtons
        from handmouse.button_snap import ButtonSnap

        snap = ButtonSnap(calibration, button_discovery or WindowsButtons(calibration, diagnostics=args.uia_diagnostics))
        if anchor is None:
            snap_drag_aim = AnchorAim(calibration, drag_rectangle)
    fsm = DirectFSM(settings, calibration.handedness, calibration.map_pointer,
                    clamp_pointer=calibration.clamp_pointer, mirror=calibration.mirror,
                    hover_lock=args.hover_lock, pointer_filter=args.pointer_filter, anchor=anchor,
                    map_pointer_float=calibration.map_pointer_float, palm_calibration=calibration,
                    button_snap=snap, snap_drag_aim=snap_drag_aim)
    return config, calibration, fsm


def run_session(args, journal, summary, metrics):
    config, calibration, fsm = new_run(args, metrics)
    with ExitStack() as stack:
        if fsm.button_snap is not None:
            snap = fsm.button_snap
            summary.update(button_snap_settings=asdict(snap.settings),
                           button_discovery_settings=asdict(snap.discovery.settings))
            queries = stack.enter_context((args.out / "button_queries.jsonl").open("w", encoding="utf-8"))

            def report(row):
                queries.write(json.dumps(row, default=asdict) + "\n")
                queries.flush()

            snap.discovery.report = report
            stack.enter_context(snap.discovery)
        _run_session(args, journal, summary, fsm, config, calibration)


def _run_session(args, journal, summary, fsm, config, calibration):
    from handmouse.pointer_filter import AdaptiveSettings, PalmSettings

    pose_model = None
    if args.pose_model is not None:
        from handmouse.pose_model import load_model

        pose_model = load_model(args.pose_model)
        summary.update(pose_model=str(args.pose_model), pose_threshold=pose_model.threshold,
                       pose_margin=pose_model.margin)
    if args.camera is None:
        args.camera = config["camera"]["index"]
    if args.backend is None:
        args.backend = config["camera"]["backend"]
    summary["camera_index"] = args.camera
    summary.update(config=config, calibration=asdict(calibration),
                   adaptive_settings=asdict(AdaptiveSettings.from_config(config["pointer"].get("adaptive", {}))))
    if args.pointer_filter == "palm":
        summary["palm_settings"] = asdict(PalmSettings.from_config(config["pointer"].get("palm", {})))
    if fsm.anchor is not None:
        summary["anchor_settings"] = asdict(fsm.anchor.settings)
    backend = DryRunBackend() if args.dry_run else Win32Backend()
    output = MouseOutput(backend, journal.send)
    # The FSM's independent timer owns 180 ms loss handling. The original S2 watchdog
    # remains an independent fallback if the runtime or its FSM dispatcher stalls.
    fallback_seconds = 0.300
    summary["safety_watchdog_seconds"] = fallback_seconds
    with SafetyController(output, watchdog_seconds=fallback_seconds, on_state=journal.safety) as safety:
        session = DirectSession(fsm, safety, journal)
        stop = Event()
        timer_error = []

        def tick():
            try:
                while not stop.wait(0.010):
                    session.tick()
            except Exception as error:
                timer_error.append(error)
                safety.emergency_stop()

        timer = Thread(target=tick, name="gesture-clock", daemon=True)
        timer.start()
        try:
            if args.arm_dry_run:
                run_camera(args, config, calibration, session, journal, summary, None, pose_model)
            else:
                with GlobalHotkeys(safety) as hotkeys:
                    run_camera(args, config, calibration, session, journal, summary, hotkeys, pose_model)
            if timer_error:
                raise timer_error[0]
        finally:
            safety.close()
            stop.set()
            timer.join()
            summary["final_system_held"] = list(safety.held)
            if safety.held:
                raise RuntimeError("input cleanup left an owned mouse button")


def arguments(argv):
    from handmouse.features import DEFAULT_CONFIG
    from handmouse.vision import DEFAULT_MODEL_PATH

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="log events without sending them")
    mode.add_argument("--live", action="store_true", help="use the Stage 2 Windows backend")
    parser.add_argument("--strategy", choices=("direct", "anchor", "prefreeze"), default="direct")
    parser.add_argument("--pointer-filter", choices=("ema", "adaptive", "palm"), default="ema",
                        help="ema is the original 110 ms baseline; palm separates palm and fingertip movement")
    parser.add_argument("--hover-lock", action="store_true", help="briefly freeze a steady pointer for pinching")
    parser.add_argument("--button-snap", action="store_true", help="attract a slow pointer to a verified Windows button")
    parser.add_argument("--uia-diagnostics", action="store_true", help="record UIA query phases and candidate names with button snap")
    parser.add_argument("--out", type=Path, required=True, help="new output directory for this run_id")
    parser.add_argument("--calibration", type=Path, default=Path("configs/calibration.json"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--pose-model", type=Path, help="opt in to S4 static V/palm mode candidates from a NumPy export")
    parser.add_argument("--camera", type=int)
    parser.add_argument("--hand-candidates", type=int, choices=(1, 2), default=2,
                        help="maximum tracked hands; 1 reduces inference work during a single-hand session")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf", "any"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seconds", type=float, help="optional duration in seconds")
    parser.add_argument("--stop-file", type=Path, help="end the session safely when this file appears")
    parser.add_argument("--uncalibrated", action="store_true", help="use a synthetic mapping for dry diagnostics")
    parser.add_argument("--arm-dry-run", action="store_true", help="arm a bounded log-only diagnostic on startup")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--pointer-study", action="store_true", help="display historical timed S3 targets in dry-run")
    study.add_argument("--pointer-short-study", action="store_true", help="run gated S3 aiming-only cues in dry-run")
    args = parser.parse_args(argv)
    if ((args.camera is not None and args.camera < 0)
            or (args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0))):
        parser.error("camera index must be nonnegative and duration must be positive and finite")
    if (args.uncalibrated or args.arm_dry_run) and not args.dry_run:
        parser.error("the diagnostic options require --dry-run")
    if args.arm_dry_run and args.seconds is None:
        parser.error("--arm-dry-run requires --seconds")
    if (args.pointer_study or args.pointer_short_study) and (
        not args.dry_run or args.headless or args.hover_lock or args.arm_dry_run
    ):
        parser.error("the pointer studies require a windowed dry-run with hover lock and auto-arm off")
    if args.pointer_short_study and args.uncalibrated:
        parser.error("--pointer-short-study requires the fixed operator calibration")
    if args.strategy != "direct" and args.hover_lock:
        parser.error("hover lock requires the direct strategy")
    if args.button_snap and (args.hover_lock or args.pointer_study or args.pointer_short_study):
        parser.error("button snap cannot be combined with hover lock or the pointing studies")
    return args


def main(argv=None):
    args = arguments(argv)
    try:
        args.out.mkdir(parents=True)
    except OSError as error:
        print(f"Cannot create a new run directory: {error}", file=sys.stderr)
        return 1
    started = monotonic_ns()
    summary = dict(
        started_at=datetime.now().astimezone().isoformat(), monotonic_start_ns=started,
        mode="camera_dry_run" if args.dry_run else "camera_live", strategy=args.strategy, hover_lock=args.hover_lock,
        button_snap=args.button_snap,
        pointer_study=args.pointer_study, pointer_short_study=args.pointer_short_study,
        pointer_filter=args.pointer_filter,
        config_path=str(args.config), calibration_path=None if args.uncalibrated else str(args.calibration),
        calibration_source="diagnostic_synthetic" if args.uncalibrated else "operator",
        model_path=str(args.model), camera_index=args.camera, hand_candidates=args.hand_candidates,
        status="completed",
    )
    exit_code = 0
    with (args.out / "frames.csv").open("w", newline="", encoding="utf-8") as frames, (
        args.out / "events.csv"
    ).open("w", newline="", encoding="utf-8") as events:
        journal = None
        try:
            set_per_monitor_v2()
            metrics = DoubleClickMetrics.windows()
            journal = RunJournal(frames, events, metrics)
            summary["windows_metrics"] = asdict(metrics)
            run_session(args, journal, summary, metrics)
        except KeyboardInterrupt:
            summary.update(status="interrupted", stop_reason="keyboard_interrupt")
            exit_code = 130
        except Exception as error:
            traceback.print_exc()
            summary.update(status="error", error=f"{type(error).__name__}: {error}")
            exit_code = 1
        if journal is not None:
            summary.update(frame_counts=dict(journal.frame_counts), event_counts=dict(journal.event_counts),
                           safety_counts=dict(journal.trigger_counts))
    summary.update(finished_at=datetime.now().astimezone().isoformat(), monotonic_end_ns=monotonic_ns(),
                   exit_code=exit_code)
    text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
