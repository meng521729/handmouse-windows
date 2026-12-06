"""Camera-to-Windows realtime entry point with independent input, preview, and logging."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import lru_cache
from hashlib import file_digest
import json
from math import dist
import os
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue
import sys
from threading import Event, Thread
from time import monotonic, monotonic_ns

import cv2
import numpy as np

from handmouse.calibrate import primary_screen
from handmouse.camera import LatestCamera
from handmouse.events import Kind
from handmouse.features import Calibration, HAND_LABELS, Point, Screen, hand_features, load_config
from handmouse.gestures import mode_candidates
from handmouse.palm_gestures import grip_pose, wide_palm
from handmouse.pose_model import PALM_LABELS, load_model
from handmouse.realtime_control import MS, RealtimeControl, RealtimeSettings
from handmouse.safety import GlobalHotkeys, SafetyController
from handmouse.vision import DEFAULT_MODEL_PATH, HandTracker, draw_landmarks
from handmouse.win_input import DryRunBackend, MouseOutput, Win32Backend, virtual_desktop


ROOT = Path(__file__).resolve().parents[1]
PERSONAL = ROOT / "configs/calibration.local.json"
DEFAULT_PALM_MODEL = ROOT / "models/palm_gestures.npz"
TITLE = "Hand Mouse | Realtime"


class Journal:
    """The input and hotkey threads only enqueue. Landmark diagnostics have a bounded queue."""

    def __init__(self, destination):
        self.destination = destination
        self.frames = Queue(maxsize=128)
        self.events = SimpleQueue()
        self.stop = Event()
        self.dropped = 0
        self.error = None
        self.worker = Thread(target=self.write, name="realtime-journal", daemon=True)

    def frame(self, row):
        try:
            self.frames.put_nowait(row)
        except Full:
            self.dropped += 1

    def event(self, category, row):
        self.events.put((category, row))

    def write(self):
        try:
            with (self.destination / "frames.jsonl").open("w", encoding="utf-8") as frames, (
                self.destination / "events.jsonl"
            ).open("w", encoding="utf-8") as events:
                while not self.stop.is_set() or not self.events.empty() or not self.frames.empty():
                    try:
                        category, event = self.events.get_nowait()
                        events.write(json.dumps({"type": category, **asdict(event)}) + "\n")
                    except Empty:
                        pass
                    try:
                        row = self.frames.get(timeout=.015)
                        frames.write(json.dumps(row) + "\n")
                    except Empty:
                        pass
        except OSError as error:
            self.error = str(error)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join(3)
        if self.worker.is_alive():
            self.error = "journal shutdown timed out"


class AsyncTargets:
    """Poll existing Windows discovery and its native hit checks away from input dispatch."""

    def __init__(self, source):
        self.source = source
        self.request = self.result = None
        self.error = None
        self.stop = Event()
        self.worker = Thread(target=self.poll, name="realtime-uia-cache", daemon=True)

    def targets(self, *, refresh, near=None, keep=None):
        self.request = refresh, near, keep
        cached = self.result
        if not cached:
            return ()
        published, location, targets = cached
        if monotonic_ns() - published > 85 * MS:
            return ()
        if near and location and max(abs(a - b) for a, b in zip(near[0], location[0])) > 12:
            return ()
        return tuple(t for t in targets if t == keep or (near and t.distance(near[0]) <= near[1]))

    def poll(self):
        while not self.stop.wait(.022):
            request = self.request
            if request is not None:
                refresh, near, keep = request
                try:
                    targets = self.source.targets(refresh=refresh, near=near, keep=keep)
                except Exception as error:
                    self.error = f"{type(error).__name__}: {error}"
                    self.result = None
                    return
                self.result = monotonic_ns(), near, targets

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.worker.join(.2)


@dataclass(frozen=True, slots=True)
class Detection:
    frame_id: int
    captured: int
    started: int
    finished: int
    read_ms: float
    skipped_reads: int
    failed_reads: int
    size: tuple[int, int]
    candidates: tuple
    inference_ms: float | None
    image: np.ndarray | None


@dataclass(frozen=True, slots=True)
class Display:
    status: str = "paused"
    layer: str = "normal"
    position: Point | None = None
    held: str = ""
    reason: str = "waiting camera"
    dragging: bool = False
    pose: str = ""
    scroll_axis: Kind | None = None


def calibrated_for_capture(calibration, size):
    width, height = size
    previous_w, previous_h = calibration.capture_size
    if abs(width / height - previous_w / previous_h) <= .015:
        return replace(calibration, capture_size=size), False
    # A different aspect can also mean a different field of view. Use a temporary
    # comfort region until the operator measures these three points in the new mode.
    return replace(calibration, capture_size=size, bounds=(.18, .19, .82, .76), center=(.50, .46)), True


def send_actions(safety, actions, source, generation):
    for action in actions:
        point = action.point or (None, None)
        backend = safety.output.backend
        tolerance = 0 if action.reason.startswith("palm_double_") or action.reason == "fist_click" else 2
        if (action.kind == Kind.DOWN and action.point is not None and isinstance(backend, Win32Backend)
                and dist(backend.cursor(), point) > tolerance):
            # The physical mouse can move independently of the last successful Move.
            positioned = safety.emit(Kind.MOVE, *point, case=source, reason="restore_press_anchor",
                                     generation=generation)
            if positioned is None or positioned.status != "sent":
                return False
        result = safety.emit(action.kind, *point, action.button, action.delta,
                             case=source, reason=action.reason, generation=generation)
        if result is None or result.status == "failed":
            return False
        if result.status not in ("sent", "dry_run"):
            safety.pause(f"ledger_{result.status}")
            return False
    return True


class Runtime:
    def __init__(self, args, config, calibration, journal, safety, snap):
        self.args, self.config = args, config
        self.cal, self.journal, self.safety, self.snap = calibration, journal, safety, snap
        self.pose_model = load_model(args.pose_model, labels=PALM_LABELS) if args.pose_model else None
        cameras = config["camera"]
        self.camera = LatestCamera(args.camera if args.camera is not None else cameras["index"],
                                   cameras["width"], cameras["height"], cameras["fps"],
                                   args.camera_backend or cameras["backend"])
        self.stop, self.update = Event(), Event()
        self.layer_requests = SimpleQueue()
        self.double_click_limit_ms = 500
        if args.palm_only and args.live and isinstance(safety.output.backend, Win32Backend):
            from handmouse.run import DoubleClickMetrics
            self.double_click_limit_ms = DoubleClickMetrics.windows().time_ms
        self.latest = self.control_calibration = None
        self.display = Display()
        self.error = None
        self.stats = dict(inferred=0, skipped_reads=0, failed_reads=0, skipped_inference=0)
        self.aspect_fallback = False
        self.vision = Thread(target=self.capture, name="realtime-vision", daemon=True)
        self.control = Thread(target=self.dispatch, name="realtime-input", daemon=True)

    def request_layer_toggle(self):
        snapshot = self.safety.snapshot()
        if snapshot.state == "armed" and not snapshot.held:
            self.layer_requests.put(snapshot.generation)
            self.update.set()

    def observation_features(self, observation, size, *, classify):
        hand = hand_features(observation.landmarks, observation.handedness, *size, self.config["geometry"])
        if self.pose_model is None or not classify or hand is None or hand.handedness != self.cal.handedness:
            return hand, None
        try:
            prediction = self.pose_model.predict(observation.landmarks, image_size=size)
        except ValueError:
            return replace(hand, palm_label="rejected"), None
        return replace(hand, palm_label=prediction.label if prediction.accepted else "rejected"), prediction

    def capture(self):
        try:
            with HandTracker(self.args.model, video=self.args.vision_mode == "video",
                             num_hands=self.args.hand_candidates) as tracker:
                self.camera.start()
                while not self.stop.is_set() and self.camera.running:
                    reads = self.camera.take(.05)
                    sample = next((r for r in reversed(reads) if r.frame is not None), None)
                    failed = sum(not r.read_ok for r in reads)
                    skipped = sum(r.read_ok for r in reads) - (sample is not None)
                    self.stats["failed_reads"] += failed
                    self.stats["skipped_reads"] += skipped
                    if sample is None:
                        continue
                    started = monotonic_ns()
                    observation = tracker.detect(sample.frame, sample.captured_ns // MS) if (
                        self.args.hand_candidates == 1
                    ) else None
                    candidates = ((observation,) if observation.has_hand else ()) if observation is not None else (
                        tracker.detect_candidates(sample.frame, sample.captured_ns // MS))
                    finished = monotonic_ns()
                    inference_ms = (observation.inference_ms if observation is not None else
                                    candidates[0].inference_ms if candidates else None)
                    self.latest = Detection(
                        sample.frame_id, sample.captured_ns, started, finished,
                        (sample.captured_ns - sample.read_started_ns) / MS, skipped, failed,
                        sample.frame.shape[1::-1], candidates, inference_ms,
                        None if self.args.headless else sample.frame,
                    )
                    self.stats["inferred"] += 1
                    self.update.set()
            if self.camera.error:
                raise RuntimeError(self.camera.error)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.safety.pause("vision_error")
            self.stop.set()
            self.update.set()
        finally:
            self.camera.close(timeout=1)

    def dispatch(self):
        generation = frame_id = last_stamp = None
        controller = None
        feedback = None
        processed = 0
        try:
            while not self.stop.is_set():
                self.update.wait(.008 if controller and controller.bridge else .012)
                self.update.clear()
                snapshot = self.safety.snapshot()
                if snapshot.state == "stopped":
                    break
                armed = snapshot.changed_ns if snapshot.state == "armed" else None
                if armed is not None:
                    self.safety.heartbeat(generation=snapshot.generation)
                detection = self.latest
                new = detection is not None and detection.frame_id != frame_id
                if new and (controller is None or detection.size != controller.cal.capture_size):
                    if snapshot.held:
                        self.safety.pause("capture_size_changed")
                        continue
                    calibrated, self.aspect_fallback = calibrated_for_capture(self.cal, detection.size)
                    controller = RealtimeControl(calibrated, pointer_only=self.args.pointer_only,
                                                 palm_only=self.args.palm_only,
                                                 double_click_limit_ms=self.double_click_limit_ms,
                                                 geometry=self.config["geometry"], snap=self.snap)
                    self.control_calibration = calibrated
                    if self.snap:
                        self.snap.calibration = calibrated
                    generation = None
                if controller is None:
                    self.display = Display(status="lost" if armed is not None else "paused", reason="waiting camera")
                    continue
                if snapshot.generation != generation:
                    generation = snapshot.generation
                    controller.reset(armed)
                    feedback = None
                if self.args.palm_only and not self.layer_requests.empty():
                    if self.layer_requests.get_nowait() == generation:
                        controller.toggle_layer()
                now = monotonic_ns()
                if not new:
                    actions = controller.tick(now)
                    sent = send_actions(self.safety, actions, f"tick_after:{frame_id}", generation)
                else:
                    frame_id = detection.frame_id
                    processed += 1
                    observed = tuple(self.observation_features(obs, detection.size, classify=armed is not None)
                                     for obs in detection.candidates)
                    candidates = tuple(hand for hand, _ in observed)
                    actions = controller.step(detection.captured, now, candidates)
                    sent = send_actions(self.safety, actions, f"frame:{frame_id}", generation)
                    selected = controller.hand if controller.visible and controller.last_seen == detection.captured else None
                    v, palm = (False, False)
                    if selected:
                        v, palm = mode_candidates(selected, self.config["geometry"])
                    row = dict(
                        frame=frame_id, captured_ns=detection.captured, step_ns=now,
                        capture_gap_ms=None if last_stamp is None else (detection.captured - last_stamp) / MS,
                        arm_ns=armed, generation=generation, read_ms=detection.read_ms,
                        inference_ms=detection.inference_ms, frame_age_ms=(now - detection.captured) / MS,
                        vision_ms=(detection.finished - detection.started) / MS,
                        queue_ms=(now - detection.finished) / MS, skipped_reads=detection.skipped_reads,
                        failed_reads=detection.failed_reads, candidate_labels=[
                            (item.handedness, item.handedness_score) for item in detection.candidates],
                        selected=selected.handedness if selected else None,
                        distances=selected.thumb_distances if selected else None,
                        palm=selected.palm if selected else None, tip=selected.pointer if selected else None,
                        v_shape=v, palm_shape=palm, pinch_ready=sorted(controller.pinch_ready),
                        status=controller.status, reason=controller.reason, layer=controller.layer,
                        pointer=controller.pointer, free=controller.free, held=controller.held,
                        aim_rejoining=controller.recovery is not None, bridging=controller.bridge is not None,
                        vision_done_ns=detection.finished,
                        actions=[action.kind for action in actions], aspect_fallback=self.aspect_fallback,
                    )
                    if self.args.record_landmarks:
                        row["candidates"] = [asdict(obs) for obs in detection.candidates]
                    if controller.palm_intents and selected and selected.grip:
                        row["palm_gesture"] = dict(open=wide_palm(selected),
                                                   grip=grip_pose(selected, self.config["geometry"]),
                                                   palm_armed=controller.palm_intents.ready,
                                                   fist_armed=controller.palm_intents.fist_ready,
                                                   spread=selected.palm_spread, **asdict(selected.grip))
                        if self.pose_model is not None:
                            prediction = next((pred for hand, pred in observed if hand is selected), None)
                            row["pose_model"] = dict(asdict(prediction) if prediction else {}, selected=selected.palm_label)
                    self.journal.frame(row)
                    last_stamp = detection.captured
                if sent and actions:
                    result = {"palm_double_second": "palm_double_done", "fist_click": "fist_click"}.get(actions[-1].reason)
                    if result:
                        feedback = result, now + 850 * MS
                scroll_axis = None
                if controller.reason == "scroll":
                    previous_axis = self.display.scroll_axis if self.display.reason == "scroll" else None
                    scroll_axis = next((a.kind for a in actions if a.kind in (Kind.WHEEL, Kind.HWHEEL)),
                                       previous_axis)
                reason = controller.reason
                if reason == "aim" and feedback and now < feedback[1]:
                    reason = feedback[0]
                self.display = Display(controller.status, controller.layer, controller.pointer,
                                       controller.held or "", reason,
                                       dragging=controller.drag is not None,
                                       pose=controller.pose[0] if controller.pose else "",
                                       scroll_axis=scroll_axis)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.safety.pause("control_error")
        finally:
            self.safety.pause("control_exit")
            self.stats["dispatched_frames"] = processed
            self.stop.set()

    def __enter__(self):
        self.vision.start()
        self.control.start()
        return self

    def __exit__(self, *_):
        self.safety.pause("exit")
        self.stop.set()
        self.update.set()
        self.control.join(.5)
        self.vision.join(1.5)
        self.stats["worker_shutdown_pending"] = self.vision.is_alive() or self.control.is_alive()
        self.stats["skipped_inference"] = self.stats["inferred"] - self.stats.get("dispatched_frames", 0)


def preview_text(display, *, pointer_only):
    button = {"L": "左键", "R": "右键", "M": "中键", "X1": "后退键", "X2": "前进键"}.get(
        display.held, "按键"
    )
    if display.reason == "waiting camera":
        return "等待相机", "相机就绪后，按 F8 启用" if display.status == "paused" else "相机就绪后开始识别"
    if display.status == "paused":
        return "已暂停", "按 F8 启用鼠标控制" if not pointer_only else "按 F8 开始指向预览"
    if display.status == "lost":
        if display.reason == "waiting_hand":
            return "等待识别", "请将校准用的手放入画面"
        if display.reason == "wrong_hand":
            return "检测到另一只手", "指针停住，等待校准用的手"
        return "暂时丢手", f"指针停住，短暂保持{button}" if display.held else "指针停住，等待重新识别"
    if display.status == "held":
        if display.dragging:
            return "正在拖动", f"按住{button}移动，松开捏合结束拖动"
        return f"{button}已按下", "保持按下，松开捏合释放"
    if display.reason == "scroll":
        if display.scroll_axis == Kind.HWHEEL:
            return "识别到双指", "横向滚动页面"
        if display.scroll_axis == Kind.WHEEL:
            return "识别到双指", "纵向滚动页面"
        return "识别到双指", "移动双指以滚动页面"
    if display.reason == "thumb_scroll":
        return "垂直滚动", "掌心上移向上滚，下移向下滚"
    if display.reason == "palm_double_done":
        return "已双击", "已在瞄准点完成左键双击"
    if display.reason == "palm_double_pending":
        return "正在双击", "保持瞄准位置"
    if display.reason == "palm_candidate":
        return "识别到张掌", "确认后在瞄准点双击"
    if display.reason == "fist_candidate":
        return "识别到握拳", "确认后在瞄准点右击"
    if display.reason == "fist_click":
        return "已右击", "松拳后可再次握拳右击"
    if display.reason == "thumb_candidate":
        return "识别到竖拇指", "确认后上下移动掌心可滚动"
    if display.reason == "pinch_prepare":
        return "准备捏合", "锁定瞄准位置，等待按下"
    if display.reason == "layer_changed":
        return "已切换模式", "当前使用扩展键和双轴滚动" if display.layer == "extended" else "当前使用左右键和纵向滚动"
    if display.reason == "snap_target_expired":
        return "吸附目标已失效", "请重新瞄准后捏合"
    if display.reason == "recovered":
        return "已恢复跟踪", "平滑接回指针"
    if display.pose == "scroll":
        return "识别到双指", "正在确认滚动手势，当前仍可指向"
    if display.pose == "layer":
        return "识别到张掌", "保持张掌以切换操作模式"
    return "正在跟踪", "移动预览中的指针" if pointer_only else "移动系统指针"


@lru_cache(maxsize=18)
def _preview_font(size):
    from PIL import ImageFont

    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for filename in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        try:
            return ImageFont.truetype(str(fonts / filename), size)
        except OSError:
            continue
    raise OSError("中文预览需要 Windows 中文字体，如微软雅黑或黑体。")


PREVIEW_PANEL_HEIGHT = 72


@lru_cache(maxsize=48)
def _preview_panel(width, title, action, mode, color):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, PREVIEW_PANEL_HEIGHT), (29, 25, 22))
    draw = ImageDraw.Draw(image)
    for y, size, text, rgb in (
        (7, 18, f"{title}  ·  {mode}", color[::-1]),
        (31, 15, f"当前作用  {action}", (246, 246, 246)),
        (53, 13, "F8 启用/暂停  ·  Ctrl+Alt+F12 急停  ·  Esc 退出", (196, 199, 203)),
    ):
        font = _preview_font(size)
        while size > 10 and draw.textlength(text, font=font) > width - 16:
            size -= 1
            font = _preview_font(size)
        draw.text((8, y), text, fill=rgb, font=font, anchor="lt")
    return np.asarray(image)[:, :, ::-1]


def display_preview(display, detection, cal, *, pointer_only=False, palm_only=False):
    if detection is None or detection.image is None:
        shown = np.zeros((360, 480, 3), dtype=np.uint8)
    elif detection.candidates:
        shown = draw_landmarks(detection.image, detection.candidates[0], mirror=cal.mirror)
    else:
        shown = cv2.flip(detection.image, 1) if cal.mirror else detection.image.copy()
    height, width = shown.shape[:2]
    colors = {"tracking": (170, 236, 90), "held": (50, 210, 253), "lost": (95, 160, 250),
              "paused": (190, 195, 205)}
    status, color = display.status, colors[display.status]
    if display.position is not None:
        s = cal.screen
        x, y = display.position
        top = PREVIEW_PANEL_HEIGHT + 13
        marker = (round(13 + (width - 27) * (x - s.left) / (s.width - 1)),
                  round(top + max(0, height - top - 14) * (y - s.top) / (s.height - 1)))
        cv2.circle(shown, marker, 11, (20, 20, 20), 5, cv2.LINE_AA)
        cv2.drawMarker(shown, marker, color, cv2.MARKER_CROSS, 23, 2, cv2.LINE_AA)
    title, action = preview_text(display, pointer_only=pointer_only)
    mode = "只移动预览" if pointer_only else ("扩展模式" if display.layer == "extended" else "普通模式")
    if palm_only:
        mode = "掌心移动预览" if pointer_only else ("掌心扩展层" if display.layer == "extended" else "掌心普通层")
    shown[:PREVIEW_PANEL_HEIGHT] = _preview_panel(width, title, action, mode, color)[:height]
    cv2.imshow(TITLE, shown)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pointer-only", action="store_true", help="Preview pointing without any OS input.")
    mode.add_argument("--live", action="store_true", help="Enable real Windows mouse control via F8.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--palm-only", action="store_true",
                        help="Aim with the palm center. Live mode adds pinch, wide palm, fist and thumbs-up actions.")
    parser.add_argument("--button-snap", action="store_true")
    parser.add_argument("--record-landmarks", action="store_true")
    parser.add_argument("--camera", type=int)
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"))
    parser.add_argument("--hand-candidates", type=int, choices=(1, 2), default=1)
    parser.add_argument("--vision-mode", choices=("video", "image"), default="video")
    parser.add_argument("--hand", choices=HAND_LABELS, help="Override the native MediaPipe hand label.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    recognition = parser.add_mutually_exclusive_group()
    recognition.add_argument("--pose-model", type=Path, help="Override the four-label palm classifier in live palm mode.")
    recognition.add_argument("--palm-geometry", action="store_true", help="Use the S5 geometry-only palm recognizer.")
    parser.add_argument("--calibration", type=Path, default=PERSONAL)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=0, help="Optional session maximum. Zero means unlimited.")
    parser.add_argument("--primary-monitor", action="store_true", help="Map only to the primary monitor.")
    args = parser.parse_args(argv)
    if args.seconds < 0 or (args.camera is not None and args.camera < 0):
        parser.error("camera and seconds must be nonnegative")
    if args.pointer_only and (args.headless or args.button_snap):
        parser.error("pointer-only mode uses visual preview and no snap")
    if args.palm_only and args.button_snap:
        parser.error("palm-only movement uses free pointing without button snap")
    if args.palm_only and args.live:
        if not args.palm_geometry and args.pose_model is None:
            args.pose_model = DEFAULT_PALM_MODEL
    elif args.pose_model or args.palm_geometry:
        parser.error("--pose-model and --palm-geometry require --live --palm-only")
    return args


def main(argv=None):
    args = arguments(argv)
    stamp = datetime.now().astimezone()
    out = args.out or ROOT / "runs/s5" / f"S5-realtime-{stamp:%Y%m%d-%H%M%S-%f}"
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(run_id=out.name, started_at=stamp.isoformat(), status="error",
                   executable=sys.executable, model=str(args.model.resolve()),
                   vision_backend="MediaPipe Hand Landmarker CPU", worktree=str(ROOT),
                   args={key: str(val) if isinstance(val, Path) else val for key, val in vars(args).items()},
                   settings=asdict(RealtimeSettings()))
    runtime = journal = safety = targets = None
    result = 1
    try:
        summary["source_sha256"] = {}
        for path in (Path(__file__), Path(__file__).with_name("realtime_control.py"),
                     Path(__file__).with_name("palm_gestures.py"), Path(__file__).with_name("features.py"), args.model):
            with path.open("rb") as stream:
                summary["source_sha256"][path.name] = file_digest(stream, "sha256").hexdigest()
        config = load_config(args.config)
        screen = primary_screen()
        if not args.primary_monitor:
            screen = Screen(*virtual_desktop(), screen.dpi_x, screen.dpi_y)
        if args.calibration.is_file():
            cal = replace(Calibration.load(args.calibration), screen=screen)
        elif args.calibration == PERSONAL:
            camera = config["camera"]
            cal = Calibration((camera["width"], camera["height"]), screen, "Right", "Right",
                              camera["mirror"], (.18, .19, .82, .76), (.50, .46))
            print("Personal calibration unavailable. Using provisional comfort bounds.", flush=True)
        else:
            raise FileNotFoundError(args.calibration)
        if args.hand:
            cal = replace(cal, handedness=args.hand)
        summary.update(calibration=cal.as_record(), config=config)
        with ExitStack() as stack:
            journal = stack.enter_context(Journal(out))
            backend = Win32Backend() if args.live else DryRunBackend()
            output = MouseOutput(backend, on_send=lambda row: journal.event("send", row))
            safety = stack.enter_context(SafetyController(output, watchdog_seconds=.3,
                                    on_state=lambda row: journal.event("safety", row)))
            snap = None
            if args.button_snap:
                from handmouse.button_discovery import WindowsButtons
                from handmouse.button_snap import ButtonSnap
                discovery = stack.enter_context(WindowsButtons(cal))
                targets = stack.enter_context(AsyncTargets(discovery))
                snap = ButtonSnap(cal, targets)
            runtime = Runtime(args, config, cal, journal, safety, snap)
            if args.palm_only and args.live:
                summary["palm_recognizer"] = "model" if runtime.pose_model else "geometry"
                if runtime.pose_model:
                    with args.pose_model.open("rb") as stream:
                        digest = file_digest(stream, "sha256").hexdigest()
                    summary["pose_model"] = dict(sha256=digest, labels=runtime.pose_model.labels,
                                                 threshold=runtime.pose_model.threshold, margin=runtime.pose_model.margin)
            layer_toggle = runtime.request_layer_toggle if args.palm_only and args.live else None
            hotkeys = stack.enter_context(GlobalHotkeys(safety, on_layer_toggle=layer_toggle))
            stack.enter_context(runtime)
            print(f"F8 enable/pause | Ctrl+Alt+F12 stop | Logs: {out}", flush=True)
            if layer_toggle:
                summary["palm_layer_hotkey_registered"] = hotkeys.layer_hotkey_registered
                print("掌心实控：拇食捏合左键，主动张掌双击，握拳右击，竖拇指上下滚动。", flush=True)
                print(f"掌心手势识别：{'关键点模型' if runtime.pose_model else '几何规则'}", flush=True)
                print("Ctrl+Alt+F9 切换按键层。" if hotkeys.layer_hotkey_registered
                      else "Ctrl+Alt+F9 已被占用。掌心模式使用普通按键层。", flush=True)
            started = monotonic()
            previous = None
            while not runtime.stop.is_set():
                if hotkeys.error:
                    raise hotkeys.error
                if safety.state == "stopped":
                    summary["stop_reason"] = "emergency_stop"
                    break
                if args.seconds and monotonic() - started >= args.seconds:
                    summary["stop_reason"] = "duration"
                    break
                shown = runtime.display
                status = shown.status, shown.held, shown.layer
                if args.headless:
                    if status != previous:
                        print(" ".join(filter(None, status)), flush=True)
                    runtime.stop.wait(.07)
                else:
                    display_preview(shown, runtime.latest, cal, pointer_only=args.pointer_only, palm_only=args.palm_only)
                    if cv2.waitKey(20) & 0xFF == 27 or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                        summary["stop_reason"] = "preview_closed"
                        break
                previous = status
            if runtime.error:
                raise RuntimeError(runtime.error)
            if safety.state == "stopped":
                summary["stop_reason"] = "emergency_stop"
            elif summary.get("stop_reason") is None:
                summary["stop_reason"] = "control_finished"
        summary["status"] = "completed"
        result = 0
    except KeyboardInterrupt:
        summary.update(status="interrupted", stop_reason="keyboard_interrupt")
        result = 130
    except Exception as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        print(summary["error"], file=sys.stderr)
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        if runtime:
            summary.update(counts=runtime.stats, camera=runtime.camera.info, camera_error=runtime.camera.error,
                           aspect_fallback=runtime.aspect_fallback, used_calibration=(
                               runtime.control_calibration.as_record() if runtime.control_calibration else None))
        if journal:
            summary.update(dropped_diagnostic_frames=journal.dropped, journal_error=journal.error)
        if targets:
            summary["uia_error"] = targets.error
        if safety:
            summary["final_system_held"] = safety.held
        summary["finished_at"] = datetime.now().astimezone().isoformat()
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    sys.exit(main())
