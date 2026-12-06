"""Capture the newest camera image and keep metadata for every read attempt."""

import math
import sys
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, replace

import cv2
from numpy import ndarray


BACKENDS = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}
MAX_CONSECUTIVE_FAILURES = 30
READ_RETRY_SECONDS = 0.05


class CameraError(RuntimeError):
    """The camera could not open or continue capturing."""


@dataclass(frozen=True)
class CaptureSample:
    frame_id: int
    read_started_ns: int
    captured_ns: int
    read_ok: bool
    frame: ndarray | None = None
    error: str | None = None


class LatestCamera:
    def __init__(
        self, index: int, width: int = 640, height: int = 480, fps: int = 30,
        backend: str = "auto",
    ) -> None:
        if backend not in ("auto", *BACKENDS):
            raise ValueError(f"Unknown camera backend: {backend}")
        if index < 0 or min(width, height, fps) <= 0:
            raise ValueError("Camera index must be nonnegative and mode values positive")
        self._backend = backend
        self._condition = threading.Condition()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._done = False
        self._error: str | None = None
        self._pending: list[CaptureSample] = []
        self._latest: tuple[int, ndarray] | None = None
        self._info = {
            "index": index,
            "backend_requested": backend,
            "backend": None,
            "requested": {"width": width, "height": height, "fps": fps},
            "request_accepted": None,
            "reported": None,
            "observed_resolution": None,
            "open_attempts": [],
            "first_read_started_ns": None,
            "in_flight_read": None,
        }

    @property
    def info(self) -> dict:
        with self._condition:
            return deepcopy(self._info)

    @property
    def error(self) -> str | None:
        with self._condition:
            return self._error

    @property
    def running(self) -> bool:
        with self._condition:
            return self._worker is not None and not self._done

    def start(self, timeout: float = 10.0) -> None:
        if self._worker is not None:
            raise RuntimeError("A camera instance can only be started once")
        self._worker = threading.Thread(target=self._run, name="camera-reader", daemon=True)
        self._worker.start()
        if not self._ready.wait(timeout):
            with self._condition:
                self._error = f"Camera {self._info['index']} open timed out after {timeout:g} s"
            self._stop.set()
            raise CameraError(self.error)
        if self.info["backend"] is None:
            raise CameraError(self.error)

    def take(self, timeout: float) -> list[CaptureSample]:
        """Remove accumulated metadata and deliver only the newest successful image."""
        with self._condition:
            self._condition.wait_for(lambda: self._pending or self._done, timeout)
            samples, self._pending = self._pending, []
            if self._latest is not None:
                position, frame = self._latest
                samples[position] = replace(samples[position], frame=frame)
                self._latest = None
            return samples

    def close(self, timeout: float = 3.0) -> None:
        """Stop new reads. The capture thread releases its own OpenCV handle."""
        self._stop.set()
        if self._worker is None:
            return
        self._worker.join(timeout)
        if self._worker.is_alive():
            with self._condition:
                blocked = f"Camera worker did not finish after {timeout:g} s during shutdown"
                self._error = f"{self._error}; {blocked}" if self._error else blocked

    def drain(self) -> list[CaptureSample]:
        """Remove metadata for remaining attempts without sending more images to inference."""
        with self._condition:
            samples, self._pending = self._pending, []
            self._latest = None
            return samples

    def _open(self) -> cv2.VideoCapture:
        settings = {
            "width": cv2.CAP_PROP_FRAME_WIDTH,
            "height": cv2.CAP_PROP_FRAME_HEIGHT,
            "fps": cv2.CAP_PROP_FPS,
        }
        choices = (self._backend,)
        if self._backend == "auto":
            choices = ("dshow", "msmf") if sys.platform == "win32" else ("any",)
        index = self._info["index"]
        for name in choices:
            if self._stop.is_set():
                break
            attempt = {"backend_requested": name, "opened": False, "error": None}
            with self._condition:
                self._info["open_attempts"].append(attempt)
            capture = cv2.VideoCapture()
            keep_capture = False
            try:
                if not capture.open(index, BACKENDS[name]) or not capture.isOpened():
                    with self._condition:
                        attempt["error"] = "OpenCV VideoCapture.open/isOpened returned false"
                    continue
                accepted = {
                    key: bool(capture.set(prop, self._info["requested"][key]))
                    for key, prop in settings.items()
                }
                reported = {}
                for key, prop in settings.items():
                    value = capture.get(prop)
                    reported[key] = value if math.isfinite(value) and value > 0 else None
                backend = capture.getBackendName()
                with self._condition:
                    attempt["opened"] = True
                    self._info.update(backend=backend, request_accepted=accepted, reported=reported)
                keep_capture = True
                return capture
            except cv2.error as exc:
                with self._condition:
                    attempt["error"] = str(exc)
            finally:
                if not keep_capture:
                    capture.release()
        failures = ", ".join(
            f"{attempt['backend_requested']} ({attempt['error']})"
            for attempt in self._info["open_attempts"]
        )
        raise CameraError(f"Camera {index} could not open: {failures or 'capture stopped'}")

    def _read(self, capture: cv2.VideoCapture) -> None:
        frame_id = 0
        consecutive_failures = 0
        while not self._stop.is_set():
            frame_id += 1
            started_ns = time.perf_counter_ns()
            with self._condition:
                if self._info["first_read_started_ns"] is None:
                    self._info["first_read_started_ns"] = started_ns
                self._info["in_flight_read"] = {"frame_id": frame_id, "read_started_ns": started_ns}
            error = None
            try:
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    error = "OpenCV VideoCapture.read returned false or an empty frame"
            except cv2.error as exc:
                error = str(exc)
            captured_ns = time.perf_counter_ns()
            sample = CaptureSample(frame_id, started_ns, captured_ns, error is None, error=error)
            with self._condition:
                self._pending.append(sample)
                self._info["in_flight_read"] = None
                if sample.read_ok:
                    self._latest = (len(self._pending) - 1, frame)
                    height, width = frame.shape[:2]
                    self._info["observed_resolution"] = {"width": width, "height": height}
                self._condition.notify()
            if sample.read_ok:
                consecutive_failures = 0
                continue
            consecutive_failures += 1
            if consecutive_failures == MAX_CONSECUTIVE_FAILURES:
                raise CameraError(f"{consecutive_failures} consecutive camera reads failed: {error}")
            self._stop.wait(READ_RETRY_SECONDS)

    def _run(self) -> None:
        capture = None
        try:
            capture = self._open()
            self._ready.set()
            self._read(capture)
        except (CameraError, cv2.error) as exc:
            with self._condition:
                self._error = self._error or str(exc)
        finally:
            try:
                if capture is not None:
                    capture.release()
            except cv2.error as exc:
                with self._condition:
                    self._error = self._error or f"Camera release failed: {exc}"
            finally:
                with self._condition:
                    self._done = True
                    self._condition.notify_all()
                self._ready.set()
