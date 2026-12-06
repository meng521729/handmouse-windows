"""Bounded UI Automation discovery outside the gesture and safety dispatch threads."""

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
import json
import msvcrt
import os
from pathlib import Path
from subprocess import CREATE_NO_WINDOW, DEVNULL, PIPE, Popen, TimeoutExpired, run
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic_ns

from handmouse.button_snap import MS, Target
from handmouse.win_input import _user32


@dataclass(frozen=True, slots=True)
class DiscoverySettings:
    refresh_ms: int = 150
    cache_age_ms: int = 450
    query_budget_ms: int = 140
    helper_timeout_ms: int = 550
    timeout_cooldown_ms: int = 2000
    local_verification: bool = True


@dataclass(frozen=True, slots=True)
class VerificationScope:
    point: tuple[int, int]
    radius: int
    keep_bounds: tuple[int, int, int, int] | None

    def covers(self, near):
        if near is None:
            return False
        (x, y), radius = near
        return max(abs(x - self.point[0]), abs(y - self.point[1])) + radius <= self.radius


class WindowsButtons:
    def __init__(self, calibration, *, report=None, settings=DiscoverySettings(), diagnostics=False):
        self.settings = settings
        self.report = report
        self.calibration = calibration
        self.diagnostics = diagnostics
        self.user = user = _user32()
        signatures = {
            "GetForegroundWindow": (wt.HWND,),
            "WindowFromPhysicalPoint": (wt.HWND, wt.POINT),
            "GetAncestor": (wt.HWND, wt.HWND, wt.UINT),
            "IsWindowVisible": (wt.BOOL, wt.HWND),
            "IsWindowEnabled": (wt.BOOL, wt.HWND),
            "GetWindowRect": (wt.BOOL, wt.HWND, ct.POINTER(wt.RECT)),
            "GetWindowThreadProcessId": (wt.DWORD, wt.HWND, ct.POINTER(wt.DWORD)),
            "GetClassNameW": (ct.c_int, wt.HWND, wt.LPWSTR, ct.c_int),
            "GetAsyncKeyState": (wt.SHORT, ct.c_int),
        }
        for name, (restype, *argtypes) in signatures.items():
            function = getattr(user, name)
            function.restype, function.argtypes = restype, argtypes
        self._peek = ct.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        self._peek.argtypes = (wt.HANDLE, wt.LPVOID, wt.DWORD, ct.POINTER(wt.DWORD),
                               ct.POINTER(wt.DWORD), ct.POINTER(wt.DWORD))
        self._peek.restype = wt.BOOL
        self._request = self._snapshot = None
        self._foreground = self._pending = None
        self._epoch = 0
        self._wake, self._stop = Event(), Event()
        self._worker = Thread(target=self._run, name="button-uia", daemon=True)

    def __enter__(self):
        self._worker.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._wake.set()
        self._worker.join(timeout=1)

    def _hit(self, point):
        return self.user.WindowFromPhysicalPoint(wt.POINT(*point)) or 0

    def _rect(self, hwnd):
        rect = wt.RECT()
        if hwnd and self.user.GetWindowRect(hwnd, ct.byref(rect)):
            return rect.left, rect.top, rect.right, rect.bottom
        return None

    def _visible(self, item, root, native_rect):
        if item.hwnd and (not self.user.IsWindowVisible(item.hwnd) or not self.user.IsWindowEnabled(item.hwnd)
                          or self._rect(item.hwnd) != native_rect):
            return False
        # The native hit is checked on every use, including just before Down.
        hit = self._hit(item.point)
        return hit and hit == item.hit_hwnd and self.user.GetAncestor(hit, 2) == root

    def targets(self, *, refresh, near=None, keep=None):
        now = monotonic_ns()
        root = self.user.GetForegroundWindow()
        if root != self._foreground:
            self._foreground = root
            self._epoch += 1
        # A physical mouse selection/drag takes precedence over attraction.
        if refresh and any(self.user.GetAsyncKeyState(key) < 0 for key in (1, 2, 4, 5, 6)):
            self._request = None
            return ()
        if refresh and root:
            scope = None
            if near and self.settings.local_verification:
                # Cover 450 ms of motion at the default 100 px/s acquisition limit.
                scope = VerificationScope(near[0], near[1] + 48, keep.bounds if keep else None)
            self._request = root, now, self._epoch, scope
            self._wake.set()
        else:
            self._request = None
        snapshot = self._snapshot
        if not snapshot:
            return ()
        pending = self._pending
        if pending and now - pending > self.settings.query_budget_ms * MS:
            return ()
        hwnd, epoch, stamp, window_rect, rows, scope = snapshot
        if (root != hwnd or epoch != self._epoch or now - stamp > self.settings.cache_age_ms * MS
                or self._rect(root) != window_rect):
            return ()
        covered = near and (scope is None or scope.covers(near))
        return tuple(item for item, native_rect in rows
                     if (item == keep or (covered and item.distance(near[0]) <= near[1]))
                     and self._visible(item, root, native_rect))

    def _response(self, process, timeout_ms):
        end = monotonic_ns() + timeout_ms * MS
        handle = msvcrt.get_osfhandle(process.stdout.fileno())
        result = bytearray()
        available = wt.DWORD()
        while not self._stop.is_set() and monotonic_ns() < end:
            if not self._peek(handle, None, 0, None, ct.byref(available), None):
                raise OSError("UI Automation helper pipe closed")
            if available.value:
                result.extend(os.read(process.stdout.fileno(), min(available.value, 65536)))
                if result.endswith(b"\n"):
                    return result.decode("utf-8").strip()
                if len(result) > 65536:
                    raise ValueError("oversized UI Automation reply")
            self._stop.wait(.003)
        raise TimeoutError("UI Automation helper exceeded its response budget")

    @staticmethod
    def _compile(exe):
        framework = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319"
        references = [framework / "System.Web.Extensions.dll", *(
            framework / "WPF" / f"{name}.dll" for name in ("UIAutomationClient", "UIAutomationTypes", "WindowsBase")
        )]
        source = Path(__file__).with_name("uia_buttons.cs")
        result = run([str(framework / "csc.exe"), "/nologo", f"/out:{exe}",
                      *(f"/reference:{file}" for file in references), str(source)],
                     capture_output=True, creationflags=CREATE_NO_WINDOW, timeout=5)
        if result.returncode:
            raise ValueError(result.stdout.decode(errors="replace").strip())

    def _window(self, hwnd):
        pid, name = wt.DWORD(), ct.create_unicode_buffer(256)
        if hwnd:
            self.user.GetWindowThreadProcessId(hwnd, ct.byref(pid))
            self.user.GetClassNameW(hwnd, name, len(name))
        return dict(hwnd=hwnd, pid=pid.value, window_class=name.value, rect=self._rect(hwnd))

    def _helper_trace(self, process):
        available = wt.DWORD()
        handle = msvcrt.get_osfhandle(process.stderr.fileno())
        if not self._peek(handle, None, 0, None, ct.byref(available), None) or not available.value:
            return []
        lines = os.read(process.stderr.fileno(), min(available.value, 4096)).decode("ascii", "replace")
        trace = []
        for line in lines.splitlines():
            fields = line.split()
            if len(fields) == 6 and all(field.isdecimal() for field in fields[1:]):
                phase, elapsed, count, eligible, clickable, checked = fields
                trace.append(dict(phase=phase, elapsed_us=int(elapsed), count=int(count),
                                  eligible=int(eligible), clickable=int(clickable), checked=int(checked)))
        return trace

    def _query(self, process, root, scope, diagnostic):
        window_rect = self._rect(root)
        parts = [root]
        if scope is not None:
            parts.extend((*scope.point, scope.radius))
            parts.extend(scope.keep_bounds or ())
        process.stdin.write((" ".join(map(str, parts)) + "\n").encode("ascii"))
        process.stdin.flush()
        reply = json.loads(self._response(process, self.settings.helper_timeout_ms))
        if diagnostic is not None:
            diagnostic.update(reply_ms=(monotonic_ns() - self._pending) / MS, candidates=[],
                              observed=reply.get("observed", []))
        if "error" in reply:
            raise ValueError(reply["error"])
        rows = []
        for row in reply["items"]:
            point = tuple(map(int, row["point"]))
            x, y = point
            bounds = tuple(row["bounds"])
            left, top, right, bottom = bounds
            if not (left <= x < right and top <= y < bottom and self.calibration.clamp_pointer(point) == point):
                continue
            item = Target((root, *row["key"]), bounds, point, row["hwnd"], self._hit(point))
            native_rect = self._rect(item.hwnd)
            if self._visible(item, root, native_rect):
                rows.append((item, native_rect))
        if diagnostic is not None:
            accepted = {item.key for item, _ in rows}
            diagnostic["candidates"] = [dict(row, native_verified=(root, *row["key"]) in accepted)
                                        for row in reply["items"]]
        if self.user.GetForegroundWindow() != root or self._rect(root) != window_rect:
            return None
        return window_rect, tuple(rows)

    @staticmethod
    def _close(process):
        if process:
            with process:
                if process.poll() is None:
                    process.kill()

    def _run(self):
        with TemporaryDirectory(prefix="handmouse-uia-") as temporary:
            self._poll(Path(temporary) / "uia_buttons.exe")

    def _poll(self, exe):
        process = None
        next_query = 0
        timed_out_window = None
        retry_after = 0
        helper = None
        try:
            while not self._stop.is_set():
                self._wake.wait(.030)
                self._wake.clear()
                now = monotonic_ns()
                request = self._request
                if not request or now < next_query or now - request[1] > 100 * MS:
                    continue
                root, _, epoch, scope = request
                if root == timed_out_window and now < retry_after:
                    continue
                if not process:
                    started = monotonic_ns()
                    startup = dict(start_window=self._window(root), startup_phase="compile") if self.diagnostics else None
                    try:
                        needs_compile = not exe.is_file()
                        if needs_compile:
                            self._compile(exe)
                        launch = monotonic_ns()
                        if startup is not None:
                            startup.update(startup_phase="spawn", compile_ms=(launch - started) / MS)
                        command = [str(exe), "--diagnostics"] if self.diagnostics else [str(exe)]
                        process = Popen(command, stdin=PIPE, stdout=PIPE, stderr=PIPE if self.diagnostics else DEVNULL,
                                        creationflags=CREATE_NO_WINDOW)
                        spawned = monotonic_ns()
                        if startup is not None:
                            startup.update(startup_phase="ready", pid=process.pid, spawn_ms=(spawned - launch) / MS)
                        if self._response(process, 5000) != "ready":
                            raise ValueError("UI Automation helper did not initialize")
                        if self.diagnostics:
                            helper = dict(pid=process.pid, compiled=needs_compile,
                                          compile_ms=(launch - started) / MS,
                                          spawn_ms=(spawned - launch) / MS,
                                          ready_ms=(monotonic_ns() - spawned) / MS)
                    except (OSError, ValueError, KeyError, TimeoutExpired) as error:
                        if not self._stop.is_set():
                            self._record(root, started, "startup_error", (), str(error), startup)
                        self._close(process)
                        process = None
                        next_query = monotonic_ns() + 1000 * MS
                    continue
                started = monotonic_ns()
                self._pending = started
                next_query = started + self.settings.refresh_ms * MS
                diagnostic = (dict(start_window=self._window(root), helper=helper, scope=scope,
                                   foreground_at_dispatch=self.user.GetForegroundWindow())
                              if self.diagnostics else None)
                close_helper = False
                targets, detail = (), ""
                try:
                    query = self._query(process, root, scope, diagnostic)
                    done = monotonic_ns()
                    if self._stop.is_set():
                        break
                    if done - started > self.settings.query_budget_ms * MS:
                        self._snapshot = None
                        status = "over_budget"
                    elif query and epoch == self._epoch:
                        window_rect, rows = query
                        self._snapshot = root, epoch, done, window_rect, rows, scope
                        status, targets = "ok", tuple(item for item, _ in rows)
                    else:
                        self._snapshot = None
                        status = "window_changed"
                except (OSError, ValueError) as error:
                    self._snapshot = None
                    if isinstance(error, TimeoutError):
                        timed_out_window = root
                        retry_after = monotonic_ns() + self.settings.timeout_cooldown_ms * MS
                    status = "timeout" if isinstance(error, TimeoutError) else "error"
                    detail = str(error)
                    close_helper = isinstance(error, OSError)
                finally:
                    self._pending = None
                if not self._stop.is_set():
                    if diagnostic is not None:
                        diagnostic.update(end_window=self._window(self.user.GetForegroundWindow()),
                                          helper_trace=self._helper_trace(process))
                    self._record(root, started, status, targets, detail, diagnostic)
                if close_helper:
                    self._close(process)
                    process = None
        finally:
            self._close(process)

    def _record(self, root, started, status, targets, detail="", diagnostic=None):
        if self.report:
            row = dict(foreground=root, started_ns=started, duration_ms=(monotonic_ns() - started) / MS,
                       status=status, targets=targets, detail=detail)
            if diagnostic is not None:
                row["diagnostics"] = diagnostic
            self.report(row)
