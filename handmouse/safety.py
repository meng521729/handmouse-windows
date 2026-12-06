import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from threading import Condition, Event, Thread, current_thread
from time import monotonic_ns
from typing import Callable

from handmouse.events import Button, Kind
from handmouse.win_input import MouseOutput, SendRecord, _user32


@dataclass(frozen=True, slots=True)
class StateRecord:
    case: str
    reason: str
    monotonic_ns: int
    state: str
    held: tuple[Button, ...]
    last_heartbeat_ns: int | None


@dataclass(frozen=True, slots=True)
class SafetySnapshot:
    state: str
    generation: int
    changed_ns: int
    held: tuple[Button, ...]


class SafetyController:
    """Serialize sends, stop transitions, and watchdog cleanup on the same lock."""

    def __init__(
        self, output: MouseOutput, *, watchdog_seconds: float = 0.180,
        on_state: Callable[[StateRecord], None] | None = None,
    ) -> None:
        self.output = output
        self.on_state = on_state
        self._watchdog_ns = int(watchdog_seconds * 1_000_000_000)
        if self._watchdog_ns <= 0:
            raise ValueError("watchdog timeout must be positive")
        self._condition = Condition()
        self._state = "paused"
        self._generation = 0
        self._changed_ns = monotonic_ns()
        self._case = "startup"
        self._last_heartbeat_ns = None
        self._record("startup")
        self._watchdog = Thread(target=self._watch, name="mouse-watchdog", daemon=True)
        self._watchdog.start()

    @property
    def state(self) -> str:
        with self._condition:
            return self._state

    @property
    def held(self) -> tuple[Button, ...]:
        with self._condition:
            return self.output.held

    def snapshot(self) -> SafetySnapshot:
        with self._condition:
            return SafetySnapshot(self._state, self._generation, self._changed_ns, self.output.held)

    def set_case(self, case: str) -> None:
        with self._condition:
            self._case = case

    def _record(self, reason: str, when: int | None = None) -> None:
        if self.on_state is not None:
            self.on_state(StateRecord(
                self._case, reason, monotonic_ns() if when is None else when,
                self._state, self.output.held, self._last_heartbeat_ns,
            ))

    def _release(self, reason: str) -> None:
        for button in self.output.held:
            for _ in range(3):
                result = self.output.send(Kind.UP, button=button, case=self._case, reason=reason)
                if result.status != "failed":
                    break
        self._record("cleanup_incomplete" if self.output.held else "cleanup_complete")

    def _disarm(self, state: str, reason: str, when: int | None = None) -> None:
        self._state = state
        self._generation += 1
        self._changed_ns = monotonic_ns() if when is None else when
        self._condition.notify_all()
        try:
            self._record(reason, self._changed_ns)
        finally:
            self._release(reason)

    def _expire(self, now: int) -> None:
        if self._state == "armed" and now - self._last_heartbeat_ns >= self._watchdog_ns:
            self._disarm("paused", "watchdog", now)

    def _watch(self) -> None:
        with self._condition:
            while self._state not in ("closed", "stopped"):
                now = monotonic_ns()
                self._expire(now)
                if self._state == "armed":
                    remaining = self._last_heartbeat_ns + self._watchdog_ns - now
                    self._condition.wait(max(0, remaining) / 1_000_000_000)
                else:
                    self._condition.wait()

    def arm(self, case: str | None = None) -> bool:
        with self._condition:
            if case is not None:
                self._case = case
            self._expire(monotonic_ns())
            if self._state != "paused" or self.output.held:
                self._record("arm_blocked")
                return False
            self._last_heartbeat_ns = monotonic_ns()
            self._state = "armed"
            self._generation += 1
            self._changed_ns = self._last_heartbeat_ns
            self._condition.notify_all()
            self._record("arm", self._changed_ns)
            return True

    def heartbeat(self, *, generation: int | None = None) -> bool:
        with self._condition:
            now = monotonic_ns()
            self._expire(now)
            if self._state != "armed" or (generation is not None and generation != self._generation):
                return False
            self._last_heartbeat_ns = now
            self._condition.notify_all()
            return True

    def emit(
        self, kind: Kind, x: int | None = None, y: int | None = None,
        button: Button | None = None, delta: int | None = None, *, case: str | None = None,
        reason: str = "script", generation: int | None = None,
    ) -> SendRecord | None:
        with self._condition:
            if generation is None and case is not None:
                self._case = case
            self._expire(monotonic_ns())
            if generation is not None and generation != self._generation:
                self._record(f"stale_{kind}")
                return None
            if generation is not None and case is not None:
                self._case = case
            if self._state != "armed":
                self._record(f"blocked_{kind}")
                return None
            record = self.output.send(kind, x, y, button, delta, case=self._case, reason=reason)
            if record.status == "failed":
                self._disarm("paused", "injection_failure")
            return record

    def pause(self, reason: str = "pause") -> None:
        with self._condition:
            if self._state in ("paused", "armed"):
                self._disarm("paused", reason)

    def toggle_pause(self) -> None:
        with self._condition:
            if self._state == "armed":
                self.pause()
            elif self._state == "paused":
                self.arm()

    def emergency_stop(self) -> None:
        with self._condition:
            if self._state not in ("closed", "stopped"):
                self._disarm("stopped", "emergency_stop")

    def close(self) -> None:
        with self._condition:
            if self._state != "closed":
                self._disarm("closed", "exit")
        if current_thread() is not self._watchdog:
            self._watchdog.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class KeyboardData(ct.Structure):
    _fields_ = [("vkCode", wt.DWORD), ("scanCode", wt.DWORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ct.c_size_t)]


class GlobalHotkeys:
    """F8 via RegisterHotKey, Ctrl+Alt+F12 via a shortcut-specific low-level hook."""

    _STOP_MESSAGE = 0x8000 + 12

    def __init__(
        self, controller: SafetyController, on_error: Callable[[Exception], None] | None = None,
        *, on_layer_toggle: Callable[[], None] | None = None,
    ) -> None:
        self.controller = controller
        self.on_error = on_error
        self.on_layer_toggle = on_layer_toggle
        self.layer_hotkey_registered = False
        self.error = None
        self._ready = Event()
        self._thread = Thread(target=self._run, name="mouse-hotkeys", daemon=True)
        self._thread_id = 0

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as exc:
            self.error = exc
            try:
                self.controller.pause("hotkey_error")
            finally:
                if self.on_error is not None:
                    self.on_error(exc)
        finally:
            self._ready.set()

    def _loop(self) -> None:
        user32 = _user32()
        kernel32 = ct.WinDLL("kernel32", use_last_error=True)
        hook_type = ct.WINFUNCTYPE(ct.c_ssize_t, ct.c_int, ct.c_size_t, ct.c_ssize_t)
        declarations = (
            (kernel32.GetCurrentThreadId, (), wt.DWORD),
            (kernel32.GetModuleHandleW, (wt.LPCWSTR,), wt.HMODULE),
            (user32.GetAsyncKeyState, (ct.c_int,), wt.SHORT),
            (user32.PeekMessageW, (ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT), wt.BOOL),
            (user32.GetMessageW, (ct.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT), wt.BOOL),
            (user32.RegisterHotKey, (wt.HWND, ct.c_int, wt.UINT, wt.UINT), wt.BOOL),
            (user32.UnregisterHotKey, (wt.HWND, ct.c_int), wt.BOOL),
            (user32.SetWindowsHookExW, (ct.c_int, hook_type, wt.HMODULE, wt.DWORD), wt.HANDLE),
            (user32.CallNextHookEx, (wt.HANDLE, ct.c_int, ct.c_size_t, ct.c_ssize_t), ct.c_ssize_t),
            (user32.UnhookWindowsHookEx, (wt.HANDLE,), wt.BOOL),
            (user32.PostThreadMessageW, (wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM), wt.BOOL),
        )
        for function, arguments, result in declarations:
            function.argtypes, function.restype = arguments, result
        message = wt.MSG()
        user32.PeekMessageW(ct.byref(message), None, 0, 0, 0)
        self._thread_id = kernel32.GetCurrentThreadId()
        controls, alts = {0x11, 0xA2, 0xA3}, {0x12, 0xA4, 0xA5}
        modifiers = controls | alts
        pressed = {key for key in (0xA2, 0xA3, 0xA4, 0xA5) if user32.GetAsyncKeyState(key) & 0x8000}
        f12_claimed = False

        @hook_type
        def on_keyboard(code, action, address):
            nonlocal f12_claimed
            if code == 0 and action in (0x0100, 0x0101, 0x0104, 0x0105):
                key = ct.cast(address, ct.POINTER(KeyboardData)).contents.vkCode
                down = action in (0x0100, 0x0104)
                if key in modifiers:
                    if down:
                        pressed.add(key)
                    else:
                        pressed.discard(key)
                if key == 0x7B:
                    if down and not f12_claimed and pressed & controls and pressed & alts:
                        f12_claimed = bool(user32.PostThreadMessageW(self._thread_id, self._STOP_MESSAGE, 0, 0))
                    if f12_claimed:
                        if not down:
                            f12_claimed = False
                        return 1
            return user32.CallNextHookEx(None, code, action, address)

        if not user32.RegisterHotKey(None, 1, 0x4000, 0x77):  # MOD_NOREPEAT, VK_F8
            raise ct.WinError(ct.get_last_error())
        try:
            if self.on_layer_toggle is not None:
                self.layer_hotkey_registered = bool(
                    user32.RegisterHotKey(None, 2, 0x4003, 0x78)  # Ctrl+Alt+F9, MOD_NOREPEAT
                )
            hook = user32.SetWindowsHookExW(13, on_keyboard, kernel32.GetModuleHandleW(None), 0)
            if not hook:
                raise ct.WinError(ct.get_last_error())
            try:
                self._ready.set()
                while True:
                    result = user32.GetMessageW(ct.byref(message), None, 0, 0)
                    if result == -1:
                        raise ct.WinError(ct.get_last_error())
                    if result == 0:
                        break
                    if message.message == self._STOP_MESSAGE:
                        self.controller.emergency_stop()
                    elif message.message == 0x0312 and message.wParam == 1:  # WM_HOTKEY
                        self.controller.toggle_pause()
                    elif message.message == 0x0312 and message.wParam == 2 and self.on_layer_toggle:
                        self.on_layer_toggle()
            finally:
                user32.UnhookWindowsHookEx(hook)
        finally:
            if self.layer_hotkey_registered:
                user32.UnregisterHotKey(None, 2)
            user32.UnregisterHotKey(None, 1)

    def __enter__(self):
        self._thread.start()
        if not self._ready.wait(5):
            self.close()
            raise TimeoutError("the global hotkey thread did not become ready")
        if self.error is not None:
            self._thread.join()
            raise self.error
        return self

    def close(self) -> None:
        if self._thread.is_alive() and self._thread_id:
            post = _user32().PostThreadMessageW
            post.argtypes, post.restype = (wt.DWORD, wt.UINT, wt.WPARAM, wt.LPARAM), wt.BOOL
            if not post(self._thread_id, 0x0012, 0, 0) and self._thread.is_alive():  # WM_QUIT
                raise ct.WinError(ct.get_last_error())
            self._thread.join(5)
            if self._thread.is_alive():
                raise TimeoutError("the global hotkey thread did not exit")

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
