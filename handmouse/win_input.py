import ctypes as ct
import sys
from ctypes import wintypes as wt
from dataclasses import dataclass
from time import monotonic_ns
from typing import Callable, Protocol

from handmouse.events import Button, Kind, MouseEvent


ULONG_PTR = ct.c_size_t


class MOUSEINPUT(ct.Structure):
    _fields_ = [
        ("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
        ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ct.Structure):
    _fields_ = [
        ("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
        ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ct.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class InputData(ct.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ct.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", wt.DWORD), ("data", InputData)]


BUTTON_FLAGS = {
    Button.L: (0x0002, 0x0004, 0),
    Button.R: (0x0008, 0x0010, 0),
    Button.M: (0x0020, 0x0040, 0),
    Button.X1: (0x0080, 0x0100, 1),
    Button.X2: (0x0080, 0x0100, 2),
}


def _user32():
    if sys.platform != "win32":
        raise OSError("the live input backend requires Windows")
    return ct.WinDLL("user32", use_last_error=True)


def set_per_monitor_v2() -> None:
    user32 = _user32()
    user32.SetProcessDpiAwarenessContext.argtypes = (wt.HANDLE,)
    user32.SetProcessDpiAwarenessContext.restype = wt.BOOL
    user32.GetThreadDpiAwarenessContext.argtypes = ()
    user32.GetThreadDpiAwarenessContext.restype = wt.HANDLE
    user32.AreDpiAwarenessContextsEqual.argtypes = (wt.HANDLE, wt.HANDLE)
    user32.AreDpiAwarenessContextsEqual.restype = wt.BOOL
    context = wt.HANDLE(-4)
    if not user32.SetProcessDpiAwarenessContext(context):
        error = ct.get_last_error()
        current = user32.GetThreadDpiAwarenessContext()
        if not user32.AreDpiAwarenessContextsEqual(current, context):
            raise ct.WinError(error)


def virtual_desktop() -> tuple[int, int, int, int]:
    user32 = _user32()
    user32.GetSystemMetrics.argtypes = (ct.c_int,)
    user32.GetSystemMetrics.restype = ct.c_int
    left, top, width, height = (user32.GetSystemMetrics(metric) for metric in (76, 77, 78, 79))
    if width <= 0 or height <= 0:
        raise OSError(f"invalid virtual desktop: {(left, top, width, height)}")
    return left, top, width, height


def event_tag(seq: int) -> int:
    # This desktop delivered only the low 32 bits of SendInput mouse metadata.
    return 0x52000000 | (seq & 0x00FFFFFF)


def _absolute(pixel: int, origin: int, span: int) -> int:
    offset = min(max(pixel - origin, 0), span - 1)
    return (2 * offset + 1) * 65536 // (2 * span)


class Backend(Protocol):
    def send(self, event: MouseEvent) -> tuple[int | None, int | None]: ...


class DryRunBackend:
    def send(self, event: MouseEvent) -> tuple[None, None]:
        return None, None


class Win32Backend:
    def __init__(self) -> None:
        set_per_monitor_v2()
        self.user32 = _user32()
        self.user32.SendInput.argtypes = (wt.UINT, ct.POINTER(INPUT), ct.c_int)
        self.user32.SendInput.restype = wt.UINT
        self.user32.GetCursorPos.argtypes = (ct.POINTER(wt.POINT),)
        self.user32.GetCursorPos.restype = wt.BOOL
        expected_size = 40 if ct.sizeof(ULONG_PTR) == 8 else 28
        if ct.sizeof(INPUT) != expected_size:
            raise RuntimeError(f"unexpected Win32 INPUT size: {ct.sizeof(INPUT)}")

    @property
    def desktop(self) -> tuple[int, int, int, int]:
        return virtual_desktop()

    def cursor(self) -> tuple[int, int]:
        point = wt.POINT()
        if not self.user32.GetCursorPos(ct.byref(point)):
            raise ct.WinError(ct.get_last_error())
        return point.x, point.y

    def _insert(self, *items: INPUT) -> tuple[int, int | None]:
        buffer = (INPUT * len(items))(*items)
        ct.set_last_error(0)
        count = self.user32.SendInput(len(buffer), buffer, ct.sizeof(INPUT))
        return count, None if count == len(buffer) else ct.get_last_error()

    def send(self, event: MouseEvent) -> tuple[int, int | None]:
        mouse = MOUSEINPUT(dwExtraInfo=event_tag(event.seq))
        if event.kind == Kind.MOVE:
            left, top, width, height = self.desktop
            mouse.dx = _absolute(event.x, left, width)
            mouse.dy = _absolute(event.y, top, height)
            mouse.dwFlags = 0x0001 | 0x4000 | 0x8000  # MOVE | VIRTUALDESK | ABSOLUTE
        elif event.kind in (Kind.DOWN, Kind.UP):
            down, up, mouse.mouseData = BUTTON_FLAGS[event.button]
            mouse.dwFlags = down if event.kind == Kind.DOWN else up
        else:
            mouse.dwFlags = 0x0800 if event.kind == Kind.WHEEL else 0x1000
            mouse.mouseData = event.delta & 0xFFFFFFFF
        return self._insert(INPUT(type=0, mi=mouse))

    def keyboard(self, keys: tuple[int, ...]) -> int:
        """Exercise a registered test hotkey and leave modifiers released."""
        if not keys:
            raise ValueError("a test hotkey must contain at least one key")
        down = [INPUT(type=1, ki=KEYBDINPUT(wVk=key)) for key in keys]
        up = [INPUT(type=1, ki=KEYBDINPUT(wVk=key, dwFlags=0x0002)) for key in reversed(keys)]
        count, _ = self._insert(*down, *up)
        if 0 < count < len(down) + len(up):
            pressed = min(count, len(down)) - max(0, count - len(down))
            self._insert(*up[len(down) - pressed:])
        return count


@dataclass(frozen=True, slots=True)
class SendRecord:
    event: MouseEvent
    case: str
    reason: str
    completed_ns: int
    api_count: int | None
    status: str
    winerror: int | None
    held: tuple[Button, ...]
    detail: str = ""


class MouseOutput:
    """The safety controller serializes access to this sender and its ledger."""

    def __init__(
        self, backend: Backend, on_send: Callable[[SendRecord], None] | None = None,
        *, position: tuple[int, int] | None = None,
    ) -> None:
        self.backend = backend
        self.on_send = on_send
        self.position = position if position is not None else (
            backend.cursor() if isinstance(backend, Win32Backend) else (0, 0)
        )
        self._held: set[Button] = set()
        self._sequence = 0

    @property
    def held(self) -> tuple[Button, ...]:
        return tuple(button for button in Button if button in self._held)

    def send(
        self, kind: Kind, x: int | None = None, y: int | None = None,
        button: Button | None = None, delta: int | None = None, *, case: str, reason: str,
    ) -> SendRecord:
        if (x is None) != (y is None) or (kind == Kind.MOVE and x is None):
            raise ValueError("move requires two physical coordinates")
        point = self.position if x is None else (x, y)
        event = MouseEvent(self._sequence + 1, monotonic_ns(), kind, *point, button, delta)
        self._sequence = event.seq
        count, error, detail = None, None, ""
        if kind == Kind.DOWN and button in self._held:
            status = "duplicate_down"
        elif kind == Kind.UP and button not in self._held:
            status = "unowned_up"
        else:
            try:
                count, error = self.backend.send(event)
            except OSError as exc:
                count, error = 0, getattr(exc, "winerror", None) or exc.errno
                detail = str(exc)
            status = {None: "dry_run", 1: "sent"}.get(count, "failed")
            if status in ("sent", "dry_run"):
                if kind == Kind.DOWN:
                    self._held.add(button)
                elif kind == Kind.UP:
                    self._held.remove(button)
                elif kind == Kind.MOVE:
                    self.position = point
        record = SendRecord(event, case, reason, monotonic_ns(), count, status, error, self.held, detail)
        if self.on_send is not None:
            self.on_send(record)
        return record
