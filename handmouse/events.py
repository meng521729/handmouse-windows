from dataclasses import dataclass
from enum import StrEnum


class Kind(StrEnum):
    MOVE = "move"
    DOWN = "down"
    UP = "up"
    WHEEL = "wheel"
    HWHEEL = "hwheel"


class Button(StrEnum):
    L = "L"
    R = "R"
    M = "M"
    X1 = "X1"
    X2 = "X2"


@dataclass(frozen=True, slots=True)
class MouseEvent:
    """One logical action at a physical desktop pixel, timestamped at submission."""

    seq: int
    monotonic_ns: int
    kind: Kind
    x: int
    y: int
    button: Button | None = None
    delta: int | None = None

    def __post_init__(self) -> None:
        if type(self.x) is not int or type(self.y) is not int:
            raise ValueError("mouse coordinates must be integer physical pixels")
        if not isinstance(self.kind, Kind):
            raise ValueError("expected a mouse event kind")
        edge = self.kind in (Kind.DOWN, Kind.UP)
        wheel = self.kind in (Kind.WHEEL, Kind.HWHEEL)
        if edge and not isinstance(self.button, Button):
            raise ValueError("button edges require one of the five mouse buttons")
        if not edge and self.button is not None:
            raise ValueError("only button edges carry a button")
        if wheel and (type(self.delta) is not int or not -32768 <= self.delta <= 32767 or not self.delta):
            raise ValueError("wheel delta must be a nonzero signed 16-bit integer")
        if not wheel and self.delta is not None:
            raise ValueError("only wheel events carry a delta")
