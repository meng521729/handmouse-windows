"""Reproducible S3 pointer stress inputs. No camera or system input is used."""

import json
from math import cos, sin


MS = 1_000_000
SEGMENT_FIELDS = (
    "segment_id", "split", "action", "start_ns", "end_ns", "settle_ms",
    "from_x", "from_y", "target_x", "target_y", "radius_px",
)

_HAND = (
    (250, 310), (232, 299), (212, 285), (191, 271), (170, 257),
    (225, 260), (221.64, 235.04), (219.75, 221), (218, 208),
    (250, 260), (252, 247), (258, 252), (257, 268),
    (263, 260), (265, 247), (271, 252), (270, 268),
    (275, 260), (277, 247), (283, 252), (282, 268),
)


def _observation(calibration, point, closed):
    screen = calibration.screen
    width, height = calibration.capture_size
    left, top, right, bottom = calibration.bounds
    x = left + (point[0] - screen.left) / (screen.width - 1) * (right - left)
    y = top + (point[1] - screen.top) / (screen.height - 1) * (bottom - top)
    dx = ((1 - x) if calibration.mirror else x) * width - _HAND[8][0]
    dy = y * height - _HAND[8][1]
    points = list(_HAND)
    if closed:
        points[4] = (points[8][0] + 3, points[8][1])
    return {"handedness": calibration.handedness,
            "landmarks": [((x + dx) / width, (y + dy) / height, 0) for x, y in points]}


def make_fixture(calibration):
    """Center and side holds, signed motions, a one-frame jump and two loss modes."""
    screen = calibration.screen
    cx, cy = screen.left + screen.width // 2, screen.top + screen.height // 2
    center = (cx, cy)
    side = (cx + 0.23 * screen.width, cy - 0.12 * screen.height)
    stride = (61, 59, 64, 56, 62, 60, 57, 63)
    rows, segments = [], []
    now = 1_000_000_000

    def frame(point, *, closed=False, gap_ms=None):
        nonlocal now
        number = len(rows) + 1
        frame_ms = stride[(number - 1) % len(stride)] if gap_ms is None else gap_ms
        now += frame_ms * MS
        observations = [] if point is None else [_observation(calibration, point, closed)]
        rows.append(dict(frame_id=number, read_started_ns=now - frame_ms * MS,
                         captured_ns=now, step_ns=now + 11 * MS, finished_ns=now + 12 * MS,
                         read_ok=1, status="hand" if observations else "no_hand",
                         safety_state="armed", generation=1,
                         candidates_json=json.dumps(observations, separators=(",", ":"))))

    def marked(name, split, action, start, end, *, origin=None, target=None, radius=12, settle=0):
        segments.append(dict(segment_id=name, split=split, action=action, start_ns=start,
                             end_ns=end, settle_ms=settle, from_x=origin[0] if origin else None,
                             from_y=origin[1] if origin else None, target_x=target[0] if target else None,
                             target_y=target[1] if target else None, radius_px=radius))

    def hold(location, split, target, index):
        for _ in range(12):
            frame(target)
        start = now
        while now - start < 4_000 * MS:
            i = len(rows)
            # Rapid sign changes plus modest coherent low-frequency movement.
            jitter_x = (11 + index) * sin(i * 2.09) + 2.8 * sin(i * .16)
            jitter_y = (7 + index / 2) * cos(i * 2.33) + 1.7 * cos(i * .24)
            frame((target[0] + jitter_x, target[1] + jitter_y))
        marked(f"{location}-{index}", split, "static", start, now, target=target, settle=700)

    def movement(name, split, action, source, target, steps):
        for _ in range(15):
            frame(source)
        start = now
        for index in range(1, steps + 18):
            progress = min(index / steps, 1)
            x = source[0] + progress * (target[0] - source[0])
            y = source[1] + progress * (target[1] - source[1])
            frame((x + sin(index * 1.87), y + 0.75 * cos(index * 2.04)))
        marked(name, split, action, start, now, origin=source, target=target,
               radius=4 if action == "slow" else 16)

    for index in range(1, 4):
        part = "dev" if index == 1 else "holdout"
        hold("center", part, center, index)
        hold("side", part, side, index)
    for split, source in (("dev", center), ("holdout", (cx - 90, cy + 88))):
        small = (source[0] + 12, source[1])
        far = (source[0] + 300, source[1] + (0 if split == "dev" else 60))
        movement(f"{split}-slow-out", split, "slow", source, small, 10)
        movement(f"{split}-slow-back", split, "slow", small, source, 10)
        movement(f"{split}-fast-out", split, "fast", source, far, 4)
        movement(f"{split}-fast-back", split, "fast", far, source, 5)

    for _ in range(14):
        frame(center)
    spike_start = now
    spike_frame = len(rows) + 1
    frame((cx + 100, cy - 40))
    for _ in range(13):
        frame(center)
    marked("single-frame-spike", "holdout", "spike", spike_start, now, target=center)

    drag_start = now
    for step in range(5):
        frame((cx + step * 10, cy), closed=True)
    frame(None)
    frame((cx + 80, cy), closed=True)
    for step in range(6):
        frame((cx + 100 + step * 26, cy), closed=True)
    frame((cx + 240, cy))
    frame((cx + 240, cy))
    marked("short-loss-drag", "holdout", "drag", drag_start, now, origin=center,
           target=(cx + 240, cy), radius=25)
    for _ in range(10):
        frame(center)
    long_start = now
    for _ in range(4):
        frame(center, closed=True)
    gap_frame = len(rows) + 1
    frame(center, closed=True, gap_ms=235)
    for _ in range(8):
        frame(center)
    marked("long-gap-held", "holdout", "gap", long_start, now, target=center)

    return rows, segments, {"first_arm_ns": 1_000_000_000, "spike_frame_id": spike_frame,
                            "long_gap_frame_id": gap_frame, "read_cadence_ms_cycle": stride}
