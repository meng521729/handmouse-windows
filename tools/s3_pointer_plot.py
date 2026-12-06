"""Plot paired cursor evidence using the project's OpenCV dependency."""

from math import dist
from pathlib import Path

import cv2
import numpy as np

from tools.s3_pointer_report import MS, center_of, project, read_point, segment_frames


TEXT = (48, 39, 30)
MUTED = (115, 101, 87)
GRID = (225, 218, 208)
RAW = (113, 104, 103)
A = (170, 80, 23)
B = (32, 110, 193)
OBSERVED = (89, 132, 33)


class Figure:
    def __init__(self):
        self.pixels = np.full((865, 1340, 3), (250, 249, 246), dtype=np.uint8)

    def text(self, value, x, y, size=.50, color=TEXT, weight=1):
        cv2.putText(self.pixels, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

    def line(self, left, right, color=GRID, width=1):
        cv2.line(self.pixels, left, right, color, width, cv2.LINE_AA)

    def circle(self, point, radius, color):
        cv2.circle(self.pixels, point, radius, color, -1, cv2.LINE_AA)

    def chart(self, panel, title, unit, series, gap_ms, elapsed, *, references=(), footer="",
              time_label="Capture time from interval start (ms)"):
        outer_x, outer_y = panel
        self.text(title, outer_x, outer_y, .62, TEXT, 2)
        self.text(unit, outer_x, outer_y + 26, .42, MUTED)
        values = [value for points, _ in series for _, value in points if value is not None]
        if not values:
            self.text("No observed samples in this interval", outer_x + 70, outer_y + 150, .55, MUTED)
            return
        scale_values = [*values, *references]
        low, high = min(scale_values), max(scale_values)
        slack = max((high - low) * .09, .4)
        low, high = low - slack, high + slack
        plot_left, plot_top = outer_x + 65, outer_y + 47
        plot_right, plot_bottom = outer_x + 580, outer_y + 250

        def xy(t, value):
            return (round(plot_left + (plot_right - plot_left) * t / max(elapsed, 1)),
                    round(plot_bottom - (plot_bottom - plot_top) * (value - low) / (high - low)))

        for fraction in (0, .25, .50, .75, 1):
            tick = low + (high - low) * fraction
            _, y = xy(0, tick)
            x, _ = xy(elapsed * fraction, low)
            self.line((plot_left, y), (plot_right, y))
            self.line((x, plot_top), (x, plot_bottom))
            self.text(f"{tick:.1f}", outer_x, y + 5, .39, MUTED)
            self.text(f"{elapsed * fraction:.0f}", x - 14, plot_bottom + 19, .39, MUTED)
        for reference in references:
            _, y = xy(0, reference)
            for x in range(plot_left, plot_right, 12):
                self.line((x, y), (min(plot_right, x + 6), y), MUTED)
        for points, color in series:
            previous = None
            for time, value in points:
                if value is not None and 0 <= time <= elapsed:
                    point = xy(time, value)
                    if previous is not None and 0 < time - previous[0] <= gap_ms:
                        self.line(previous[1], point, color, 2)
                    self.circle(point, 2, color)
                    previous = (time, point)
                else:
                    previous = None
        self.text(time_label, plot_left, plot_bottom + 42, .43, MUTED)
        self.text(footer, outer_x, plot_bottom + 65, .43, MUTED)

    def moves(self, panel, traces, anchor, elapsed):
        x, y = panel
        self.text("Move events and unavailable observations", x, y, .62, TEXT, 2)
        first, last = x + 197, x + 580
        for offset, label, policy, key, color in (
            (65, "A replay Move", "A", "replay_move_seq", A),
            (112, "B replay Move", "B", "replay_move_seq", B),
            (159, "Source accepted Move", "A", "recorded_move_seq", OBSERVED),
            (206, "No selected hand", "A", "missing", MUTED),
        ):
            line_y = y + offset
            self.text(label, x, line_y + 4, .43, color)
            self.line((first, line_y), (last, line_y))
            for row in traces[policy]:
                include = row["selected_index"] is None if key == "missing" else row[key] is not None
                if include:
                    where = round(first + (last - first) * ((row["captured_ns"] - anchor) / MS) / max(elapsed, 1))
                    self.line((where, line_y - 10), (where, line_y + 10), color, 1)
        self.text("Ticks use capture time for the joined frame; send clocks are in the CSV.", x, y + 252, .43, MUTED)

    def save(self, path):
        success, encoded = cv2.imencode(".png", self.pixels)
        if not success:
            raise RuntimeError("OpenCV could not encode the comparison figure")
        with Path(path).open("xb") as handle:
            handle.write(encoded.tobytes())


def _legacy_context(rows, max_gap):
    """Show the first continuous AIM output after arming, up to 3 seconds."""
    selected = []
    for row in rows:
        eligible = row["phase"] == "AIM" and row["selected_index"] is not None
        if eligible:
            if selected and (row["captured_ns"] - selected[-1]["captured_ns"]) / MS > max_gap:
                if len(selected) >= 3:
                    break
                selected.clear()
            if selected and row["captured_ns"] - selected[0]["captured_ns"] > 3000 * MS:
                break
            selected.append(row)
        elif selected and row["phase"] is not None:
            if len(selected) >= 3:
                break
            selected.clear()
    return selected


def plot_comparison(path, traces, metrics, segments, evidence, max_gap):
    figure = Figure()
    source_name = {"synthetic_landmark_replay": "SYNTHETIC LANDMARKS",
                   "operator_trace_replay_marked": "OPERATOR CAMERA / MARKED CUES",
                   "operator_trace_replay_unmarked": "OPERATOR CAMERA / EXPLORATORY UNMARKED"}[evidence]
    figure.text(source_name + "   |   OFFLINE LOG BACKEND", 52, 46, .57, B, 2)
    figure.text("Same-frame pointer comparison", 52, 92, 1.15, TEXT, 2)
    for x, color, label in ((53, RAW, "Raw calibrated"), (243, A, "A   EMA 110 ms"),
                            (448, B, "B   speed-adaptive"), (699, OBSERVED, "Recorded source submission")):
        figure.line((x, 123), (x + 23, 123), color, 3)
        figure.text(label, x + 32, 129, .49, color)

    static = next((item for item in segments if item.action == "static" and item.split == "holdout"), None)
    if static is None:
        static = next((item for item in segments if item.action == "static"), None)
    moving = next((item for item in segments if item.action == "fast" and item.split == "holdout"), None)
    if moving is None:
        moving = next((item for item in segments if item.action == "fast"), None)
    context = _legacy_context(traces["A"], max_gap) if not segments else []

    def selected(segment):
        if segment:
            return ({policy: segment_frames(rows, segment) for policy, rows in traces.items()},
                    segment.start + round(segment.settle * MS), (segment.end - segment.start) / MS - segment.settle)
        if not context:
            return {"A": [], "B": []}, 0, 0
        start, end = context[0]["captured_ns"], context[-1]["captured_ns"]
        return ({policy: [row for row in rows if start <= row["captured_ns"] <= end] for policy, rows in traces.items()},
                start, (end - start) / MS)

    held_rows, hold_start, hold_length = selected(static)
    movement, move_start, move_length = selected(moving)

    def trace_series(rows, key, anchor, convert, *, selected_hand=True):
        series = []
        for row in rows:
            value = read_point(row, key) if not selected_hand or row["selected_index"] is not None else None
            series.append(((row["captured_ns"] - anchor) / MS, convert(value) if value is not None else None))
        return series

    static_series = []
    for policy, field, color in (("A", "raw_screen_px", RAW), ("A", "output_px", A), ("B", "output_px", B)):
        rows = held_rows[policy]
        points = [read_point(row, field) for row in rows if row["selected_index"] is not None]
        points = [point for point in points if point is not None]
        if points:
            center = center_of(points)
            convert = (lambda p, c=center: dist(p, c)) if static else (lambda p: p[0])
            static_series.append((trace_series(rows, field, hold_start, convert), color))
    title = f"Static hold  /  {static.key}" if static else "Unmarked trajectory context"
    unit = "Radial distance from each trace's median (physical px)" if static else "Screen horizontal position (physical px)"
    footer = "Each series uses its own 2D median." if static else "First continuous AIM window. No task or target inferred."
    figure.chart((52, 181), title, unit, static_series, max_gap, hold_length, footer=footer)

    if moving and moving.origin and moving.target and dist(moving.origin, moving.target):
        length = dist(moving.origin, moving.target)
        direction = tuple((b - a) / length for a, b in zip(moving.origin, moving.target))
        transform = lambda point: project(point, moving.origin, direction)
        references = tuple(fraction * length for fraction in (.25, .5, .75))
        foot_parts = [f"{row['policy']} {row['p95_delay_ms']:.1f} ms (n={row['paired_crossings']})" for row in metrics
                      if row["phase"] == "ALL" and row["segment_id"] == moving.key and row.get("p95_delay_ms") is not None]
        move_footer = "Paired threshold delay p95: " + (" / ".join(foot_parts) or "no matched crossings")
        move_title, move_unit = f"Fast movement  /  {moving.key}", "Travel along target axis (physical px)"
    else:
        transform = lambda point: point[1]
        references = ()
        move_title, move_unit = "Screen vertical position", "Screen vertical position (physical px)"
        move_footer = "Unmarked capture. Threshold delay omitted."
    projected = [(trace_series(movement[policy], key, move_start, transform, selected_hand=needs_hand), color)
                 for policy, key, color, needs_hand in (("A", "raw_screen_px", RAW, True), ("A", "output_px", A, True),
                                                        ("B", "output_px", B, True),
                                                        ("A", "recorded_move_px", OBSERVED, False))]
    figure.chart((706, 181), move_title, move_unit, projected, max_gap, move_length,
                 references=references, footer=move_footer)

    # Use the same capture window below so camera displacement can be aligned with Move submissions.
    images = [(trace_series(movement["A"], "tip_image_px", move_start, lambda point: point[0]), RAW)]
    figure.chart((52, 531), "Index fingertip before calibration", "Horizontal coordinate in native camera image (px)",
                 images, max_gap, move_length, footer="Native image is kept in capture orientation; preview may be mirrored.")
    figure.moves((706, 531), movement, move_start, move_length)
    figure.save(path)
