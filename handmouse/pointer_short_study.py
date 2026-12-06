"""Display a fixed, aiming-only operator protocol and log the presented cursor."""

import csv
from dataclasses import dataclass
from time import monotonic_ns


MS = 1_000_000
TARGET_SIZE_PX = 24
PREPARE_MS = 2300
TRIAL_FILE = "短测试次原始.csv"
DISPLAY_FILE = "短测显示.csv"
TRIAL_FIELDS = (
    "trial_id", "action", "status", "prepare_ns", "start_ns", "end_ns",
    "source_x_px", "source_y_px", "target_x_px", "target_y_px", "target_size_px", "tk_version",
)
DISPLAY_FIELDS = (
    "trial_id", "phase", "presented_ns", "frame_id", "captured_ns", "state", "reason", "fresh",
    "pointer_x", "pointer_y", "map_unclipped_x", "map_unclipped_y",
)


@dataclass(frozen=True)
class Trial:
    name: str
    action: str
    source: tuple[int, int]
    target: tuple[int, int]
    active_ms: int


def trial_plan(screen):
    if min(screen.width, screen.height) < 520:
        raise ValueError("the aiming protocol requires at least 520 by 520 physical pixels")
    x, y = (screen.left + screen.width // 2, screen.top + screen.height // 2)
    center = (x, y)
    side = (x + screen.width // 6, y - screen.height // 14)
    return (
        Trial("static-center", "static", center, center, 3900),
        Trial("static-side", "static", side, side, 3900),
        Trial("fine-right", "fine", (x - 6, y - 72), (x + 6, y - 72), 3400),
        Trial("fine-left", "fine", (x + 6, y - 72), (x - 6, y - 72), 3400),
        Trial("fine-down", "fine", (x, y - 6), (x, y + 6), 3400),
        Trial("fast-right", "fast", (x - 150, y + 76), (x + 150, y + 76), 2000),
        Trial("fast-left", "fast", (x + 150, y + 76), (x - 150, y + 76), 2000),
        Trial("point-center", "point", center, center, 3900),
        Trial("point-side", "point", side, side, 3900),
        Trial("point-left", "point", (x - screen.width // 6, y), (x - screen.width // 6, y), 3900),
        Trial("point-lower", "point", (x + screen.width // 10, y + screen.height // 7),
              (x + screen.width // 10, y + screen.height // 7), 3900),
    )


class PointerShortStudy:
    def __init__(self, screen, out):
        import tkinter as tk

        self.screen = screen
        self.plan = trial_plan(screen)
        self.index = 0
        self.phase = "wait"
        self.phase_ns = None
        self.prepare_ns = None
        self.paused_ns = None
        self.completed = self.done = False
        self.observation = {}
        root = self.root = tk.Tk()
        root.title("S3 指向短测")
        root.attributes("-fullscreen", True)
        canvas = self.canvas = tk.Canvas(root, bg="#122436", highlightthickness=0, bd=0, cursor="none")
        canvas.pack(fill="both", expand=True)
        root.bind("<Escape>", self._stop)
        root.protocol("WM_DELETE_WINDOW", self._stop)
        root.update()
        if (canvas.winfo_rootx(), canvas.winfo_rooty(), canvas.winfo_width(), canvas.winfo_height()) != (
            screen.left, screen.top, screen.width, screen.height
        ):
            root.destroy()
            raise ValueError("the cue canvas does not match the calibrated physical primary screen")
        root.focus_force()
        self.version = root.tk.call("info", "patchlevel")
        self.title = canvas.create_text(screen.width // 2, 104, fill="#ffffff",
                                        font=("Microsoft YaHei UI", 24, "bold"))
        self.hint = canvas.create_text(screen.width // 2, 168, fill="#dbe8f1", font=("Microsoft YaHei UI", 18))
        self.target_shape = canvas.create_rectangle(0, 0, 0, 0, width=0)
        self.dot = canvas.create_oval(0, 0, 0, 0, width=0, fill="#298bff")
        self.trials = (out / TRIAL_FILE).open("x", newline="", encoding="utf-8-sig")
        try:
            self.display = (out / DISPLAY_FILE).open("x", newline="", encoding="utf-8-sig")
        except OSError:
            self.trials.close()
            root.destroy()
            raise
        self.trial_writer = csv.DictWriter(self.trials, TRIAL_FIELDS)
        self.trial_writer.writeheader()
        self.display_writer = csv.DictWriter(self.display, DISPLAY_FIELDS)
        self.display_writer.writeheader()

    def _stop(self, _event=None):
        self.done = True

    def observe(self, frame, state):
        self.observation = {field: frame.get(field) for field in DISPLAY_FIELDS[3:]}
        self.observation["fresh"] = state.get("fresh", 0)

    def update(self, state, safety_state):
        if self.done:
            return
        now = monotonic_ns()
        ready = (safety_state == "armed" and state.get("safety_state") == "armed"
                 and state.get("state") == "AIM" and state.get("fresh"))
        if self.phase in ("prepare", "active") and safety_state == "paused":
            self.phase, self.phase_ns, self.paused_ns = "paused", None, now
            self.display_writer.writerow(dict(trial_id=self.plan[self.index].name, phase="paused",
                                              presented_ns=now, state="PAUSED", reason="safety_paused"))
            self.display.flush()
        elif self.phase == "paused" and ready and self.observation.get("captured_ns", 0) >= self.paused_ns:
            self.phase = "prepare"
        elif self.phase == "wait" and ready:
            self.phase = "prepare"
        elif self.phase == "prepare" and now - self.phase_ns >= PREPARE_MS * MS:
            self.phase, self.phase_ns = "active", None
        elif self.phase == "active" and now - self.phase_ns >= self.plan[self.index].active_ms * MS:
            self._record_trial(now, "completed")
            self.index += 1
            self.completed = self.index == len(self.plan)
            self.phase, self.phase_ns = ("end" if self.completed else "prepare"), None
        elif self.phase == "end" and now - self.phase_ns >= 1100 * MS:
            self.done = True
            return
        self._draw(now)
        self.root.update_idletasks()
        presented = monotonic_ns()
        if self.phase_ns is None and self.phase in ("prepare", "active", "end"):
            self.phase_ns = presented
            if self.phase == "prepare":
                self.prepare_ns = presented
        if self.phase in ("prepare", "active"):
            self.display_writer.writerow(dict(trial_id=self.plan[self.index].name, phase=self.phase,
                                              presented_ns=presented, **self.observation))
        self.root.update()

    def _draw(self, now):
        canvas = self.canvas
        canvas.itemconfigure(self.target_shape, state="hidden")
        canvas.itemconfigure(self.dot, state="hidden")
        if self.phase == "wait":
            title, hint = "S3 指向短测 · F8 开始", "伸食指、拇指张开。全程只指向。Esc 提前结束。"
        elif self.phase == "paused":
            title, hint = "已暂停 · 按 F8 恢复", "伸食指、拇指张开。恢复跟踪后，本试次从准备重新计时。Esc 结束。"
        elif self.phase == "end":
            title, hint = "指向记录结束", "可以放下手，等待窗口关闭。"
        else:
            trial = self.plan[self.index]
            active = self.phase == "active"
            x, y = trial.target if active else trial.source
            self._show_square(x, y, active)
            limit = trial.active_ms if active else PREPARE_MS
            seconds = limit / 1000 if self.phase_ns is None else max(0.0, (limit - (now - self.phase_ns) / MS) / 1000)
            title = f"{self.index + 1}/{len(self.plan)}    {'开始' if active else '准备'}    {seconds:.1f} 秒"
            instruction = {
                "static": "指向绿块中心，尽量保持手指与掌心不动",
                "fine": "保持掌心基本不动，只用食指微调到绿块中心",
                "fast": "整体快速移动手掌到绿块中心，然后停住",
                "point": "只指向绿块中心并尽量稳住，保持拇指张开",
            }[trial.action]
            hint = instruction if active else "把蓝点移到黄块中心，保持拇指张开"
            px, py = self.observation.get("pointer_x"), self.observation.get("pointer_y")
            if px is not None and py is not None:
                px, py = px - self.screen.left, py - self.screen.top
                canvas.coords(self.dot, px - 3, py - 3, px + 3, py + 3)
                canvas.itemconfigure(self.dot, state="normal")
        canvas.itemconfigure(self.title, text=title)
        canvas.itemconfigure(self.hint, text=hint)

    def _show_square(self, x, y, active):
        x, y = x - self.screen.left, y - self.screen.top
        radius = TARGET_SIZE_PX // 2
        self.canvas.coords(self.target_shape, x - radius, y - radius, x + radius, y + radius)
        self.canvas.itemconfigure(self.target_shape, state="normal", fill="#66eed0" if active else "#ffcf76")

    def _record_trial(self, end, status):
        trial = self.plan[self.index]
        self.trial_writer.writerow(dict(
            trial_id=trial.name, action=trial.action, status=status, prepare_ns=self.prepare_ns,
            start_ns=self.phase_ns if self.phase == "active" else None, end_ns=end,
            source_x_px=trial.source[0], source_y_px=trial.source[1],
            target_x_px=trial.target[0], target_y_px=trial.target[1],
            target_size_px=TARGET_SIZE_PX, tk_version=self.version,
        ))
        self.trials.flush()
        self.display.flush()

    def close(self):
        try:
            if self.phase in ("prepare", "active", "paused"):
                self._record_trial(monotonic_ns(), "interrupted")
        finally:
            self.trials.close()
            self.display.close()
            self.root.destroy()
