"""Timed on-screen cues for the S3 dry-run pointer recording."""

import csv
from time import monotonic_ns


INTERVAL_COLUMNS = (
    "segment_id", "split", "action", "start_ns", "end_ns", "settle_ms",
    "from_x", "from_y", "target_x", "target_y", "radius_px",
)


class PointerStudy:
    def __init__(self, screen, path):
        import tkinter as tk

        self.screen = screen
        self.path = path
        self.root = tk.Tk()
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg="#122436")
        self.canvas = tk.Canvas(self.root, bg="#122436", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.bind("<Escape>", self._stop)
        self.root.protocol("WM_DELETE_WINDOW", self._stop)
        self.root.update()
        self.root.focus_force()
        self.plan = self._plan()
        self.index = 0
        self.rows = []
        self.stage = "wait"
        self.start_ns = None
        self.deadline_ns = None
        self.done = False
        self.completed = False

    def _plan(self):
        s = self.screen
        center = (s.left + s.width // 2, s.top + s.height // 2)
        side = (center[0] + s.width // 6, center[1] - s.height // 14)
        plan = []
        for repetition in range(1, 4):
            for name, point in (("center", center), ("side", side)):
                plan.append((f"{name}-{repetition}", "dev" if repetition < 3 else "holdout",
                             "static", point, point, 4.0, 300, 20))
        for split, y in (("dev", center[1] - 75), ("holdout", center[1] + 75)):
            for action, offset, seconds, radius in (("slow", 12, 3.0, 4), ("fast", 300, 1.8, 25)):
                left, right = (center[0] - offset // 2, y), (center[0] + offset // 2, y)
                plan.extend((f"{split}-{action}-{index}", split, action, a, b, seconds, 0, radius)
                            for index, (a, b) in enumerate(((left, right), (right, left)), 1))
        plan.append(("drag-1", "holdout", "drag", center, (center[0] + 300, center[1]),
                     4.0, 0, 25))
        return plan

    def _stop(self, _event=None):
        self.done = True

    def update(self, state):
        if self.done:
            return
        now = monotonic_ns()
        if self.stage == "wait" and state.get("state") == "AIM":
            self.stage, self.deadline_ns = "prepare", now + 1_500_000_000
        if self.stage == "prepare" and now >= self.deadline_ns:
            self.stage = "active"
            self.start_ns = now
            self.deadline_ns = now + round(self.plan[self.index][5] * 1_000_000_000)
        elif self.stage == "active" and now >= self.deadline_ns:
            self._save_interval(now)
            self.index += 1
            if self.index == len(self.plan):
                self.stage, self.deadline_ns = "end", now + 1_800_000_000
                self.completed = True
            else:
                self.stage, self.deadline_ns = "prepare", now + 1_500_000_000
        elif self.stage == "end" and now >= self.deadline_ns:
            self.done = True
        self._draw(state, now)
        self.root.update()

    def _save_interval(self, end_ns, completed=True):
        name, split, action, source, target, _, settle_ms, radius = self.plan[self.index]
        self.rows.append(dict(
            segment_id=name, split=split if completed else "incomplete", action=action,
            start_ns=self.start_ns, end_ns=end_ns, settle_ms=settle_ms,
            from_x=source[0], from_y=source[1], target_x=target[0], target_y=target[1],
            radius_px=radius,
        ))

    def _circle(self, point, radius, color, *, filled=False):
        x, y = point[0] - self.screen.left, point[1] - self.screen.top
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius, width=2,
                                outline=color, fill=color if filled else "")

    def _draw(self, state, now):
        self.canvas.delete("all")
        self.canvas.create_text(
            self.screen.width // 2, 130, fill="#bce6ff", font=("Microsoft YaHei UI", 32, "bold"),
            text="S3 指针测试 · 蓝点跟随食指",
        )
        if self.stage == "wait":
            title, hint = "按 F8 开始", "张开拇指，伸食指。Esc 提前结束。"
        elif self.stage == "end":
            title, hint = "记录结束", "可以放下手。"
        else:
            _, _, action, source, target, _, _, radius = self.plan[self.index]
            active = self.stage == "active"
            seconds = max(0.0, (self.deadline_ns - now) / 1_000_000_000)
            self._circle(target if active else source, radius, "#7ee8a6" if active else "#ffcf76")
            number = f"{self.index + 1}/{len(self.plan)}"
            title = f"{number}    {'开始' if active else '准备'}    {seconds:.1f} 秒"
            instruction = {
                "static": "瞄准绿圈中心，保持手不动",
                "slow": "慢慢移到绿圈中心，尽量停住",
                "fast": "迅速移到绿圈中心，尽量停住",
                "drag": "拇指与食指捏住，移向绿圈，再松开",
            }
            hint = instruction[action] if active else "把蓝点移到黄圈，保持拇指张开"
        self.canvas.create_text(self.screen.width // 2, 215, fill="#ffffff",
                                font=("Microsoft YaHei UI", 29, "bold"), text=title)
        self.canvas.create_text(self.screen.width // 2, 275, fill="#dbe8f1",
                                font=("Microsoft YaHei UI", 21), text=hint)
        if self.stage not in ("wait", "end") and state.get("pointer_x") is not None:
            self._circle((state["pointer_x"], state["pointer_y"]), 3, "#60a5fa", filled=True)

    def close(self):
        if self.stage == "active":
            self._save_interval(monotonic_ns(), completed=False)
        with self.path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, INTERVAL_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        self.root.destroy()
