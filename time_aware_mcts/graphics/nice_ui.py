"""Compact play screen: the board, deadlines, fuel, and which cells are active."""

from __future__ import annotations

import math
import time
import tkinter as tk

from time_aware_mcts.graphics.goal_timers import goal_time_left
from time_aware_mcts.graphics.style import (
    PALETTE,
    center_window,
    enable_pointer_scroll,
    scrolled_text,
)
from time_aware_mcts.mcts import Node, plan_at_state, root_action_stats, settings_from_planner
from time_aware_mcts.xai import (
    contrastive_explanation,
    plan_next_explanation,
    val_explanation,
)
from time_aware_mcts.xai.plan_next import extract_plan_path
from time_aware_mcts.xai_llm_rephrase import (
    clear_note,
    contrast_note,
    plan_note,
    rephrase_explanation,
    value_note,
)
from time_aware_mcts.mdp.config import build_mdp, load_params, planner_dict
from time_aware_mcts.mdp.types import (
    LATE,
    MISSED,
    MOVES,
    ON_TIME,
    PENDING,
    Action,
    Grid_Loc,
    SpecialCell,
    State,
    accumulated_time_cost,
    elapsed_time,
)

_OUTER = 12
_PLATE_GAP = 8
_BOARD_PAD = 14
_METER_H = 18
_TOOLS_GAP = 12
_TOOLS_H = 34
_GAP = 8
_LATE_BG = "#E4EAF3"
_LATE_INK = "#1D3557"
_CELL_MIN = 56
_CELL_MAX = 96

_INK = PALETTE["text"]
_MUTED = PALETTE["text_muted"]
_RED = "#C9184A"
_AMBER = "#C85103"
_GREEN_INK = "#1B4332"


def _font(size: int, bold: bool = False) -> tuple[str, int] | tuple[str, int, str]:
    return ("Segoe UI", size, "bold") if bold else ("Segoe UI", size)


def _round_points(x1: float, y1: float, x2: float, y2: float, radius: float) -> list[float]:
    radius = max(0.0, min(radius, (x2 - x1) / 2, (y2 - y1) / 2))
    if radius <= 0:
        return [x1, y1, x2, y1, x2, y2, x1, y2]
    points: list[float] = []
    steps = 5
    corners = (
        (x2 - radius, y1 + radius, -90, 0),
        (x2 - radius, y2 - radius, 0, 90),
        (x1 + radius, y2 - radius, 90, 180),
        (x1 + radius, y1 + radius, 180, 270),
    )
    for cx, cy, a0, a1 in corners:
        for i in range(steps + 1):
            angle = math.radians(a0 + (a1 - a0) * i / steps)
            points.append(cx + radius * math.cos(angle))
            points.append(cy + radius * math.sin(angle))
    return points


def _fmt_time(value: float) -> str:
    return f"{max(0.0, value):.1f}"


def _fmt_reward(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        number = int(round(value))
        return f"+{number}" if number >= 0 else str(number)
    return f"{value:+.0f}"


def _fmt_mult(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return f"×{int(round(value))}"
    return f"×{value:.2g}"


def _fmt_fuel(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.1f}"


def _fmt_score(value: float) -> str:
    if abs(value) < 0.05:
        return "0.0"
    sign = "+" if value > 0 else "−"
    return f"{sign}{abs(value):.1f}"


def _urgency(left: float, initial: float) -> str:
    if left <= 0:
        return _RED
    frac = left / initial if initial else 0.0
    if frac > 0.5:
        return _GREEN_INK
    if frac > 0.2:
        return _AMBER
    return _RED


def _bar_fill(left: float, initial: float) -> str:
    if left <= 0:
        return "#E63946"
    frac = left / initial if initial else 0.0
    if frac > 0.5:
        return "#2A9D8F"
    if frac > 0.2:
        return "#F4A261"
    return "#E63946"


def _budget_colors(remaining: float, total: float) -> tuple[str, str, str]:
    pct = remaining / total if total > 0 else 0.0
    if remaining <= 0 or pct <= 0.20:
        return "#F8D7DA", "#721C24", "#E63946"
    if pct <= 0.50:
        return "#FFF3CD", "#856404", "#F4A261"
    return "#D8F3DC", "#1B4332", "#2A9D8F"


def _timer_colors(seconds: float) -> tuple[str, str, str]:
    if seconds < 1.5:
        return PALETTE["timer_bg_low"], PALETTE["timer_fg_low"], "#2A9D8F"
    if seconds < 3.5:
        return PALETTE["timer_bg_mid"], PALETTE["timer_fg_mid"], "#F4A261"
    return PALETTE["timer_bg_high"], PALETTE["timer_fg_high"], "#E63946"


class NiceSimApp:
    def __init__(self, config_path: str | None = None, *, autostart: bool = False) -> None:
        self.config_path = config_path
        self.params = load_params(config_path)
        self.planner = planner_dict(config_path)
        self.mdp = build_mdp(self.params)

        self.waiting_for_human = False
        self.decision_start_time = 0.0
        self.current_decision_time = 0.0
        self.timer_after_id: str | None = None
        self._start_after: str | None = None

        self.step_count = 0
        self.total_dodeling_time = 0.0
        self.last_decision_time = 0.0
        self.final_goal_payout = 0.0
        self.ai_recommended_action: Action | None = None
        self.plan_tree: Node | None = None
        self.started = False
        self.paused = False
        self._paused_at: float | None = None
        self.show_trajectory = False
        self.show_history = False
        self.show_values = False
        self.visited_path: list[Grid_Loc] = [self.mdp.current_state.loc]
        self.explain_mode = "clear"
        self.plan_exp = None
        self.contrast_exp = None
        self.val_exp = None
        self.rephrased: dict[str, str] = {}
        self._trajectory_idle: float | None = None
        self.goal_numbers = {goal.loc: index + 1 for index, goal in enumerate(self.mdp.goals)}
        self.special_numbers = {loc: index + 1 for index, loc in enumerate(self.mdp.special)}
        self._painted_statuses: tuple[int, ...] = ()
        self._capacity: float | None = None
        self._last_state: State | None = None
        self._initial_left = [max(1e-9, -goal.threshold) for goal in self.mdp.goals]

        self.live_texts: list[tuple[int, str, int]] = []
        self.live_bars: list[tuple[int, float, float, float, float, str, int | None]] = []
        self.time_face_id = 0
        self.time_text_id = 0
        self.time_label_id = 0
        self.meter_track_id = 0
        self.meter_bar_id = 0
        self.meter_text_id = 0

        self.root = tk.Tk()
        self.root.title("Play")
        self.root.configure(bg=PALETTE["bg_main"])
        self.root.resizable(False, False)

        self._layout()
        self.canvas = tk.Canvas(
            self.root,
            width=self.width,
            height=self.height,
            bg=PALETTE["bg_main"],
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self._paint(0.0)
        self._bind()
        center_window(self.root, self.width, self.height)
        self._build_explain_panel()
        if autostart:
            self.started = True
            self._start_after = self.root.after(40, self._start_turn)

    def _layout(self) -> None:
        rows, cols = self.mdp.rows, self.mdp.cols
        self.hud_h = 128
        screen_h = self.root.winfo_screenheight()
        screen_w = self.root.winfo_screenwidth()
        max_board = min(560, screen_w - 96)
        max_h = max(460, screen_h - 150)
        cell = min(_CELL_MAX, max(_CELL_MIN, int((max_board - max(0, cols - 1) * _GAP) / max(1, cols))))
        while cell > _CELL_MIN:
            board_h = rows * cell + max(0, rows - 1) * _GAP
            total = (
                _OUTER + self.hud_h + _PLATE_GAP + _BOARD_PAD + board_h
                + 10 + _METER_H + 12 + _TOOLS_GAP + _TOOLS_H + _OUTER
            )
            if total <= max_h and (cols * cell + max(0, cols - 1) * _GAP) <= max_board:
                break
            cell -= 2
        self.cell = cell
        self.board_w = cols * cell + max(0, cols - 1) * _GAP
        self.board_h = rows * cell + max(0, rows - 1) * _GAP
        self.plate_w = self.board_w + 28
        self.width = int(self.plate_w + _OUTER * 2)
        self.hud_top = _OUTER
        self.board_top = _OUTER + self.hud_h + _PLATE_GAP
        self.origin_x = _OUTER + 14
        self.origin_y = self.board_top + _BOARD_PAD
        self.meter_y = self.origin_y + self.board_h + 10
        self.tools_y = self.meter_y + _METER_H + 12 + _TOOLS_GAP
        self.height = int(self.tools_y + _TOOLS_H + _OUTER)

        inner_l = _OUTER + 12
        inner_r = _OUTER + self.plate_w - 12
        inner_w = inner_r - inner_l
        row_y = self.hud_top + 10
        row_h = 54
        gap = 8
        time_w = int(inner_w * 0.34)
        fuel_w = int(inner_w * 0.36)
        score_w = inner_w - time_w - fuel_w - 2 * gap
        x = inner_l
        self.time_box = (x, row_y, x + time_w, row_y + row_h)
        x += time_w + gap
        self.fuel_box = (x, row_y, x + fuel_w, row_y + row_h)
        x += fuel_w + gap
        self.score_box = (x, row_y, x + score_w, row_y + row_h)

        chip_y = row_y + row_h + 8
        chip_h = 46
        n_goals = len(self.mdp.goals)
        self.chip_boxes = []
        if n_goals:
            chip_gap = 6 if n_goals >= 6 else gap
            chip_w = (inner_w - chip_gap * (n_goals - 1)) / n_goals
            for i in range(n_goals):
                cx = inner_l + i * (chip_w + chip_gap)
                self.chip_boxes.append((cx, chip_y, cx + chip_w, chip_y + chip_h))
        self.meter_box = (self.origin_x, self.meter_y, self.origin_x + self.board_w, self.meter_y + _METER_H)
        names = ("start_box", "trajectory_box", "history_box", "values_box", "reset_box")
        btn_w = (inner_w - (len(names) - 1) * gap) / len(names)
        for index, name in enumerate(names):
            x1 = inner_l + index * (btn_w + gap)
            x2 = inner_r if index == len(names) - 1 else x1 + btn_w
            setattr(self, name, (x1, self.tools_y, x2, self.tools_y + _TOOLS_H))

    def _bind(self) -> None:
        sequences = {
            "<Up>": "up",
            "<Down>": "down",
            "<Left>": "left",
            "<Right>": "right",
            "<w>": "up",
            "<W>": "up",
            "<s>": "down",
            "<S>": "down",
            "<a>": "left",
            "<A>": "left",
            "<d>": "right",
            "<D>": "right",
        }
        for sequence, action in sequences.items():
            self.root.bind_all(sequence, lambda _event, move=action: self._on_action(move))
        self.root.bind_all("<Return>", lambda _event: self._on_ai())
        self.root.bind_all("<KP_Enter>", lambda _event: self._on_ai())
        self.root.bind_all("<r>", lambda _event: self.reset())
        self.root.bind_all("<R>", lambda _event: self.reset())
        self.root.bind_all("<B>", lambda _event: self.start_game())
        self.root.bind_all("<b>", lambda _event: self.start_game())
        self.root.bind_all("<t>", lambda _event: self._toggle_history())
        self.root.bind_all("<T>", lambda _event: self._toggle_history())
        self.root.bind_all("<p>", lambda _event: self._toggle_pause())
        self.root.bind_all("<P>", lambda _event: self._toggle_pause())
        for key, mode in (("1", "plan"), ("2", "contrast"), ("3", "val"), ("4", "clear")):
            self.root.bind_all(f"<Key-{key}>", lambda _event, chosen=mode: self._on_explain_key(chosen))
        self.canvas.bind("<Button-1>", self._on_click)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self.waiting_for_human = False
        self._cancel_timers()
        for sequence in (
            "<Up>", "<Down>", "<Left>", "<Right>",
            "<w>", "<W>", "<s>", "<S>", "<a>", "<A>", "<d>", "<D>",
            "<Return>", "<KP_Enter>", "<r>", "<R>", "<t>", "<T>", "<p>", "<P>",
            "<Key-1>", "<Key-2>", "<Key-3>", "<Key-4>",
        ):
            self.root.unbind_all(sequence)
        self.root.destroy()

    def _cancel_timers(self) -> None:
        if self.timer_after_id:
            self.root.after_cancel(self.timer_after_id)
            self.timer_after_id = None
        if self._start_after:
            self.root.after_cancel(self._start_after)
            self._start_after = None

    def _on_click(self, event: tk.Event) -> None:
        if _contains(self.start_box, event.x, event.y):
            if self.started:
                self._toggle_pause()
            else:
                self.start_game()
            return
        if _contains(self.trajectory_box, event.x, event.y):
            self.show_trajectory = not self.show_trajectory
            if self.show_trajectory and self.waiting_for_human and not self.paused:
                self._replan_for_idle()
            else:
                if not self.show_trajectory:
                    self._trajectory_idle = None
                self._repaint()
            return
        if _contains(self.history_box, event.x, event.y):
            self.show_history = not self.show_history
            self._repaint()
            return
        if _contains(self.values_box, event.x, event.y):
            self.show_values = not self.show_values
            self._repaint()
            return
        if _contains(self.reset_box, event.x, event.y):
            self.reset()
            return
        loc = self._cell_at(event.x, event.y)
        if loc is None:
            return
        current = self.mdp.current_state.loc
        delta = (loc[0] - current[0], loc[1] - current[1])
        move = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}.get(delta)
        if move:
            self._on_action(move)

    def _on_ai(self) -> None:
        if self.paused:
            return
        if self.waiting_for_human and self.ai_recommended_action:
            self._on_action(self.ai_recommended_action)

    def _toggle_pause(self) -> str | None:
        """Freeze the decision clock. Press P again to continue."""
        if isinstance(self.root.focus_get(), (tk.Spinbox, tk.Entry, tk.Text)):
            return None
        if self.paused:
            if self.waiting_for_human and self._paused_at is not None:
                self.decision_start_time += time.time() - self._paused_at
            self.paused = False
            self._paused_at = None
            self._repaint()
            if self.waiting_for_human and self.timer_after_id is None:
                self._tick()
        else:
            self.paused = True
            self._paused_at = time.time()
            self._repaint()
        return "break"

    def _on_action(self, action: Action) -> None:
        if self.paused or not self.waiting_for_human or self.mdp.is_done(self.mdp.current_state):
            return
        self.waiting_for_human = False
        self._cancel_timers()

        decision_time = max(0.0, time.time() - self.decision_start_time)
        self.last_decision_time = decision_time
        self.total_dodeling_time += decision_time
        self.current_decision_time = decision_time

        state = self.mdp.current_state
        next_state, _reward, done, info = self.mdp.step(action, decision_time=decision_time)
        self.visited_path.append(next_state.loc)
        components = info.get("components", {})
        self.final_goal_payout = components.get("goal", 0.0) if done else 0.0
        self.step_count += 1
        self.ai_recommended_action = None
        self.plan_tree = None
        self.rephrased = {}
        self.plan_exp = None
        self.contrast_exp = None
        self.val_exp = None
        self._set_notice("Not sent.")
        if hasattr(self, "explain_text"):
            self._show_explanation("Planning the next move…")
        self._paint(0.0)

        if not done:
            self._start_after = self.root.after(60, self._start_turn)

    def start_game(self) -> None:
        if self.started or self.mdp.is_done(self.mdp.current_state):
            return
        self.started = True
        self._paint(0.0)
        self._start_turn()

    def _build_explain_panel(self) -> None:
        """Notes sit beside the play window so a screenshot of the board stays the play screen."""
        side = tk.Toplevel(self.root)
        side.title("Explanation")
        side.configure(bg=PALETTE["bg_main"])
        side.resizable(False, False)
        self.root.update_idletasks()
        x = self.root.winfo_x() + self.width + 12
        y = self.root.winfo_y()
        if x + 360 > self.root.winfo_screenwidth():
            x = max(0, self.root.winfo_x() - 372)
        side.geometry(f"360x{self.height}+{x}+{y}")
        self.explain_win = side
        pad = tk.Frame(side, bg=PALETTE["bg_main"])
        pad.pack(fill="both", expand=True, padx=12, pady=12)

        tk.Label(
            pad, text="Explanation", font=_font(14, True),
            bg=PALETTE["bg_main"], fg=_INK, anchor="w",
        ).pack(fill="x")
        self.explain_blurb = tk.Label(
            pad,
            text="Press Send to rephrase this note. Send stays off before the move you set.",
            font=_font(8), bg=PALETTE["bg_main"], fg=_MUTED, anchor="w", justify="left",
            wraplength=310,
        )

        self.mode_row = tk.Frame(pad, bg=PALETTE["bg_main"])
        self.mode_row.pack(fill="x", pady=(8, 0))
        self.explain_buttons: dict[str, tk.Button] = {}
        for key, label in (("plan", "Plan"), ("contrast", "Contrast"), ("val", "Value"), ("clear", "LLM")):
            button = tk.Button(
                self.mode_row, text=label, font=_font(9, True), relief="flat", bd=0,
                padx=2, pady=7, cursor="hand2",
                command=lambda chosen=key: self._select_explain(chosen),
            )
            button.pack(side="left", fill="x", expand=True, padx=2)
            self.explain_buttons[key] = button

        self.llm_controls = tk.Frame(pad, bg=PALETTE["bg_main"])
        tk.Label(
            self.llm_controls, text="Send from move", font=_font(8),
            bg=PALETTE["bg_main"], fg=_MUTED,
        ).pack(side="left")
        self.llm_from_move = tk.IntVar(value=1)
        until = tk.Spinbox(
            self.llm_controls, from_=1, to=99, width=3, textvariable=self.llm_from_move,
            font=_font(9), buttonbackground="#FFFFFF", command=self._sync_send_button,
        )
        until.pack(side="left", padx=(6, 8))
        self.send_btn = tk.Button(
            self.llm_controls, text="Send", font=_font(9, True), relief="flat", bd=0,
            padx=12, pady=6, cursor="hand2", command=self._send_explanation,
            bg="#2A9D8F", fg="#FFFFFF", activebackground="#21867A", activeforeground="#FFFFFF",
        )
        self.send_btn.pack(side="right")
        self.explain_notice = tk.Label(
            pad, text="Not sent.", font=_font(9), bg=PALETTE["bg_main"], fg=_MUTED,
            anchor="w", justify="left", wraplength=310,
        )

        self.explain_card = tk.Frame(pad, bg="#FFFFFF", highlightbackground="#E3EAEF", highlightthickness=1)
        self.explain_card.pack(fill="both", expand=True)
        card = self.explain_card
        frame, self.explain_text = scrolled_text(
            card, font=_font(10), bg="#FFFFFF", fg=_INK, relief="flat",
            wrap="word", padx=12, pady=10, spacing1=2, spacing3=4,
            highlightthickness=0, borderwidth=0, insertwidth=0,
        )
        frame.pack(fill="both", expand=True)
        self.explain_text.bind("<Key>", lambda _event: "break")
        enable_pointer_scroll(self.root)
        self._style_explain_modes()
        self._set_llm_controls_visible(True)
        self._show_explanation("Start the game to plan.")

    def _on_explain_key(self, mode: str) -> str | None:
        if isinstance(self.root.focus_get(), (tk.Spinbox, tk.Entry, tk.Text)):
            return None
        self._select_explain(mode)
        return "break"

    def _select_explain(self, mode: str) -> None:
        self.explain_mode = mode
        self._style_explain_modes()
        self._show_explanation(self._explanation_body())
        self._set_llm_controls_visible(mode == "clear")
        if mode in self.rephrased:
            self._set_notice("Sent.")
        else:
            self._set_notice("Not sent.")

    def _set_llm_controls_visible(self, visible: bool) -> None:
        self.explain_blurb.pack_forget()
        self.llm_controls.pack_forget()
        self.explain_notice.pack_forget()
        if not visible:
            return
        self.explain_blurb.pack(fill="x", pady=(1, 0), before=self.mode_row)
        self.llm_controls.pack(fill="x", pady=(8, 0), before=self.explain_card)
        self.explain_notice.pack(fill="x", pady=(6, 6), before=self.explain_card)

    def _style_explain_modes(self) -> None:
        for key, button in self.explain_buttons.items():
            chosen = key == self.explain_mode
            button.configure(
                bg="#1D3557" if chosen else "#FFFFFF",
                fg="#FFFFFF" if chosen else _INK,
                activebackground="#1D3557" if chosen else "#E7EEF2",
                activeforeground="#FFFFFF" if chosen else _INK,
            )

    def _from_move(self) -> int:
        try:
            return max(1, int(self.llm_from_move.get()))
        except (tk.TclError, ValueError):
            return 1

    def _send_allowed(self) -> bool:
        return (self.step_count + 1) >= self._from_move()

    def _set_notice(self, text: str, *, error: bool = False) -> None:
        if not hasattr(self, "explain_notice"):
            return
        self.explain_notice.configure(text=text, fg=_RED if error else _MUTED)

    def _sync_send_button(self) -> None:
        return

    def _show_explanation(self, text: str) -> None:
        self.explain_text.delete("1.0", "end")
        self.explain_text.insert("1.0", text)
        self.explain_text.yview_moveto(0)
        self._sync_send_button()

    def _explanation_body(self) -> str:
        spoken = self.rephrased.get(self.explain_mode)
        if spoken:
            return spoken
        if not (self.plan_exp and self.contrast_exp and self.val_exp):
            return "Start the game to plan." if not self.started else "Planning the next move…"
        if self.explain_mode == "plan":
            return plan_note(self.plan_exp)
        if self.explain_mode == "contrast":
            return contrast_note(self.contrast_exp)
        if self.explain_mode == "val":
            return value_note(self.val_exp)
        return clear_note(self.plan_exp, self.contrast_exp, self.val_exp)

    def _stamp_explanations(self, decision_time: float) -> None:
        root = self.plan_tree
        if root is None:
            return
        try:
            settings = getattr(self, "_plan_settings", None)
            self.plan_exp = plan_next_explanation(
                root, mdp=self.mdp, decision_time=decision_time, settings=settings
            )
            self.contrast_exp = contrastive_explanation(
                root, mdp=self.mdp, decision_time=decision_time, settings=settings
            )
            self.val_exp = val_explanation(root, mdp=self.mdp, decision_time=decision_time)
        except Exception as exc:
            self.plan_exp = None
            self.contrast_exp = None
            self.val_exp = None
            self._show_explanation(f"Could not build the explanation.\n\n{exc}")
            return
        if self.explain_mode not in self.rephrased:
            self._show_explanation(self._explanation_body())

    def _send_explanation(self) -> None:
        """Ask the model only for the selected note, and only when Send is pressed."""
        if not (self.plan_exp and self.contrast_exp and self.val_exp):
            self._set_notice("Nothing to send yet. Wait until a plan is on screen.", error=True)
            return
        if not self._send_allowed():
            self._set_notice(
                f"The note stays as written before move {self._from_move()}. Nothing was sent.",
                error=True,
            )
            return
        mode = {"plan": "plan_next", "contrast": "contrastive", "val": "val", "clear": "clear"}[self.explain_mode]
        self._set_notice("Sending…")
        self.send_btn.configure(text="Sending…")
        self.root.update()
        try:
            result = rephrase_explanation(
                mode, plan=self.plan_exp, contrast=self.contrast_exp, val=self.val_exp
            )
        except Exception as exc:
            self.send_btn.configure(text="Send")
            self._set_notice(f"Not sent. {exc}", error=True)
            return
        self.send_btn.configure(text="Send")
        if result.used_fallback:
            self.rephrased.pop(self.explain_mode, None)
            self._show_explanation(self._explanation_body())
            self._set_notice(f"Not sent. {result.error or 'The model did not reply.'}", error=True)
            return
        self.rephrased[self.explain_mode] = result.sentence
        self._show_explanation(result.sentence)
        self._set_notice(f"Sent. {result.provider}".strip())

    def _plan(self, root_decision_time: float | None) -> None:
        state = self.mdp.current_state
        if self.mdp.is_done(state):
            return
        settings = settings_from_planner(
            self.planner,
            root_decision_time=root_decision_time,
        )
        action, root = plan_at_state(
            self.mdp,
            state,
            num_simulations=int(self.planner["num_simulations"]),
            c_puct=float(self.planner["c_puct"]),
            gamma=float(self.planner["gamma"]),
            max_rollout_steps=int(self.planner["max_rollout_steps"]),
            settings=settings,
        )
        self.ai_recommended_action = action
        self.plan_tree = root
        self._plan_settings = settings
        self._stamp_explanations(root_decision_time or 0.0)

    def _replan_for_idle(self) -> None:
        """Recompute the suggestion and trajectory from the time already spent on this move.

        Later moves in the search still use the configured expected decision time. Planning
        itself is not counted as idling.
        """
        if self.paused or not self.waiting_for_human or self.mdp.is_done(self.mdp.current_state):
            return
        idle = max(0.0, time.time() - self.decision_start_time)
        self._plan(idle)
        self.decision_start_time = time.time() - idle
        self.current_decision_time = idle
        self._trajectory_idle = idle
        self._paint(idle)

    def _start_turn(self) -> None:
        self._start_after = None
        if self.mdp.is_done(self.mdp.current_state):
            return
        self._plan(None)
        self._trajectory_idle = 0.0 if self.show_trajectory else None
        self.decision_start_time = time.time()
        self.current_decision_time = 0.0
        self.waiting_for_human = True
        if self.paused:
            self._paused_at = time.time()
        self._paint(0.0)
        self._tick()

    def _repaint(self) -> None:
        live = self.current_decision_time if self.waiting_for_human else 0.0
        self._paint(live)

    def _shown_status(self, idx: int, state: State, live: float) -> int:
        """Missed once the deadline has passed; late only after the goal is collected past it."""
        status = state.goals[idx]
        if status == PENDING and goal_time_left(self.mdp, idx, self.mdp.current_state, live) <= 0:
            return MISSED
        return status

    def _shown_statuses(self, live: float) -> tuple[int, ...]:
        state = self.mdp.current_state
        return tuple(self._shown_status(idx, state, live) for idx in range(len(self.mdp.goals)))

    def _tick(self) -> None:
        if not self.waiting_for_human:
            return
        try:
            if not self.root.winfo_exists():
                return
        except tk.TclError:
            return
        if self.paused:
            self.timer_after_id = self.root.after(50, self._tick)
            return
        self.current_decision_time = max(0.0, time.time() - self.decision_start_time)
        stale = (
            self.show_trajectory
            and self._trajectory_idle is not None
            and self.current_decision_time >= self._trajectory_idle + 0.5
        )
        if stale:
            self._replan_for_idle()
        else:
            self._paint_live(self.current_decision_time)
        self.timer_after_id = self.root.after(50, self._tick)

    def _clock(self) -> float:
        """C(s) = R_step + R_idling. Goal payoffs are not part of the clock."""
        return accumulated_time_cost(self.mdp.current_state)

    def _remaining(self, live: float) -> float:
        return self.mdp.budget_left(self.mdp.current_state, live)

    def _neighbor(self, loc: Grid_Loc, action: Action) -> Grid_Loc:
        dr, dc = MOVES[action]
        row, col = loc
        nxt = (row + dr, col + dc)
        if 0 <= nxt[0] < self.mdp.rows and 0 <= nxt[1] < self.mdp.cols and nxt not in self.mdp.walls:
            return nxt
        return loc

    def _suggested(self) -> Grid_Loc | None:
        action = self.ai_recommended_action
        if action is None or self.mdp.is_done(self.mdp.current_state):
            return None
        nxt = self._neighbor(self.mdp.current_state.loc, action)
        if nxt == self.mdp.current_state.loc:
            return None
        return nxt

    def _cell_at(self, x: float, y: float) -> Grid_Loc | None:
        local_x = x - self.origin_x
        local_y = y - self.origin_y
        if local_x < 0 or local_y < 0:
            return None
        stride = self.cell + _GAP
        col = int(local_x // stride)
        row = int(local_y // stride)
        if not (0 <= row < self.mdp.rows and 0 <= col < self.mdp.cols):
            return None
        inside_x = local_x - col * stride
        inside_y = local_y - row * stride
        if inside_x <= self.cell and inside_y <= self.cell:
            return (row, col)
        return None

    def _cell_box(self, row: int, col: int) -> tuple[float, float, float, float]:
        x0 = self.origin_x + col * (self.cell + _GAP)
        y0 = self.origin_y + row * (self.cell + _GAP)
        return x0, y0, x0 + self.cell, y0 + self.cell

    def _poly(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        radius: float,
        fill: str,
        outline: str = "",
        width: int = 0,
    ) -> int:
        return self.canvas.create_polygon(
            _round_points(x1, y1, x2, y2, radius),
            fill=fill,
            outline=outline,
            width=width,
            smooth=False,
        )

    def _tile(self, x1: float, y1: float, x2: float, y2: float, fill: str) -> int:
        radius = min(14, max(8, self.cell * 0.16))
        self._poly(x1, y1 + 2, x2, y2 + 2, radius, "#E3EAEF")
        return self._poly(x1, y1, x2, y2, radius, fill)

    def _track_capacity(self, state: State) -> None:
        if state == self._last_state:
            return
        if not self.mdp.has_vehicle(state):
            self._capacity = None
        elif self._last_state is not None and state.loc in self._last_state.active_special:
            self._capacity = self.mdp.special[state.loc].fuel
        elif self._capacity is None:
            self._capacity = state.fuel
        self._last_state = state

    def _paint(self, live: float) -> None:
        self.canvas.delete("all")
        self.live_texts = []
        self.live_bars = []
        self._track_capacity(self.mdp.current_state)
        self._paint_plates()
        self._paint_hud(live)
        self._paint_board(live)
        self._paint_meter(live if self.waiting_for_human else self.last_decision_time)
        self._paint_tools()
        self._painted_statuses = self._shown_statuses(live)

    def _paint_plates(self) -> None:
        x1 = _OUTER
        x2 = _OUTER + self.plate_w
        self._poly(x1, self.hud_top, x2, self.hud_top + self.hud_h, 16, PALETTE["bg_card"])
        self._poly(x1, self.board_top, x2, self.meter_y + _METER_H + 12, 16, PALETTE["bg_card"])

    def _paint_hud(self, live: float) -> None:
        state = self.mdp.current_state
        remaining = self._remaining(live)
        total = self.mdp.horizon
        bg, fg, bar = _budget_colors(remaining, total)
        tx1, ty1, tx2, ty2 = self.time_box
        self.time_face_id = self._poly(tx1, ty1, tx2, ty2, 12, bg)
        self.time_label_id = self.canvas.create_text(
            (tx1 + tx2) / 2, ty1 + 10,
            text="paused (sec)" if self.paused else "time (sec)",
            font=_font(8), fill=fg,
        )
        self.time_text_id = self.canvas.create_text(
            (tx1 + tx2) / 2, ty1 + 30, text=_fmt_time(remaining), font=_font(17, True), fill=fg
        )
        self._h_bar(tx1 + 10, ty2 - 12, tx2 - tx1 - 20, 5, remaining / total if total else 0.0, "#F4F7F6", bar, "budget", None)

        for idx, box in enumerate(self.chip_boxes):
            self._paint_chip(idx, box, state, live)

        self._paint_fuel(state)
        self._paint_score(state)

    def _paint_chip(self, idx: int, box: tuple[float, float, float, float], state: State, live: float) -> None:
        x1, y1, x2, y2 = box
        goal = self.mdp.goals[idx]
        status = self._shown_status(idx, state, live)
        number = f"G{idx + 1}"
        mid_y = (y1 + y2) / 2
        pad = 6
        if status == PENDING:
            self._poly(x1, y1, x2, y2, 12, "#F6F8F9")
            left = goal_time_left(self.mdp, idx, self.mdp.current_state, live)
            color = _urgency(left, self._initial_left[idx])
            # Top row: id + reward. Bottom row: remaining deadline with units.
            self.canvas.create_text(
                x1 + pad, y1 + 11, text=number, anchor="w", font=_font(7, True), fill=_MUTED
            )
            self.canvas.create_text(
                x2 - pad, y1 + 11, text=_fmt_reward(goal.reward), anchor="e", font=_font(7, True), fill=_MUTED
            )
            time_id = self.canvas.create_text(
                (x1 + x2) / 2, y1 + 27, text=f"{_fmt_time(left)} sec", font=_font(9, True), fill=color
            )
            self.live_texts.append((time_id, "sec", idx))
            frac = 0.0 if left <= 0 else min(1.0, left / self._initial_left[idx])
            self._h_bar(
                x1 + pad, y2 - 7, x2 - x1 - 2 * pad, 3, frac,
                "#E6EBEE", _bar_fill(left, self._initial_left[idx]), "goal", idx,
            )
            return

        if status == ON_TIME:
            fill, ink, label = "#E5F6EC", "#1B4332", _fmt_reward(goal.reward)
        elif status == LATE:
            fill, ink, label = _LATE_BG, _LATE_INK, "late"
        else:
            fill, ink, label = "#F8D7DA", _RED, "missed"
        self._poly(x1, y1, x2, y2, 12, fill)
        self.canvas.create_text(x1 + pad, mid_y, text=number, anchor="w", font=_font(7, True), fill=ink)
        self.canvas.create_text(x2 - pad, mid_y, text=label, anchor="e", font=_font(9, True), fill=ink)

    def _paint_fuel(self, state: State) -> None:
        x1, y1, x2, y2 = self.fuel_box
        driving = self.mdp.has_vehicle(state)
        if not driving:
            bg, fg, fill = "#F1F3F5", _MUTED, "#CED4DA"
            main = "on foot"
            side = _fmt_mult(state.effect)
            frac = 0.0
            steps = 0
        else:
            steps_left = self.mdp.vehicle_steps_left(state)
            capacity = self._capacity or state.fuel
            frac = state.fuel / capacity if capacity else 0.0
            if steps_left <= 1:
                bg, fg, fill = "#F8D7DA", "#721C24", "#E63946"
            elif frac <= 0.5:
                bg, fg, fill = "#FFF3CD", "#856404", "#F4A261"
            else:
                bg, fg, fill = "#D8F3DC", "#1B4332", "#2A9D8F"
            main = f"Fuel: {_fmt_fuel(state.fuel)}"
            side = _fmt_mult(state.effect)
            steps = int(capacity // self.mdp.fuel_per_step) if capacity else 0
        self._poly(x1, y1, x2, y2, 12, bg)
        self.canvas.create_text(x1 + 10, y1 + 10, text="fuel", anchor="w", font=_font(8), fill=fg)
        self.canvas.create_text(x1 + 10, y1 + 30, text=main, anchor="w", font=_font(12 if driving else 10, True), fill=fg)
        self.canvas.create_text(x2 - 10, y1 + 30, text=side, anchor="e", font=_font(9, True), fill=fg)
        self._fuel_bar(x1 + 10, y2 - 12, x2 - x1 - 20, 5, frac, fill, steps)

    def _toggle_history(self) -> str | None:
        """Show or hide the path already taken from the start."""
        if isinstance(self.root.focus_get(), (tk.Spinbox, tk.Entry, tk.Text)):
            return None
        self.show_history = not self.show_history
        self._repaint()
        return "break"

    def _score_parts(self, state: State) -> tuple[float, float, float]:
        """Return (total reward, on-time goal payoff, elapsed time)."""
        goals = sum(
            goal.reward for goal, status in zip(self.mdp.goals, state.goals) if status == ON_TIME
        )
        total = goals + accumulated_time_cost(state)
        return total, goals, elapsed_time(state)

    def _paint_score(self, state: State) -> None:
        x1, y1, x2, y2 = self.score_box
        done = self.mdp.is_done(state)
        if done and self.mdp.all_goals_collected(state):
            color = "#1B4332"
        elif done:
            color = _RED
        else:
            color = _INK
        total, goals, elapsed = self._score_parts(state)
        cx = (x1 + x2) / 2
        self._poly(x1, y1, x2, y2, 12, "#F6F8F9")
        self.canvas.create_text(cx, y1 + 8, text="Score", font=_font(8), fill=_MUTED)
        self.canvas.create_text(cx, y1 + 26, text=_fmt_score(total), font=_font(14, True), fill=color)
        self.canvas.create_text(
            cx,
            y1 + 44,
            text=f"{elapsed:.1f} sec · goals {_fmt_score(goals)}",
            font=_font(7),
            fill=_MUTED,
        )

    def _paint_board(self, live: float) -> None:
        suggested = self._suggested()
        for row in range(self.mdp.rows):
            for col in range(self.mdp.cols):
                self._paint_cell((row, col), live)
        if suggested is not None:
            x0, y0, x1, y1 = self._cell_box(*suggested)
            radius = min(14, max(8, self.cell * 0.16))
            self._poly(x0 - 3, y0 - 3, x1 + 3, y1 + 3, radius + 2, "", outline="#22B8D6", width=3)
        if self.show_history:
            self._paint_history()
        if self.show_trajectory:
            self._paint_trajectory()
        if self.show_values:
            self._paint_values()
        self._paint_indexes()

    def _paint_cell(self, loc: Grid_Loc, live: float) -> None:
        x0, y0, x1, y1 = self._cell_box(*loc)
        state = self.mdp.current_state
        if loc in self.mdp.walls:
            self._tile(x0, y0, x1, y1, PALETTE["wall"])
            return

        goal_idx = self.mdp.goal_index_at(loc)
        special = self.mdp.special.get(loc)
        active = loc in state.active_special
        agent_here = loc == state.loc
        goal_status = self._shown_status(goal_idx, state, live) if goal_idx is not None else None
        fill = self._cell_fill(goal_status, special, active, agent_here)
        self._tile(x0, y0, x1, y1, fill)

        if agent_here:
            self._paint_agent(x0, y0, x1, y1, state)
            if goal_status == PENDING:
                self._deadline_badge(x0, y0, x1, goal_idx, live)
            elif goal_status in (LATE, MISSED, ON_TIME):
                self._status_badge(x0, y0, x1, goal_status)
            if special is not None and goal_status is None:
                self._activation_badge(x0, y0, x1, special, active)
            elif special is not None:
                self._activation_dot(x1, y1, active)
            return

        if goal_idx is not None and goal_status is not None:
            self._paint_goal(x0, y0, x1, y1, goal_idx, goal_status, live)
            if special is not None:
                self._activation_dot(x1, y1, active)
            return
        if special is not None:
            self._paint_special(x0, y0, x1, y1, special, active)

    def _cell_fill(
        self,
        goal_status: int | None,
        special: SpecialCell | None,
        active: bool,
        agent_here: bool,
    ) -> str:
        if agent_here:
            return PALETTE["agent"]
        if goal_status == PENDING:
            return PALETTE["goal"]
        if goal_status == ON_TIME:
            return "#D8F3DC"
        if goal_status == MISSED:
            return "#F8D7DA"
        if goal_status == LATE:
            return _LATE_BG
        if special is not None and active:
            return PALETTE["special_active"]
        if special is not None:
            return PALETTE["special_used"]
        return PALETTE["empty"]

    def _paint_agent(self, x0: float, y0: float, x1: float, y1: float, state: State) -> None:
        cx = (x0 + x1) / 2
        h = y1 - y0
        cy = y0 + h * 0.42
        radius = max(7.0, min(self.cell * 0.14, h * 0.18))
        self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, fill="#FFFFFF", outline="")
        inner = radius * 0.58
        self.canvas.create_oval(cx - inner, cy - inner, cx + inner, cy + inner, fill="#0F6E63", outline="")
        if self.mdp.has_vehicle(state):
            label = f"{_fmt_mult(state.effect)}  Fuel: {_fmt_fuel(state.fuel)}"
        else:
            label = _fmt_mult(state.effect)
        label_y = min(y1 - 10, cy + radius + 12)
        self.canvas.create_text(
            cx, label_y, text=label, font=_font(max(7, self.cell // 12), True), fill="#FFFFFF"
        )

    def _paint_goal(self, x0: float, y0: float, x1: float, y1: float, idx: int, status: int, live: float) -> None:
        cx = (x0 + x1) / 2
        goal = self.mdp.goals[idx]
        # Leave the top ~18px clear for the G# index pill.
        body_top = y0 + 18
        body_bot = y1 - 6
        body_mid = (body_top + body_bot) / 2
        if status == PENDING:
            left = goal_time_left(self.mdp, idx, self.mdp.current_state, live)
            color = _urgency(left, self._initial_left[idx])
            time_size = max(10, min(14, self.cell // 6))
            reward_size = max(8, min(11, self.cell // 8))
            time_id = self.canvas.create_text(
                cx, body_mid - 4, text=f"{_fmt_time(left)} sec",
                font=_font(time_size, True), fill=color,
            )
            self.live_texts.append((time_id, "time", idx))
            if not self.show_values:
                self.canvas.create_text(
                    cx, body_bot - 2, text=_fmt_reward(goal.reward),
                    font=_font(reward_size, True), fill=_GREEN_INK,
                )
            return
        if status == ON_TIME:
            self._mark(cx, body_mid - 6, "check", "#1B4332", 8)
            self.canvas.create_text(
                cx, body_mid + 12, text=_fmt_reward(goal.reward),
                font=_font(max(8, self.cell // 9), True), fill="#1B4332",
            )
            return
        word, ink = ("late", _LATE_INK) if status == LATE else ("missed", _RED)
        self.canvas.create_text(
            cx, body_mid, text=word, font=_font(max(10, self.cell // 8), True), fill=ink
        )

    def _paint_special(self, x0: float, y0: float, x1: float, y1: float, cell: SpecialCell, active: bool) -> None:
        cx = (x0 + x1) / 2
        ink = PALETTE["special_active_fg"] if active else PALETTE["special_used_fg"]
        # Cell color + S# pill show active/used; keep multiplier and labeled fuel capacity.
        body_top = y0 + 18
        body_bot = y1 - 8
        mid = (body_top + body_bot) / 2
        mult_size = max(11, min(15, self.cell // 6))
        fuel_size = max(7, min(10, self.cell // 9))
        self.canvas.create_text(
            cx, mid - 6, text=_fmt_mult(cell.effect), font=_font(mult_size, True), fill=ink
        )
        self.canvas.create_text(
            cx, body_bot, text=f"Fuel: {_fmt_fuel(cell.fuel)}", font=_font(fuel_size, True), fill=ink
        )

    def _deadline_badge(self, x0: float, y0: float, x1: float, idx: int, live: float) -> None:
        left = goal_time_left(self.mdp, idx, self.mdp.current_state, live)
        color = _urgency(left, self._initial_left[idx])
        phrase = f"{_fmt_time(left)} sec  {_fmt_reward(self.mdp.goals[idx].reward)}"
        cx = (x0 + x1) / 2
        width = min(x1 - x0 - 12, max(52, 7.2 * len(phrase)))
        top = y0 + 6
        self._poly(cx - width / 2, top, cx + width / 2, top + 16, 8, "#FFFFFF")
        text_id = self.canvas.create_text(cx, top + 8, text=phrase, font=_font(8, True), fill=color)
        self.live_texts.append((text_id, "phrase", idx))

    def _activation_badge(self, x0: float, y0: float, x1: float, cell: SpecialCell, active: bool) -> None:
        phrase = f"{'ON' if active else 'OFF'}  {_fmt_mult(cell.effect)}"
        cx = (x0 + x1) / 2
        width = min(x1 - x0 - 12, max(52, 7.2 * len(phrase)))
        top = y0 + 6
        ink = PALETTE["special_active_fg"] if active else PALETTE["special_used_fg"]
        self._poly(cx - width / 2, top, cx + width / 2, top + 16, 8, "#FFFFFF")
        self.canvas.create_text(cx, top + 8, text=phrase, font=_font(8, True), fill=ink)

    def _activation_dot(self, x1: float, y1: float, active: bool) -> None:
        color = "#C46B2A" if active else "#B7B0A4"
        self.canvas.create_oval(x1 - 14, y1 - 14, x1 - 6, y1 - 6, fill=color, outline="")

    def _mark(self, cx: float, cy: float, kind: str, color: str, size: float) -> None:
        if kind == "check":
            self.canvas.create_line(
                cx - size, cy,
                cx - size * 0.25, cy + size * 0.7,
                cx + size, cy - size * 0.65,
                fill=color, width=2.4, capstyle="round", joinstyle="round",
            )
            return
        self.canvas.create_line(cx - size, cy - size, cx + size, cy + size, fill=color, width=2.4, capstyle="round")
        self.canvas.create_line(cx + size, cy - size, cx - size, cy + size, fill=color, width=2.4, capstyle="round")

    def _h_bar(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        frac: float,
        track: str,
        fill: str,
        kind: str,
        idx: int | None,
    ) -> None:
        self.canvas.create_rectangle(x, y, x + width, y + height, fill=track, outline="")
        frac = max(0.0, min(1.0, frac))
        bar = self.canvas.create_rectangle(x, y, x + width * frac, y + height, fill=fill, outline="")
        self.live_bars.append((bar, x, y, width, height, kind, idx))

    def _fuel_bar(self, x: float, y: float, width: float, height: float, frac: float, fill: str, steps: int) -> None:
        self.canvas.create_rectangle(x, y, x + width, y + height, fill="#F4F7F6", outline="")
        frac = max(0.0, min(1.0, frac))
        if frac > 0:
            self.canvas.create_rectangle(x, y, x + width * frac, y + height, fill=fill, outline="")
        if 1 < steps <= 12:
            step_w = width / steps
            for i in range(1, steps):
                tick = x + i * step_w
                self.canvas.create_line(tick, y, tick, y + height, fill="#FFFFFF")

    def _status_badge(self, x0: float, y0: float, x1: float, status: int) -> None:
        if status == ON_TIME:
            word, ink = "on time", "#1B4332"
        elif status == LATE:
            word, ink = "late", _LATE_INK
        else:
            word, ink = "missed", _RED
        cx = (x0 + x1) / 2
        width = min(x1 - x0 - 28, max(46, 6.6 * len(word) + 12))
        top = y0 + 6
        self._poly(cx - width / 2, top, cx + width / 2, top + 16, 8, "#FFFFFF")
        self.canvas.create_text(cx, top + 8, text=word, font=_font(8, True), fill=ink)

    def _pill(self, cx: float, cy: float, text: str, fill: str, ink: str, size: int = 8) -> None:
        width = max(16, 5.8 * len(text) + 8)
        height = size + 6
        self._poly(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2, 6, fill)
        self.canvas.create_text(cx, cy, text=text, font=_font(size, True), fill=ink)

    def _paint_indexes(self) -> None:
        for loc, number in self.goal_numbers.items():
            x0, y0, _x1, _y1 = self._cell_box(*loc)
            self._pill(x0 + 14, y0 + 10, f"G{number}", "#FFFFFF", "#1B4332", 7)
        for loc, number in self.special_numbers.items():
            x0, y0, _x1, _y1 = self._cell_box(*loc)
            drop = 14 if loc in self.goal_numbers else 0
            self._pill(x0 + 14, y0 + 10 + drop, f"S{number}", "#FFFFFF", "#6B3A12", 7)

    def _trajectory_locs(self) -> list[Grid_Loc]:
        action = self.ai_recommended_action
        root = self.plan_tree
        if root is None or action is None or action not in root.children:
            return []
        child = root.children[action]
        steps = extract_plan_path(child, max_depth=18, min_visits=2, mdp=self.mdp)
        here = self.mdp.current_state.loc
        locs: list[Grid_Loc] = []
        seen = {here}
        for loc in (child.state.loc, *(step.state.loc for step in steps)):
            if loc in seen:
                break
            seen.add(loc)
            locs.append(loc)
        return locs

    def _paint_history(self) -> None:
        """Draw the cells visited so far, from the start to the current location."""
        locs: list[Grid_Loc] = []
        for loc in self.visited_path:
            if not locs or locs[-1] != loc:
                locs.append(loc)
        if len(locs) < 2:
            return
        points: list[float] = []
        for loc in locs:
            x0, y0, x1, y1 = self._cell_box(*loc)
            points.extend(((x0 + x1) / 2, (y0 + y1) / 2))
        self.canvas.create_line(*points, fill="#FFFFFF", width=5, capstyle="round", joinstyle="round")
        self.canvas.create_line(*points, fill="#C45C26", width=2.4, capstyle="round", joinstyle="round")
        # Number each distinct landing after the start (revisits keep a new number).
        for step, loc in enumerate(locs[1:], start=1):
            _x0, y0, x1, _y1 = self._cell_box(*loc)
            self._pill(x1 - 14, y0 + 12, str(step), "#C45C26", "#FFFFFF", 8)

    def _paint_trajectory(self) -> None:
        locs = self._trajectory_locs()
        if not locs:
            return
        here = self.mdp.current_state.loc
        points: list[float] = []
        for loc in (here, *locs):
            x0, y0, x1, y1 = self._cell_box(*loc)
            points.extend(((x0 + x1) / 2, (y0 + y1) / 2))
        self.canvas.create_line(*points, fill="#FFFFFF", width=5, capstyle="round", joinstyle="round")
        self.canvas.create_line(*points, fill="#1D4E89", width=2.4, capstyle="round", joinstyle="round")
        seen: set[Grid_Loc] = set()
        step = 1
        for loc in locs:
            if loc in seen:
                continue
            seen.add(loc)
            _x0, y0, x1, _y1 = self._cell_box(*loc)
            self._pill(x1 - 14, y0 + 12, str(step), "#1D4E89", "#FFFFFF", 8)
            step += 1

    def _paint_values(self) -> None:
        if self.plan_tree is None:
            return
        chosen = self.ai_recommended_action
        grouped: dict[Grid_Loc, list[tuple[int, float, bool]]] = {}
        for action, child_state, visits, q_mean, _comps in root_action_stats(self.plan_tree):
            grouped.setdefault(child_state.loc, []).append((visits, q_mean, action == chosen))
        for loc, rows in grouped.items():
            x0, _y0, x1, y1 = self._cell_box(*loc)
            cx = (x0 + x1) / 2
            bottom = y1 - 4
            for visits, q_mean, is_chosen in rows:
                fill = "#D7F6FB" if is_chosen else "#FFF4D6"
                ink = "#03045E" if is_chosen else "#7F4F24"
                width = 74
                height = 28
                top = bottom - height
                self._poly(cx - width / 2, top, cx + width / 2, bottom, 8, fill)
                self.canvas.create_text(cx, top + 9, text=f"n {visits}", font=_font(8, True), fill=ink)
                self.canvas.create_text(cx, top + 20, text=f"Q {q_mean:+.1f}", font=_font(8, True), fill=ink)
                bottom = top - 3

    def _paint_tools(self) -> None:
        if self.paused and self.started:
            self._tool_button(self.start_box, "Paused", on=False, fill="#F4A261", ink="#FFFFFF")
        elif self.started:
            self._tool_button(self.start_box, "Running", on=False, fill="#E7EEF2", ink=_MUTED)
        else:
            self._tool_button(self.start_box, "Start game", on=False, fill="#2A9D8F", ink="#FFFFFF")
        self._tool_button(self.trajectory_box, "Path", self.show_trajectory)
        self._tool_button(self.history_box, "Trail", self.show_history)
        self._tool_button(self.values_box, "Values", self.show_values)
        self._tool_button(self.reset_box, "Reset", on=False)

    def _tool_button(
        self,
        box: tuple[float, float, float, float],
        text: str,
        on: bool,
        fill: str | None = None,
        ink: str | None = None,
    ) -> None:
        x1, y1, x2, y2 = box
        if fill is None or ink is None:
            fill, ink = ("#1D3557", "#FFFFFF") if on else ("#FFFFFF", _INK)
        self._poly(x1, y1, x2, y2, 10, fill)
        self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=text, font=_font(9, True), fill=ink)

    def _paint_meter(self, seconds: float) -> None:
        x1, y1, x2, y2 = self.meter_box
        _bg, fg, fill = _timer_colors(seconds)
        label = f"User Time: {seconds:.2f} sec"
        self.meter_text_id = self.canvas.create_text(
            x1 + 4, (y1 + y2) / 2, text=label, anchor="w", font=_font(9, True), fill=fg
        )
        bar_x = x1 + 148
        bar_w = max(20.0, x2 - bar_x)
        cy = (y1 + y2) / 2
        self.meter_track_id = self.canvas.create_rectangle(bar_x, cy - 3, bar_x + bar_w, cy + 3, fill="#E6EEF2", outline="")
        frac = max(0.0, min(1.0, seconds / 4.0))
        self.meter_bar_id = self.canvas.create_rectangle(bar_x, cy - 3, bar_x + bar_w * frac, cy + 3, fill=fill, outline="")
        self.live_bars.append((self.meter_bar_id, bar_x, cy - 3, bar_w, 6, "meter", None))

    def _paint_live(self, live: float) -> None:
        if self._shown_statuses(live) != self._painted_statuses:
            self._paint(live)
            return
        state = self.mdp.current_state
        total = self.mdp.horizon
        remaining = self._remaining(live)
        bg, fg, bar_color = _budget_colors(remaining, total)
        self.canvas.itemconfigure(self.time_face_id, fill=bg)
        self.canvas.itemconfigure(self.time_label_id, fill=fg)
        self.canvas.itemconfigure(self.time_text_id, text=_fmt_time(remaining), fill=fg)

        for item_id, kind, idx in self.live_texts:
            left = goal_time_left(self.mdp, idx, self.mdp.current_state, live)
            color = _urgency(left, self._initial_left[idx])
            if kind == "unit":
                self.canvas.itemconfigure(item_id, fill=color)
                continue
            if kind == "phrase":
                text = f"{_fmt_time(left)} sec  {_fmt_reward(self.mdp.goals[idx].reward)}"
            elif kind == "sec":
                text = f"{_fmt_time(left)} sec"
            else:
                text = f"{_fmt_time(left)} sec"
            self.canvas.itemconfigure(item_id, text=text, fill=color)

        for bar_id, x, y, width, height, kind, idx in self.live_bars:
            if kind == "budget":
                frac = 0.0 if total <= 0 else max(0.0, min(1.0, remaining / total))
                color = bar_color
            elif kind == "goal" and idx is not None:
                left = goal_time_left(self.mdp, idx, self.mdp.current_state, live)
                if state.goals[idx] != PENDING:
                    frac = 0.0
                else:
                    frac = 0.0 if left <= 0 else min(1.0, left / self._initial_left[idx])
                color = _bar_fill(left, self._initial_left[idx])
            elif kind == "meter":
                frac = max(0.0, min(1.0, live / 4.0))
                _track, _ink, color = _timer_colors(live)
            else:
                continue
            self.canvas.coords(bar_id, x, y, x + width * frac, y + height)
            self.canvas.itemconfigure(bar_id, fill=color)

        _meter_bg, meter_fg, _meter_fill = _timer_colors(live)
        self.canvas.itemconfigure(
            self.meter_text_id, text=f"User Time: {live:.2f} sec", fill=meter_fg
        )

    def reset(self) -> None:
        self.waiting_for_human = False
        self.started = False
        self.paused = False
        self._paused_at = None
        self._cancel_timers()
        self.mdp.reset()
        self.visited_path = [self.mdp.current_state.loc]
        self.ai_recommended_action = None
        self.plan_tree = None
        self.plan_exp = None
        self.contrast_exp = None
        self.val_exp = None
        self.rephrased = {}
        self._trajectory_idle = None
        if hasattr(self, "explain_text"):
            self._show_explanation("Start the game to plan.")
            self._set_notice("Not sent.")
        self.step_count = 0
        self.total_dodeling_time = 0.0
        self.last_decision_time = 0.0
        self.current_decision_time = 0.0
        self.final_goal_payout = 0.0
        self._capacity = None
        self._last_state = None
        self._paint(0.0)

    def run(self) -> None:
        self.root.mainloop()


def _contains(box: tuple[float, float, float, float], x: float, y: float) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def main(config_path: str | None = None) -> None:
    NiceSimApp(config_path).run()
