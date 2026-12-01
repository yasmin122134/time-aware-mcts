"""Visual styles, colors, and layout helpers for grid simulation with dodeling penalty."""

from __future__ import annotations

import tkinter as tk

# Color palette
PALETTE = {
    "bg_main": "#F4F7F6",
    "bg_card": "#FFFFFF",
    "text": "#1D3557",
    "text_muted": "#6C757D",
    "border": "#D8E2DC",
    # Grid cell backgrounds
    "empty": "#F8F9FA",
    "wall": "#495057",
    "wall_fg": "#F8F9FA",
    "start": "#E0FBFC",
    "goal": "#95D5B2",
    "goal_fg": "#1B4332",
    "agent": "#2A9D8F",
    "agent_fg": "#FFFFFF",
    # Special cell effect
    "special_active": "#F4A261",
    "special_active_fg": "#4A2800",
    "special_used": "#E9D8A6",
    "special_used_fg": "#6C757D",
    # MCTS evaluations
    "mcts_chosen": "#90E0EF",
    "mcts_candidate": "#CAF0F8",
    "accent": "#264653",
    # Timer & Dodeling styles
    "timer_bg_low": "#D8F3DC",      # Greenish when quick
    "timer_fg_low": "#1B4332",
    "timer_bg_mid": "#FFE8D6",      # Amber when thinking
    "timer_fg_mid": "#C85103",
    "timer_bg_high": "#FCE1E4",     # Red when taking a long time
    "timer_fg_high": "#C9184A",
    # XAI Path styles
    "plan_path": "#B7E4C7",         # Mint green for imagined future
    "plan_path_fg": "#1B4332",
    "chosen_path": "#90E0EF",       # Cyan for contrastive chosen
    "chosen_path_fg": "#03045E",
    "foil_path": "#FFD166",         # Warm amber for contrastive foil
    "foil_path_fg": "#7F4F24",
    "both_path": "#D8BBFF",         # Lilac for overlapping path
    "both_path_fg": "#3C096C",
}

ARROWS: dict[str, str] = {
    "up": "↑",
    "down": "↓",
    "left": "←",
    "right": "→",
}


def _wheel_steps(event: tk.Event) -> int:
    return int(-event.delta / 120) or (-1 if event.delta > 0 else 1)


def vertical_scroller(
    parent: tk.Widget,
    *,
    bg: str,
    on_width=None,
) -> tuple[tk.Frame, tk.Frame]:
    """A frame whose contents scroll when they are taller than the window.

    Pack the outer frame. Put widgets in the inner frame.
    """
    outer = tk.Frame(parent, bg=bg)
    canvas = tk.Canvas(outer, bg=bg, highlightthickness=0)
    canvas._scrolls_vertically = True  # type: ignore[attr-defined]
    bar = tk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(canvas, bg=bg)
    window = canvas.create_window((0, 0), window=inner, anchor="nw")

    def _fit_contents(_event: tk.Event | None = None) -> None:
        canvas.configure(scrollregion=canvas.bbox("all") or (0, 0, 0, 0))

    def _fit_width(event: tk.Event) -> None:
        canvas.itemconfigure(window, width=event.width)
        if on_width is not None:
            on_width(event.width)

    inner.bind("<Configure>", _fit_contents)
    canvas.bind("<Configure>", _fit_width)
    return outer, inner


def scrolled_text(parent: tk.Widget, **kwargs) -> tuple[tk.Frame, tk.Text]:
    """A text box with a vertical scrollbar and mouse-wheel scrolling."""
    bg = kwargs.get("bg", "#F8F9FA")
    frame = tk.Frame(parent, bg=bg)
    bar = tk.Scrollbar(frame, orient="vertical")
    text = tk.Text(frame, yscrollcommand=bar.set, **kwargs)
    bar.configure(command=text.yview)
    bar.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)

    def _wheel(event: tk.Event) -> str:
        text.yview_scroll(_wheel_steps(event), "units")
        return "break"

    text.bind("<MouseWheel>", _wheel)
    return frame, text


def enable_pointer_scroll(root: tk.Misc) -> None:
    """Scroll whichever explanation is under the pointer, without clicking it first."""

    def _wheel(event: tk.Event):
        widget = root.winfo_containing(root.winfo_pointerx(), root.winfo_pointery())
        while widget is not None:
            if isinstance(widget, tk.Text) or getattr(widget, "_scrolls_vertically", False):
                widget.yview_scroll(_wheel_steps(event), "units")
                return "break"
            widget = getattr(widget, "master", None)
        return None

    root.bind_all("<MouseWheel>", _wheel)


def center_window(root: tk.Tk, width: int = 1040, height: int = 800) -> None:
    root.update_idletasks()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    x = max(0, (sw - width) // 2)
    y = max(0, (sh - height) // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")
