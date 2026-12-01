"""Ask a model to rephrase one explanation, without adding facts.

This is separate from ``xai_llm``. The notes are built first. The model only
rearranges those notes into a short, spoken paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass

from time_aware_mcts.xai.contrastive import ContrastiveExplanation
from time_aware_mcts.xai.plan_next import PlanNextExplanation
from time_aware_mcts.xai.val_explain import ValExplanation
from time_aware_mcts.xai_rephrase.notes import note_for

MODES: tuple[str, ...] = ("plan_next", "contrastive", "val", "clear")

SYSTEM = """\
You rewrite a note for a player who is about to move on a grid.
Use only facts that appear in the note.
Do not add reasons, numbers, goals, places, or warnings that are not written.
Do not mention search, trees, visits, or Q-values unless the note uses those words.
Write one short paragraph of two to four sentences.
Sound like a person explaining the move, not like a report.
"""

_TASK = {
    "plan_next": "Rewrite the plan. Keep the move, the following steps, and the time left.",
    "contrastive": (
        "Rewrite the comparison. Keep the three section labels "
        "(Chosen move, Alternative move, Comparison) and the facts under each."
    ),
    "val": "Rewrite the value note. Keep what the return is made of.",
    "clear": (
        "You have the plan, the comparison, and the value note. "
        "Keep the facts that make the move easiest to understand, and leave the rest out. "
        "Do not add facts."
    ),
}


@dataclass(frozen=True)
class Rephrased:
    mode: str
    sentence: str
    source: str
    provider: str = ""
    used_fallback: bool = False
    error: str | None = None


def rephrase_explanation(
    mode: str,
    *,
    plan: PlanNextExplanation,
    contrast: ContrastiveExplanation,
    val: ValExplanation,
    client=None,
) -> Rephrased:
    """Return a spoken paragraph. If no model is available, return the notes unchanged."""
    if mode not in MODES:
        raise ValueError(f"unknown explanation mode {mode!r}")
    source = note_for(mode, plan=plan, contrast=contrast, val=val)
    if client is None:
        from time_aware_mcts.xai_llm.client import get_default_client

        client = get_default_client()
    if not client.ping():
        return Rephrased(
            mode=mode,
            sentence=source,
            source=source,
            provider=getattr(client, "name", ""),
            used_fallback=True,
            error="No language model is configured.",
        )
    user = f"{_TASK[mode]}\n\nNote:\n{source}"
    try:
        text = client.complete(system=SYSTEM, user=user).strip()
    except Exception as exc:
        return Rephrased(
            mode=mode,
            sentence=source,
            source=source,
            provider=getattr(client, "name", ""),
            used_fallback=True,
            error=str(exc),
        )
    if not text:
        return Rephrased(
            mode=mode,
            sentence=source,
            source=source,
            provider=getattr(client, "name", ""),
            used_fallback=True,
            error="The model returned an empty reply.",
        )
    return Rephrased(
        mode=mode,
        sentence=text,
        source=source,
        provider=getattr(client, "name", ""),
    )
