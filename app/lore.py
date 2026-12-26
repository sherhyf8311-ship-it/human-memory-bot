"""Optional custom lore injection (empty by default).

Add entries as `(label, triggers, context, text)` to inject background facts
when the conversation touches certain names. The default project ships with
no built-in lore so you can plug in your own world/character notes.
"""

from __future__ import annotations

from typing import Iterable, Sequence

LORE_ENTRIES: Sequence[tuple[str, tuple[str, ...], tuple[str, ...], str]] = ()


def recall_lore(texts: Iterable[str], limit: int = 3) -> list[tuple[str, str]]:
    """Return matching (label, text) entries for the given texts (empty by default)."""
    if not LORE_ENTRIES or limit <= 0:
        return []
    joined = chr(10).join(str(t) for t in texts if t)
    if not joined:
        return []
    hits: list[tuple[str, str]] = []
    for label, triggers, context, text in LORE_ENTRIES:
        if any(trigger in joined for trigger in triggers) and (
            not context or any(cue in joined for cue in context)
        ):
            hits.append((label, text))
            if len(hits) >= limit:
                break
    return hits
