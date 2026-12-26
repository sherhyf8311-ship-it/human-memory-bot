"""Deterministic time layers for the memory graph.

Per-occurrence interaction events and entity mentions, both stamped with the
REAL message time. Rebuilding them from stored messages costs zero tokens;
live recording hooks next to the existing edge recorder so freshness accrues
even while LLM extraction is paused.
"""

from __future__ import annotations

import re

AT_RE = re.compile(r"@(\d{5,12})")


def at_events_from_message(
    group_id: int,
    user_id: int,
    content: str,
    ts: int,
    message_id: int | None,
) -> list[tuple[int, int, int, str, int, int | None]]:
    """(group, src, dst, kind, ts, message_id) tuples for @-mentions in stored
    content. Same parse as the proven at-edge rebuild (@QQ号, 5-12 digits)."""
    targets = {int(qq) for qq in AT_RE.findall(content or "")}
    targets.discard(int(user_id))
    return [
        (int(group_id), int(user_id), int(t), "at", int(ts), message_id)
        for t in sorted(targets)
    ]


def _joins(ch: str) -> bool:
    return bool(ch) and ch.isascii() and (ch.isalnum() or ch == "_")


def _named(content: str, low: str, name: str) -> bool:
    """Entity named in the content. ASCII is case-insensitive and must sit on
    word edges, so "AI" does not fire inside "said" and "6.3" not in "6.30".
    Chinese characters count as edges, so "6.3出分" still matches."""
    if not name.isascii():
        return name in content
    key = name.lower()
    start = 0
    while True:
        at = low.find(key, start)
        if at < 0:
            return False
        left = low[at - 1] if at else ""
        right = low[at + len(key)] if at + len(key) < len(low) else ""
        if not _joins(left) and not _joins(right):
            return True
        start = at + 1


def mention_events_from_message(
    group_id: int,
    user_id: int,
    content: str,
    ts: int,
    message_id: int | None,
    names: dict[str, int],
) -> list[tuple[int, int, int, int, int | None]]:
    """(group, user, entity_id, ts, message_id) for every known entity named
    in the content (one event per entity per message). `names` carries the
    deterministic spellings as well, so a canonical name and its alias count
    once, not twice."""
    text = content or ""
    low = text.lower()
    hits: list[tuple[int, int, int, int, int | None]] = []
    seen: set[int] = set()
    for name, eid in names.items():
        if len(name) < 2 or int(eid) in seen:
            continue
        if _named(text, low, name):
            seen.add(int(eid))
            hits.append((int(group_id), int(user_id), int(eid), int(ts), message_id))
    return hits


async def backfill_from_messages(store) -> tuple[int, int, int]:
    """Rebuild the time layers from every stored human message: @-events into
    edge_events, entity mentions into entity_mentions, and real first/last
    times onto user_entities / entities rows. Zero tokens, idempotent."""
    names = await store.all_entity_names()
    opted_out = {
        r[0] for r in await store.db.execute_fetchall("SELECT user_id FROM optouts")
    }
    forgotten = {
        int(k.split(":")[1]): int(v)
        for k, v in await store.db.execute_fetchall(
            "SELECT key,value FROM meta WHERE key GLOB 'forgotten_before:*'"
        )
    }

    def allowed(uid: int, ts: int) -> bool:
        return uid not in opted_out and ts > forgotten.get(uid, 0)

    rows = await store.db.execute_fetchall(
        "SELECT message_id, group_id, user_id, content, ts FROM messages WHERE is_bot=0"
    )
    events: list = []
    mentions: list = []
    spans: dict[tuple[int, int, int], list[int]] = {}
    for message_id, group_id, user_id, content, ts in rows:
        if not allowed(user_id, ts):
            continue
        events.extend(
            event
            for event in at_events_from_message(
                int(group_id), int(user_id), content or "", int(ts), message_id
            )
            if allowed(event[2], ts)
        )
        for _g, _u, eid, _t, _mid in mention_events_from_message(
            int(group_id), int(user_id), content or "", int(ts), message_id, names
        ):
            mentions.append((int(group_id), int(user_id), eid, int(ts), message_id))
            span = spans.setdefault(
                (int(group_id), int(user_id), eid), [0, int(ts), int(ts)]
            )
            span[0] += 1
            span[1] = min(span[1], int(ts))
            span[2] = max(span[2], int(ts))
    await store.add_edge_events(events)
    await store.add_entity_mentions(mentions)
    for (g, u, e), (n, lo, hi) in spans.items():
        await store.link_user_entity(g, u, e, first_ts=lo, last_ts=hi, occurrences=n)
    ent_lo: dict[int, int] = {}
    ent_hi: dict[int, int] = {}
    for (_g, _u, e), (_n, lo, hi) in spans.items():
        ent_lo[e] = min(ent_lo.get(e, lo), lo)
        ent_hi[e] = max(ent_hi.get(e, hi), hi)
    for eid, lo in ent_lo.items():
        await store.refresh_entity_times(eid, lo, ent_hi[eid])
    return len(events), len(mentions), len(spans)


async def record_mentions_live(
    store,
    group_id: int,
    user_id: int,
    content: str,
    ts: int,
    message_id: int | None,
    names: dict[str, int],
) -> int:
    """Live mention recording for one message (real time, zero tokens)."""
    hits = mention_events_from_message(
        group_id, user_id, content, ts, message_id, names
    )
    if not hits:
        return 0
    await store.add_entity_mentions(hits)
    for _g, _u, eid, _t, _mid in hits:
        await store.link_user_entity(group_id, user_id, eid, first_ts=ts, last_ts=ts)
        await store.refresh_entity_times(eid, ts, ts)
    return len(hits)
