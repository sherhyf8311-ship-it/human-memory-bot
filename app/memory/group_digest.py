"""Deterministic, zero-token answers about what a group is talking about."""

from __future__ import annotations

import re
import time

from ..safety import is_blocked
from .recall import clean, permitted

_ACTIVITY = re.compile(r"说|聊|讲|怎么样|情况|动态|干嘛|干吗|在忙|热闹|气氛|发生|讨论")
_NOT_GROUP_Q = re.compile(r"谁|那位|那个|这个人|是谁|认识|找|关系")


def match_group(settings, query: str) -> int | None:
    """A group the user names, by full config name or a short alias."""
    q = clean(query)
    names: dict[str, int] = {}
    for gid, name in settings.group_name_map.items():
        key = clean(str(name))
        if len(key) >= 2:
            names[key] = int(gid)
    for item in getattr(settings, "memory_group_aliases", "").split("|"):
        gid, sep, alias = item.partition(":")
        alias = clean(alias)
        # A one-word alias is the place, not necessarily the group ("示例联盟的分数").
        # Only count it when the sentence itself points at a group.
        if (
            sep
            and gid.strip().isdigit()
            and len(alias) >= 2
            and ("群" in q or alias == q)
        ):
            names[alias] = int(gid)
    hits = sorted(
        ((name, gid) for name, gid in names.items() if name in q),
        key=lambda item: -len(item[0]),
    )
    if not hits:
        return None
    if (
        len(hits) > 1
        and len(hits[0][0]) == len(hits[1][0])
        and hits[0][1] != hits[1][1]
    ):
        return None  # two groups share this short alias: ask which one
    return hits[0][1]


def asks_about_group(query: str) -> bool:
    q = clean(query)
    if _NOT_GROUP_Q.search(q):
        return False
    return bool(_ACTIVITY.search(q)) or bool(re.fullmatch(r"\w+", q))


async def group_fact(bot, group_id: int, before: int) -> dict | None:
    """One recent-messages digest, screened; None when nothing may be shown."""
    store = bot.store
    settings = bot.settings
    name = settings.group_name_map.get(int(group_id), f"群{group_id}")
    rows = await store.db.execute_fetchall(
        "SELECT nickname, content, ts FROM messages "
        "WHERE group_id=? AND is_bot=0 AND ts<? ORDER BY ts DESC, id DESC LIMIT 60",
        (int(group_id), before),
    )
    picked: list[tuple[str, str, str]] = []
    for nickname, content, ts in rows:
        text = " ".join(str(content or "").split())
        if len(text) < 2 or is_blocked(text, settings.blocked_keyword_list):
            continue
        if not permitted(text):
            continue
        who = str(nickname or "").strip()
        if not who or who.isdigit() or not permitted(who):
            who = "群友"
        picked.append(
            (time.strftime("%m-%d %H:%M", time.gmtime(ts + 8 * 3600)), who, text[:40])
        )
        if len(picked) >= 6:
            break
    if not picked:
        return None
    size = (getattr(getattr(bot, "rooms", None), "sizes", {}) or {}).get(int(group_id))
    head = f"你也在「{name}」" + (f"（{size} 人）" if size else "")
    lines = "；".join(f"{who}说：{text}" for _, who, text in reversed(picked))
    return {"key": "群动态", "value": (head + "。最近在聊：" + lines)[:220]}
