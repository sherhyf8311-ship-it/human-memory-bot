"""Shared memory-policy helpers: visibility, decay, salience and profiles.

Kept free of database access so the write pipeline, the prompt layer and the
review worker all apply the exact same rules.
"""

from __future__ import annotations

import json
import math
from typing import Any

VISIBILITIES = ("global", "group", "restricted")
DECAY_CLASSES = ("temporary", "episode", "thread", "stable", "shared")
MODALITIES = ("asserted", "corrected", "negative", "uncertain")
POLARITIES = ("positive", "negative", "neutral")

# Half-lives in days for each decay class. A memory never disappears from the
# database by itself: decay only lowers its recall priority/accessibility.
_HALF_LIFE_DAYS = {
    "temporary": 1.0,
    "episode": 30.0,
    "thread": 90.0,
    "stable": 365.0,
    "shared": 180.0,
}
_STABLE_KINDS = {
    "身份", "学业", "职业", "所在地", "家庭", "性格", "偏好", "习惯",
    "技能", "观点", "目标",
}


def parse_allowed_groups(raw: Any) -> list[int]:
    if isinstance(raw, (list, tuple, set)):
        values = raw
    else:
        text = str(raw or "").strip()
        if not text:
            return []
        try:
            loaded = json.loads(text)
            values = loaded if isinstance(loaded, list) else text.split(",")
        except (TypeError, ValueError):
            values = text.split(",")
    out: set[int] = set()
    for item in values:
        try:
            gid = int(item)
        except (TypeError, ValueError):
            continue
        if gid > 0:
            out.add(gid)
    return sorted(out)


def visibility_for(
    *,
    scope: str,
    requested: Any,
    group_id: int,
    silent_groups: set[int] | None = None,
) -> tuple[str, list[int]]:
    """Resolve a memory's visibility and allowed group list.

    Silent observation rooms never export facts to other rooms, even when a
    model claims the fact is global.
    """
    vis = str(requested or "").strip().lower()
    if vis not in VISIBILITIES:
        vis = "global" if str(scope or "global").strip().lower() == "global" else "group"
    gids = {int(g) for g in (silent_groups or set()) if int(g)}
    if vis == "global" and group_id in gids:
        vis = "group"
    if vis in ("group", "restricted"):
        allowed = [int(group_id)] if int(group_id) else []
    else:
        allowed = []
    return vis, allowed


def fact_visibility(fact: Any, group_id: int) -> bool:
    """Whether a memory/fact may be used while speaking in this group."""
    if not isinstance(fact, dict):
        return False
    vis = str(fact.get("visibility") or "").strip().lower()
    if not vis:
        scope = str(fact.get("scope") or "global").strip().lower()
        vis = "global" if scope == "global" else "group"
    if vis == "global":
        return True
    allowed = parse_allowed_groups(fact.get("allowed_groups"))
    if int(group_id or 0) in allowed:
        return True
    origin = fact.get("origin_group_id")
    if origin is None:
        origin = fact.get("group_id")
    try:
        return int(origin or 0) == int(group_id or 0) and int(group_id or 0) > 0
    except (TypeError, ValueError):
        return False


def decay_class_for(kind: str, statement: str = "") -> str:
    kind = str(kind or "").strip()
    if kind in _STABLE_KINDS:
        return "stable"
    if kind in ("经历", "其他"):
        return "episode"
    return "stable"


def base_salience(decay_class: str, importance: int = 3) -> float:
    cls = str(decay_class or "stable")
    bonus = max(0, min(5, int(importance or 3))) * 0.02
    if cls == "shared":
        return min(0.95, 0.65 + bonus)
    if cls == "temporary":
        return min(0.8, 0.40 + bonus)
    if cls == "episode":
        return min(0.9, 0.50 + bonus)
    return min(0.95, 0.55 + bonus)


def _float(value: Any, default: float = 0.5) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def memory_expired(item: Any, now: int) -> bool:
    if not isinstance(item, dict):
        return True
    valid_to = _int(item.get("valid_to"), 0)
    if valid_to and valid_to <= int(now):
        return True
    status = str(item.get("status") or "active").lower()
    if status in ("superseded", "deleted"):
        return True
    cls = str(item.get("decay_class") or "stable").lower()
    if cls == "temporary":
        last = _int(item.get("last_reinforced_at") or item.get("last_seen_ts"), 0)
        if last and int(now) - last > 3 * 86400:
            return True
    return False


def effective_salience(item: Any, now: int) -> float:
    if not isinstance(item, dict):
        return 0.0
    base = _float(item.get("salience"), 0.5)
    cls = str(item.get("decay_class") or "stable").lower()
    half_life = _HALF_LIFE_DAYS.get(cls, 365.0)
    last = _int(
        item.get("last_reinforced_at")
        or item.get("last_confirmed_at")
        or item.get("last_seen_ts"),
        0,
    )
    if last <= 0:
        return base
    days = max(0.0, (int(now) - last) / 86400.0)
    if days <= 0:
        return base
    decay = math.pow(0.5, days / half_life)
    return max(0.0, base * decay)


def sort_facts_for_recall(
    facts: list[dict[str, Any]],
    group_id: int,
    now: int,
    boost_groups: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Visible facts ranked by effective salience; facts originating in
    ``boost_groups`` get a +0.2 salience bonus so 加强群's people/events rank
    ahead of same-strength facts from other rooms."""

    def _score(fact: dict[str, Any]) -> float:
        score = effective_salience(fact, now)
        if boost_groups:
            origin = fact.get("origin_group_id")
            try:
                if origin is not None and int(origin) in boost_groups:
                    score = min(1.0, score + 0.2)
            except (TypeError, ValueError):
                pass
        return score

    visible = [
        f
        for f in facts
        if isinstance(f, dict)
        and fact_visibility(f, group_id)
        and not memory_expired(f, now)
    ]
    visible.sort(key=_score, reverse=True)
    return visible


def visibility_safe_summary(
    nickname: str, summary: str, facts: list[dict[str, Any]], group_id: int
) -> str:
    """A stored summary may blend private facts from other groups; rebuild a
    visible-only fallback when that happens. Without a complete visible fact
    list we cannot prove the stored summary is safe, so return empty."""
    if not summary:
        return ""
    if not facts:
        return ""
    visible = [
        f
        for f in facts
        if isinstance(f, dict) and fact_visibility(f, group_id)
    ]
    if len(visible) == len(facts):
        return summary
    parts = [
        str(f.get("value") or "").strip()
        for f in visible
        if str(f.get("value") or "").strip()
    ]
    if not parts:
        return ""
    name = str(nickname or "").strip() or "TA"
    return f"{name}：" + "；".join(parts[:8])[:300]
