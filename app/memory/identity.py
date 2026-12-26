"""One canonical identity index: QQ -> every known display name/alias.

The same QQ changes group cards and nicknames across groups and time.  Memory
extraction, review, recall and chat must all resolve those names to the same
person; this module is the single place that builds and matches that mapping.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import defaultdict
from typing import Any

_AT_QQ = re.compile(r"@\d{5,12}")
_NAME_RUNS = re.compile(r"[0-9a-z_]+|[\u3400-\u9fff]+")
_TRIM = " \t\r\n，,。.！!？?、；;：:~～…-—"

_GENERIC = {
    "群主",
    "管理员",
    "管理",
    "主人",
    "大佬",
    "老师",
    "同学",
    "朋友",
    "粉丝",
    "主播",
    "博主",
    "官方",
    "客服",
    "助手",
    "机器人",
    "楼主",
    "群友",
    "某人",
}


def clean_label(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).casefold().strip()


def _usable_label(label: Any) -> bool:
    value = str(label or "").strip()
    if not value:
        return False
    return bool(re.search(r"[0-9A-Za-z\u4e00-\u9fff]", value))


def _label_tokens(label: Any) -> set[str]:
    """Matchable pieces of a display name (小明(?) -> 小明, 小明@100035 -> 小明)."""
    value = clean_label(label)
    out: set[str] = set()
    if len(value) >= 2 and value not in _GENERIC:
        out.add(value)
    for part in _NAME_RUNS.findall(value):
        part = part.strip("_")
        if len(part) >= 2 and part not in _GENERIC and not part.isdigit():
            out.add(part)
    return out


def _remember_unique(items: list[str], value: str, limit: int = 24) -> None:
    if value and value not in items:
        items.append(value)
    if len(items) > limit:
        del items[: len(items) - limit]


class IdentityIndex:
    def __init__(self) -> None:
        self._raw: dict[int, list[str]] = defaultdict(list)
        self._clean: dict[int, set[str]] = defaultdict(set)
        self._tokens: dict[int, set[str]] = defaultdict(set)
        self._exact: dict[str, set[int]] = defaultdict(set)
        self._token_uids: dict[str, set[int]] = defaultdict(set)
        self._group_uids: dict[int, set[int]] = defaultdict(set)
        self._accounts: dict[int, str] = {}

    def add(
        self,
        uid: int,
        label: Any,
        *,
        group_id: int = 0,
        is_account: bool = False,
    ) -> None:
        try:
            uid = int(uid or 0)
        except (TypeError, ValueError):
            return
        if uid <= 0:
            return
        text = str(label or "").strip()[:60]
        if not _usable_label(text):
            return
        _remember_unique(self._raw[uid], text)
        cleaned = clean_label(text)
        if group_id:
            self._group_uids[int(group_id)].add(uid)
        if is_account and cleaned and cleaned not in _GENERIC:
            self._accounts[uid] = cleaned
        if not cleaned or cleaned in _GENERIC:
            return
        self._clean[uid].add(cleaned)
        if not cleaned.isdigit():
            self._exact[cleaned].add(uid)
        for token in _label_tokens(text):
            self._tokens[uid].add(token)
            self._token_uids[token].add(uid)

    def aliases_for(self, uid: int) -> list[str]:
        return list(self._raw.get(int(uid), ()))

    def clean_labels(self, uid: int) -> set[str]:
        return set(self._clean.get(int(uid), ()))

    def tokens_for(self, uid: int) -> set[str]:
        return set(self._tokens.get(int(uid), ()))

    def uids_in_groups(self, groups: Any) -> set[int]:
        out: set[int] = set()
        for gid in groups or ():
            try:
                out.update(self._group_uids.get(int(gid), ()))
            except (TypeError, ValueError):
                continue
        return out

    def all_uids(self) -> set[int]:
        return set(self._raw)

    def _disambiguate(
        self, ids: set[int], key: str, mentions: Any, accounts: Any
    ) -> int | None:
        if len(ids) == 1:
            return next(iter(ids))
        tagged = ids.intersection(int(x) for x in (mentions or ()))
        if len(tagged) == 1:
            return next(iter(tagged))
        account_hits = [
            uid for uid in ids if (accounts or {}).get(uid) == key
        ]
        if len(account_hits) == 1:
            return account_hits[0]
        return None

    def resolve(
        self,
        name: Any,
        *,
        allowed_uids: Any = None,
        mentions: Any = (),
        accounts: Any = None,
    ) -> tuple[int | None, list[str] | str]:
        key = clean_label(_AT_QQ.sub(" ", str(name or ""))).strip(_TRIM)
        if not key:
            return None, "名字是空的。"
        allowed = (
            {int(x) for x in allowed_uids}
            if allowed_uids is not None
            else None
        )

        def pool(ids: set[int]) -> set[int]:
            return ids if allowed is None else ids & allowed

        # 1) exact whole-label / exact token match (handles 小明 -> 小明(?))
        candidates = pool(self._exact.get(key, set()))
        if not candidates:
            candidates = pool(self._token_uids.get(key, set()))
        if candidates:
            uid = self._disambiguate(candidates, key, mentions, accounts)
            if uid is None:
                return None, "有好几个人都叫这个称呼，先问清楚是哪一个。"
            return uid, self.aliases_for(uid)

        # 2) substring match against every known label/token
        uids = allowed if allowed is not None else self.all_uids()
        found: list[tuple[int, int]] = []
        for uid in uids:
            labels = set(self._clean.get(uid, ())) | set(
                self._tokens.get(uid, ())
            )
            for label in labels:
                if len(label) < 2 or label.isdigit():
                    continue
                if key in label or label in key:
                    found.append((len(label), uid))
        if not found:
            return None, "不认识这个称呼。"
        best = max(size for size, _uid in found)
        winners = {uid for size, uid in found if size == best}
        uid = self._disambiguate(winners, key, mentions, accounts)
        if uid is None:
            return None, "有好几个人名字很像，先问清楚是哪一个。"
        return uid, self.aliases_for(uid)

    def uids_matching_text(self, text: str, candidates: Any = None) -> dict[int, str]:
        """For the automatic people context: which visible QQ names appear."""
        value = clean_label(text)
        if not value:
            return {}
        pool = (
            {int(x) for x in candidates}
            if candidates is not None
            else self.all_uids()
        )
        matches: dict[str, set[int]] = defaultdict(set)
        for uid in pool:
            labels = set(self._clean.get(uid, ())) | set(
                self._tokens.get(uid, ())
            )
            for label in labels:
                if len(label) < 2 or label.isdigit() or label in _GENERIC:
                    continue
                if label not in value:
                    continue
                if label.isascii() and not re.search(
                    r"(?<![a-z0-9_])" + re.escape(label) + r"(?![a-z0-9_])",
                    value,
                ):
                    continue
                matches[label].add(uid)
        out: dict[int, str] = {}
        for label in sorted(matches, key=len, reverse=True):
            ids = matches[label]
            if len(ids) != 1:
                continue
            uid = next(iter(ids))
            out.setdefault(uid, label)
        return out


async def build_identity_index(store: Any) -> IdentityIndex:
    idx = IdentityIndex()
    try:
        rows = await store.db.execute_fetchall(
            "SELECT user_id, nickname, aliases FROM profiles"
        )
    except Exception:  # noqa: BLE001
        rows = []
    for row in rows:
        uid = int(row["user_id"] or 0)
        if row["nickname"]:
            idx.add(uid, row["nickname"])
        try:
            aliases = json.loads(row["aliases"] or "[]")
        except (TypeError, ValueError):
            aliases = []
        if isinstance(aliases, list):
            for alias in aliases:
                idx.add(uid, alias)
    try:
        rows = await store.db.execute_fetchall(
            "SELECT group_id, user_id, qq_nickname, card, names FROM member_names"
        )
    except Exception:  # noqa: BLE001
        rows = []
    for row in rows:
        gid = int(row["group_id"] or 0)
        uid = int(row["user_id"] or 0)
        if row["qq_nickname"]:
            idx.add(uid, row["qq_nickname"], group_id=gid, is_account=True)
        if row["card"]:
            idx.add(uid, row["card"], group_id=gid)
        try:
            names = json.loads(row["names"] or "[]")
        except (TypeError, ValueError):
            names = []
        if isinstance(names, list):
            for name in names:
                idx.add(uid, name, group_id=gid)
    return idx


async def get_identity_index(store: Any, *, ttl: float = 30.0) -> IdentityIndex:
    now = time.monotonic()
    cached = getattr(store, "_identity_cache", None)
    if cached and cached[0] > now:
        return cached[1]
    idx = await build_identity_index(store)
    try:
        setattr(store, "_identity_cache", (now + ttl, idx))
    except Exception:  # noqa: BLE001
        pass
    return idx


def invalidate_identity_cache(store: Any) -> None:
    try:
        setattr(store, "_identity_cache", None)
    except Exception:  # noqa: BLE001
        pass


async def identity_prompt_block(store: Any, uids: Any) -> str:
    """Prompt lines mapping each QQ's display names to its aliases."""
    idx = await get_identity_index(store)
    lines: list[str] = []
    for uid in sorted({int(u) for u in uids if int(u or 0) > 0}):
        labels = [x for x in idx.aliases_for(uid) if x and not x.isdigit()]
        if len(labels) < 2:
            continue
        lines.append(f"- QQ {uid}：" + " / ".join(labels[:15]))
    return "\n".join(lines)
