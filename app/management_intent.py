"""Trusted turn provenance and short-lived management receipts, independent of QQ."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

FOLLOWUP_SECONDS = 180


@dataclass(frozen=True)
class TurnMessage:
    number: int
    user_id: int
    group_id: int
    message_id: int | None
    ts: int
    text: str


@dataclass(frozen=True)
class IntentContext:
    group_id: int
    messages: tuple[TurnMessage, ...]
    now: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "messages",
            tuple(
                TurnMessage(**m) if isinstance(m, dict) else m for m in self.messages
            ),
        )

    def resolve(self, group: int, number: int, max_age: int) -> TurnMessage | None:
        if (
            type(self.group_id) is not int
            or self.group_id != group
            or type(self.now) is not int
        ):
            return None
        matches = [
            m
            for m in self.messages
            if isinstance(m, TurnMessage) and m.number == number
        ]
        if len(matches) != 1:
            return None
        m = matches[0]
        if any(type(v) is not int for v in (m.number, m.group_id, m.ts, m.user_id)):
            return None
        if m.group_id != group or m.user_id <= 0 or not 0 <= self.now - m.ts <= max_age:
            return None
        if m.message_id is not None and (
            type(m.message_id) is not int
            or not -(2**63) <= m.message_id < 2**63
            or sum(
                isinstance(x, TurnMessage) and x.message_id == m.message_id
                for x in self.messages
            )
            != 1
        ):
            return None
        return m


def compact(action: dict[str, Any]) -> dict[str, Any]:
    # Retain equality for replay checks without storing notice text or names.
    out = {
        k: action[k]
        for k in (
            "do",
            "intent",
            "source",
            "followup",
            "qq",
            "minutes",
            "on",
            "confirm",
        )
        if k in action
    }
    for field in ("text", "card", "title", "name", "id"):
        if field in action:
            out[field] = hashlib.sha256(str(action[field]).encode()).hexdigest()
    return out


@dataclass(frozen=True)
class Receipt:
    rid: str
    group_id: int
    requester: int | None
    source_message_id: int | None
    source_ts: int | None
    ts: int
    action: dict[str, Any]
    status: str
    reason: str

    def same_source(self, m: TurnMessage | None) -> bool:
        if not m or self.requester != m.user_id:
            return False
        if self.source_message_id is None and m.message_id is None:
            return self.source_ts == m.ts
        return self.source_message_id == m.message_id


class Receipts:
    def __init__(self, store: Any) -> None:
        self.store = store
        self.memory: dict[str, Receipt] = {}
        self.ready = False

    async def ensure(self):
        db = getattr(self.store, "db", None)
        if not all(
            callable(getattr(db, k, None))
            for k in ("execute", "execute_fetchall", "commit")
        ):
            return None
        if not self.ready:
            await db.execute("""CREATE TABLE IF NOT EXISTS management_receipts (
                rid TEXT PRIMARY KEY, group_id INTEGER, requester INTEGER,
                source_message_id INTEGER, source_ts INTEGER, ts INTEGER,
                action TEXT, status TEXT, reason TEXT)""")
            await db.execute(
                "CREATE INDEX IF NOT EXISTS management_recent ON management_receipts(group_id, ts)"
            )
            await db.commit()
            self.ready = True
        return db

    async def recent(self, group: int, now: int) -> list[Receipt]:
        db = await self.ensure()
        if db is None:
            self.memory = {
                k: r for k, r in self.memory.items() if now - r.ts < FOLLOWUP_SECONDS
            }
            return [
                r
                for r in reversed(self.memory.values())
                if r.group_id == group and r.ts <= now
            ]
        rows = await db.execute_fetchall(
            """SELECT rid,group_id,requester,source_message_id,
            source_ts,ts,action,status,reason FROM management_receipts
            WHERE group_id=? AND ts>? AND ts<=? ORDER BY ts DESC,rowid DESC""",
            (group, now - FOLLOWUP_SECONDS, now),
        )
        return [
            Receipt(*tuple(row)[:6], json.loads(row[6]), row[7], row[8]) for row in rows
        ]

    async def put(self, r: Receipt) -> None:
        db = await self.ensure()
        if db is None:
            self.memory[r.rid] = r
            return
        await db.execute(
            """INSERT INTO management_receipts
            (rid,group_id,requester,source_message_id,source_ts,ts,action,status,reason)
            VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(rid) DO UPDATE SET
            status=excluded.status, reason=excluded.reason""",
            (
                r.rid,
                r.group_id,
                r.requester,
                r.source_message_id,
                r.source_ts,
                r.ts,
                json.dumps(r.action),
                r.status,
                r.reason,
            ),
        )
        await db.commit()
