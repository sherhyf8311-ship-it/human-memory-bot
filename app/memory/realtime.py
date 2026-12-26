"""Real-time, group-level conversation windows for memory extraction.

Every stored group message feeds a per-group queue. When the room goes quiet
(or the window gets long), all new messages in that window are sent to the
model together with earlier context, interleaved bot replies and reply links.
One call understands the whole conversation and returns grounded per-speaker
facts/episodes/relations/entities; a second call verifies every candidate
against the numbered source line before anything is written.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, tzinfo
from typing import Any, Callable

from ..llm.usage import group_llm_scope
from ..onebot import IncomingMessage
from ..prompts import build_window_memory_prompt, build_window_verify_prompt
from ..safety import is_blocked
from .db import MessageRow, Store
from .episodes import SOURCE_CHARS, safe_memory, verified_excerpt, write_episodes
from .parse import (
    merge_facts,
    normalize_relation_label,
    sanitize_facts,
    usable_name,
)

log = logging.getLogger(__name__)

ENTITY_KINDS = ("事件", "地点", "项目", "作品", "游戏", "工具", "活动", "组织")
EPISODE_KINDS = ("impression", "event", "plan", "status")
MAX_WINDOW_FACTS = 10
MAX_WINDOW_EPISODES = 8
MAX_WINDOW_RELATIONS = 3
MAX_WINDOW_ENTITIES = 5


def _json_object(text: str) -> dict[str, Any] | None:
    value = str(text or "").strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(value[start : end + 1])
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def parse_window_payload(text: str) -> dict[str, Any] | None:
    data = _json_object(text)
    if data is None:
        return None
    keys = ("facts", "episodes", "relations", "entities")
    if not any(key in data for key in keys):
        return None
    for key in keys:
        if not isinstance(data.get(key), list):
            data[key] = []
    return data


def parse_window_review(text: str) -> dict[str, dict[int, dict[str, Any]]] | None:
    data = _json_object(text)
    if data is None:
        return None
    keys = ("facts", "episodes", "relations", "entities")
    if not any(key in data for key in keys):
        return None
    result: dict[str, dict[int, dict[str, Any]]] = {}
    for key in keys:
        raw = data.get(key)
        mapping: dict[int, dict[str, Any]] = {}
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                try:
                    idx = int(item.get("i"))
                except (TypeError, ValueError):
                    continue
                if idx < 0:
                    continue
                action = str(item.get("action") or "").strip().lower()
                if action not in ("keep", "fix", "drop"):
                    continue
                mapping[idx] = item
        result[key] = mapping
    return result


def _name(raw: str) -> str:
    if not usable_name(raw) or not safe_memory(raw):
        return "群友"
    return " ".join(str(raw).replace("★", "").splitlines())[:40]


def _clean_content(raw: str) -> str:
    return " ".join(str(raw or "")[:SOURCE_CHARS].replace("★", "").splitlines())


@dataclass
class _WindowLine:
    row: MessageRow
    reply_id: int | None = None


class RealtimeMemory:
    """Per-group live memory queue with full-context extraction + verification."""

    def __init__(self, *, store: Store, router: Any, settings: Any, tz: tzinfo):
        self.store = store
        self.router = router
        self.settings = settings
        self.tz = tz
        self._pending: dict[int, list[IncomingMessage]] = defaultdict(list)
        self._timers: dict[int, asyncio.Task] = {}
        self._first_at: dict[int, float] = {}
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()
        self._sem = asyncio.Semaphore(4)
        self._closed = False

    # ---------- queue / timers ----------

    def _enabled(self) -> bool:
        return bool(
            getattr(self.settings, "memory_enabled", False)
            and getattr(self.settings, "memory_live_enabled", False)
        )

    def enqueue(self, msg: IncomingMessage) -> None:
        """Every stored human group message enters its room's open window."""
        if self._closed or not self._enabled():
            return
        if msg.is_bot or msg.db_id is None:
            return
        if int(msg.user_id) == int(getattr(self.settings, "bot_qq", 0) or 0):
            return
        gid = int(msg.group_id)
        now = asyncio.get_running_loop().time()
        pending = self._pending[gid]
        if not pending:
            self._first_at[gid] = now
        pending.append(msg)
        max_messages = max(
            1, int(getattr(self.settings, "memory_live_window_max_messages", 60))
        )
        if len(pending) >= max_messages:
            delay = 0.0
        else:
            window = max(
                0.0, float(getattr(self.settings, "memory_live_window_seconds", 12.0))
            )
            max_wait = max(
                window,
                float(
                    getattr(self.settings, "memory_live_window_max_wait_seconds", 45.0)
                ),
            )
            elapsed = now - self._first_at.get(gid, now)
            delay = max(0.0, min(window, max_wait - elapsed))
        self._schedule(gid, delay)

    def _schedule(self, gid: int, delay: float) -> None:
        old = self._timers.pop(gid, None)
        if old is not None and not old.done():
            old.cancel()
        if self._closed:
            return
        task = asyncio.create_task(self._wait_and_flush(gid, delay))
        self._timers[gid] = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _wait_and_flush(self, gid: int, delay: float) -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if self._timers.get(gid) is asyncio.current_task():
            self._timers.pop(gid, None)
        await self._flush_safe(gid)

    async def flush_now(self, gid: int) -> None:
        """Test/helper hook: flush a room immediately, cancelling its timer."""
        timer = self._timers.pop(gid, None)
        if timer is not None and not timer.done():
            timer.cancel()
        await self._flush_safe(gid)

    async def _flush_safe(self, gid: int) -> None:
        try:
            async with self._sem:
                await self._flush(gid)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - live memory must never break chat
            log.exception("realtime memory window failed group=%s", gid)

    async def _flush(self, gid: int) -> None:
        async with self._locks[gid]:
            if not self._enabled():
                self._pending.pop(gid, None)
                self._first_at.pop(gid, None)
                return
            snapshot = self._pending.get(gid, [])
            if not snapshot:
                return
            self._pending[gid] = []
            self._first_at.pop(gid, None)
            snapshot = sorted(
                {int(m.db_id): m for m in snapshot if m.db_id is not None}.values(),
                key=lambda m: int(m.db_id or 0),
            )
            if not snapshot:
                return
            await self._process_window(gid, snapshot)

    async def aclose(self) -> None:
        self._closed = True
        for task in list(self._timers.values()):
            if not task.done():
                task.cancel()
        self._timers.clear()
        for task in list(self._tasks):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # ---------- one conversation window ----------

    async def _process_window(
        self, gid: int, snapshot: list[IncomingMessage]
    ) -> dict[str, Any] | None:
        first_id = min(int(m.db_id or 0) for m in snapshot)
        last_id = max(int(m.db_id or 0) for m in snapshot)
        snapshot_ts = int(time.time())
        pending_by_id = {int(m.db_id or 0): m for m in snapshot}

        opted = {
            int(row["user_id"])
            for row in await self.store.db.execute_fetchall(
                "SELECT user_id FROM optouts"
            )
        }
        forgotten_rows = await self.store.db.execute_fetchall(
            "SELECT key, value FROM meta WHERE key LIKE 'forgotten_before:%'"
        )
        forgotten: dict[int, int] = {}
        for row in forgotten_rows:
            key = str(row["key"])
            try:
                uid = int(key.split(":", 1)[1])
                forgotten[uid] = int(float(row["value"]))
            except (ValueError, IndexError):
                continue

        def allowed_user(uid: int, ts: int) -> bool:
            return uid not in opted and int(ts) > forgotten.get(uid, 0)

        # Fetch every row inside the window range (bot replies and any human
        # rows inserted alongside the snapshot), plus bot replies that landed
        # after the last human message before this flush started.
        db_rows = await self.store.db.execute_fetchall(
            """
            SELECT * FROM messages
            WHERE group_id=? AND (
                (id >= ? AND id <= ?)
                OR (is_bot=1 AND id > ? AND ts <= ?)
            )
            ORDER BY id
            """,
            (gid, first_id, last_id, last_id, snapshot_ts),
        )
        unified: list[_WindowLine] = []
        seen_ids: set[int] = set()
        for raw in db_rows:
            row = self._row(raw)
            if row.is_bot:
                unified.append(_WindowLine(row, None))
                seen_ids.add(row.id)
                continue
            if not allowed_user(row.user_id, row.ts):
                continue
            pending = pending_by_id.get(row.id)
            if pending is not None:
                # Use the live IncomingMessage text/reply id; DB has the same content.
                row = MessageRow(
                    id=row.id,
                    message_id=row.message_id,
                    group_id=row.group_id,
                    user_id=pending.user_id,
                    nickname=pending.nickname,
                    content=pending.text,
                    ts=int(pending.ts),
                    is_bot=False,
                )
                unified.append(_WindowLine(row, pending.reply_id))
            else:
                unified.append(_WindowLine(row, None))
            seen_ids.add(row.id)
        # Defensive: a snapshot row somehow missing from the query (e.g. ts
        # skew) still belongs to this window.
        for mid, pending in pending_by_id.items():
            if mid in seen_ids:
                continue
            if not allowed_user(pending.user_id, int(pending.ts)):
                continue
            unified.append(
                _WindowLine(
                    MessageRow(
                        id=mid,
                        message_id=pending.message_id,
                        group_id=gid,
                        user_id=pending.user_id,
                        nickname=pending.nickname,
                        content=pending.text,
                        ts=int(pending.ts),
                        is_bot=False,
                    ),
                    pending.reply_id,
                )
            )
        unified.sort(key=lambda item: (item.row.id, item.row.ts))

        blocked = tuple(getattr(self.settings, "blocked_keyword_list", []) or [])

        def visible(row: MessageRow) -> bool:
            if is_blocked(row.content, blocked):
                return False
            if row.is_bot:
                return True
            if row.user_id == int(getattr(self.settings, "bot_qq", 0) or 0):
                return False
            return safe_memory(row.content)

        # Earlier context (unnumbered, never evidence).
        context_limit = max(
            0, int(getattr(self.settings, "memory_live_context_messages", 12))
        )
        earlier_lines: list[str] = []
        if context_limit:
            raw_context = await self.store.recent_messages(
                gid, max(context_limit * 3, context_limit + 8), before_id=first_id
            )
            kept_context = [
                row
                for row in raw_context
                if row.id < first_id
                and visible(row)
                and (row.is_bot or allowed_user(row.user_id, row.ts))
            ]
            for row in kept_context[-context_limit:]:
                earlier_lines.append(self._format_context_line(row))

        # Reply targets: resolve from the window first, else fetch one row.
        by_message_id: dict[int, MessageRow] = {
            row.message_id: row
            for row in (item.row for item in unified)
            if row.message_id is not None
        }
        reply_cache: dict[int, MessageRow | None] = {}

        async def reply_target(reply_id: int) -> MessageRow | None:
            if reply_id in by_message_id:
                return by_message_id[reply_id]
            if reply_id not in reply_cache:
                try:
                    reply_cache[reply_id] = await self.store.get_message(gid, reply_id)
                except Exception:  # noqa: BLE001
                    reply_cache[reply_id] = None
            return reply_cache[reply_id]

        # Number only visible human window rows; they are the citable sources.
        line_map: dict[int, MessageRow] = {}
        window_lines: list[str] = []
        line_numbers_by_db_id: dict[int, int] = {}
        for item in unified:
            row = item.row
            if not visible(row):
                continue
            stamp = datetime.fromtimestamp(row.ts, self.tz).strftime("%m-%d %H:%M")
            if row.is_bot:
                window_lines.append(
                    f"    {stamp} 🤖 {_name(row.nickname)}: {_clean_content(row.content)}"
                )
                continue
            number = len(line_map) + 1
            line_map[number] = row
            line_numbers_by_db_id[row.id] = number
            window_lines.append(
                f"[{number}] {stamp} {_name(row.nickname)}: {_clean_content(row.content)}"
            )
            if item.reply_id is not None:
                target = await reply_target(int(item.reply_id))
                if target is None:
                    window_lines.append("    ↪ 回复了一条更早的消息")
                elif not visible(target):
                    window_lines.append("    ↪ 回复了一条更早的消息")
                else:
                    target_num = line_numbers_by_db_id.get(target.id)
                    target_name = (
                        f"🤖 {_name(target.nickname)}"
                        if target.is_bot
                        else _name(target.nickname)
                    )
                    ref = f"[{target_num}] " if target_num else ""
                    snippet = _clean_content(target.content)[:80]
                    window_lines.append(f"    ↪ 回复 {ref}{target_name}: {snippet}")

        # All human speakers in the snapshot (even ineligible content) get
        # processed watermarks so we do not retry the same window forever.
        speaker_rows: dict[int, list[MessageRow]] = defaultdict(list)
        for item in unified:
            row = item.row
            if row.is_bot:
                continue
            if row.id in pending_by_id and allowed_user(row.user_id, row.ts):
                speaker_rows[row.user_id].append(row)
        # Include snapshot rows missing from unified as a fallback.
        for pending in snapshot:
            uid = int(pending.user_id)
            if not allowed_user(uid, int(pending.ts)):
                continue
            if any(r.id == pending.db_id for r in speaker_rows.get(uid, [])):
                continue
            speaker_rows[uid].append(
                MessageRow(
                    id=int(pending.db_id or 0),
                    message_id=pending.message_id,
                    group_id=gid,
                    user_id=uid,
                    nickname=pending.nickname,
                    content=pending.text,
                    ts=int(pending.ts),
                    is_bot=False,
                )
            )
        for rows in speaker_rows.values():
            rows.sort(key=lambda r: (r.ts, r.id))

        if not line_map:
            await self._apply_watermarks(gid, speaker_rows, {})
            await self._record_result(
                gid,
                {
                    "messages": len(snapshot),
                    "lines": 0,
                    "facts": 0,
                    "episodes": 0,
                    "relations": 0,
                    "entities": 0,
                    "verified": False,
                },
            )
            return None

        sections: list[str] = []
        if earlier_lines:
            sections.append(
                "【更早上下文（仅供理解，不能提取或引用）】\n"
                + "\n".join(earlier_lines)
            )
        sections.append(
            "【本轮对话（只有带 [编号] 的行是来源）】\n" + "\n".join(window_lines)
        )
        conversation = "\n\n".join(sections)
        group_name = getattr(self.settings, "group_name_map", {}).get(gid, f"群{gid}")

        prompt = build_window_memory_prompt(
            group_name=group_name, conversation=conversation
        )
        payload = await self._ask_parse(
            prompt, parse_window_payload, max_tokens=2600, group_id=gid
        )
        if payload is None:
            log.warning(
                "realtime memory extraction failed group=%s; leaving watermark for daily job",
                gid,
            )
            return None

        facts = self._validate_facts(
            payload.get("facts"), gid, line_map, self._blocked()
        )
        episodes = self._validate_episodes(
            payload.get("episodes"), gid, line_map, self._blocked()
        )
        relations = self._validate_relations(payload.get("relations"), line_map)
        entities = self._validate_entities(payload.get("entities"), line_map)

        verified = False
        if getattr(self.settings, "memory_live_verify", True) and (
            facts or episodes or relations or entities
        ):
            counts = {
                "facts": len(facts),
                "episodes": len(episodes),
                "relations": len(relations),
                "entities": len(entities),
            }
            review_prompt = build_window_verify_prompt(
                group_name=group_name,
                conversation=conversation,
                facts=self._render_facts(facts),
                episodes=self._render_episodes(episodes),
                relations=self._render_relations(relations),
                entities=self._render_entities(entities),
            )
            review = await self._ask_verify(review_prompt, counts, group_id=gid)
            if review is None:
                log.warning(
                    "realtime memory verification failed group=%s; leaving watermark for daily job",
                    gid,
                )
                return None
            facts = self._apply_fact_review(facts, review.get("facts", {}), gid, line_map)
            episodes = self._apply_episode_review(
                episodes, review.get("episodes", {}), gid, line_map
            )
            relations = self._apply_keep_review(
                relations, review.get("relations", {})
            )
            entities = self._apply_keep_review(entities, review.get("entities", {}))
            verified = True

        # Apply facts per speaker.
        facts_by_user: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for fact in facts:
            row = line_map.get(fact.get("line"))
            if row is None or row.is_bot:
                continue
            fact_copy = {
                key: value
                for key, value in fact.items()
                if key not in ("line", "source_line")
            }
            fact_copy.update(
                {
                    "source_id": row.id,
                    "source_ts": row.ts,
                    "group_id": gid,
                    "source_kind": "self",
                }
            )
            facts_by_user[row.user_id].append(fact_copy)

        # Episodes per speaker through the existing verified writer.
        episodes_by_user: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for episode in episodes:
            row = line_map.get(episode.get("line"))
            if row is not None and not row.is_bot:
                episodes_by_user[row.user_id].append(episode)
        episodes_written = 0
        for uid, items in episodes_by_user.items():
            if await self._opted_out_now(uid):
                continue
            sources = {
                line: row for line, row in line_map.items() if row.user_id == uid
            }
            try:
                episodes_written += await write_episodes(
                    self.store,
                    gid,
                    uid,
                    sources,
                    items,
                    blocked_keywords=self._blocked(),
                )
            except Exception:  # noqa: BLE001
                log.exception("realtime episodes failed group=%s user=%s", gid, uid)

        relations_written = 0
        for relation in relations:
            from_row = line_map.get(relation.get("from_line"))
            to_row = line_map.get(relation.get("to_line"))
            if (
                from_row is None
                or to_row is None
                or from_row.is_bot
                or to_row.is_bot
                or from_row.user_id == to_row.user_id
            ):
                continue
            if await self._opted_out_now(from_row.user_id) or await self._opted_out_now(
                to_row.user_id
            ):
                continue
            try:
                await self.store.add_relation_edge(
                    gid,
                    from_row.user_id,
                    to_row.user_id,
                    relation["rel"],
                    max(from_row.ts, to_row.ts),
                )
                relations_written += 1
            except Exception:  # noqa: BLE001
                log.exception("realtime relation failed group=%s", gid)

        entities_written = 0
        for entity in entities:
            row = line_map.get(entity.get("line"))
            if row is None or row.is_bot:
                continue
            if await self._opted_out_now(row.user_id):
                continue
            try:
                entity_id = await self.store.upsert_entity(
                    entity["name"], entity.get("kind", ""), row.ts
                )
                await self.store.add_user_entity(gid, row.user_id, entity_id, row.ts)
                entities_written += 1
            except Exception:  # noqa: BLE001
                log.exception("realtime entity failed group=%s", gid)

        # Filter out users who opted out during the model calls before profiles.
        fresh_optouts = {
            int(r["user_id"])
            for r in await self.store.db.execute_fetchall(
                "SELECT user_id FROM optouts"
            )
        }
        for uid in list(facts_by_user):
            if uid in fresh_optouts:
                facts_by_user.pop(uid, None)
        updated_users = await self._apply_watermarks(
            gid, speaker_rows, facts_by_user, fresh_optouts
        )
        summary = {
            "messages": len(snapshot),
            "lines": len(line_map),
            "facts": sum(len(v) for v in facts_by_user.values()),
            "episodes": episodes_written,
            "relations": relations_written,
            "entities": entities_written,
            "users": updated_users,
            "verified": verified,
        }
        await self._record_result(gid, summary)
        log.info(
            "realtime memory group=%s messages=%s lines=%s facts=%s episodes=%s "
            "relations=%s entities=%s users=%s verified=%s",
            gid,
            summary["messages"],
            summary["lines"],
            summary["facts"],
            summary["episodes"],
            summary["relations"],
            summary["entities"],
            summary["users"],
            verified,
        )
        return summary

    # ---------- profile / watermark application ----------

    async def _apply_watermarks(
        self,
        gid: int,
        speaker_rows: dict[int, list[MessageRow]],
        facts_by_user: dict[int, list[dict[str, Any]]],
        skip_users: set[int] | None = None,
    ) -> int:
        """Advance each speaker only when no older unextracted backlog exists.

        Older backlog stays for the chained per-user daily extractor so nothing
        is silently skipped; new facts are still merged into the profile now.
        """
        skip = set(skip_users or ())
        updated = 0
        for uid, rows in speaker_rows.items():
            if uid in skip or not rows:
                continue
            if await self._opted_out_now(uid):
                continue
            profile = await self.store.get_profile(uid, raw=True)
            existing_facts = list(profile.facts) if profile else []
            new_facts = facts_by_user.get(uid, [])
            if new_facts:
                merged = merge_facts(
                    existing_facts,
                    new_facts,
                    max_facts=int(getattr(self.settings, "memory_max_facts", 20)),
                )
                merged = sanitize_facts(
                    merged,
                    enabled=bool(
                        getattr(self.settings, "memory_sensitive_filter", True)
                    ),
                )
            else:
                merged = existing_facts
            watmark_before = profile.watermarks.get(gid, 0) if profile else 0
            forgotten = int(await self.store.meta_get(f"forgotten_before:{uid}") or 0)
            has_backlog = await self._has_older_backlog(
                gid, uid, profile, rows, forgotten
            )
            old_watermarks = dict(profile.watermarks) if profile else {}
            new_watermarks = dict(old_watermarks)
            last_ts = max(row.ts for row in rows)
            advance = not has_backlog and last_ts >= watmark_before
            if advance:
                new_watermarks[gid] = max(old_watermarks.get(gid, 0), last_ts)
            summary = profile.summary if profile else ""
            aliases = await self.store.user_nicknames(uid)
            last_row = rows[-1]
            raw_nick = last_row.nickname
            nickname = (
                raw_nick
                if usable_name(raw_nick)
                else next(
                    (n for n in aliases if usable_name(n)),
                    (profile.nickname if profile else raw_nick),
                )
            )
            try:
                ok = await self.store.upsert_profile(
                    group_id=gid,
                    user_id=uid,
                    nickname=nickname,
                    facts=merged,
                    summary=summary,
                    last_extracted_ts=max(
                        int(profile.last_extracted_ts if profile else 0),
                        max(new_watermarks.values(), default=0),
                    ),
                    aliases=aliases,
                    watermarks=new_watermarks,
                    chunk=rows if advance else None,
                )
            except Exception:  # noqa: BLE001
                log.exception("realtime profile update failed group=%s user=%s", gid, uid)
                continue
            if ok:
                updated += 1
            else:
                log.warning(
                    "realtime profile snapshot rejected group=%s user=%s", gid, uid
                )
        return updated

    async def _has_older_backlog(
        self,
        gid: int,
        uid: int,
        profile: Any,
        rows: list[MessageRow],
        forgotten: int,
    ) -> bool:
        watermark = profile.watermarks.get(gid, 0) if profile else 0
        since = max(int(watermark), int(forgotten))
        cursor = await self.store.meta_get(f"extract_cursor:{uid}:{gid}")
        stamp, _, mid = (cursor or "").partition(":")
        since_id = 2**63 - 1
        if since > forgotten and stamp == str(since) and mid.isdecimal():
            since_id = int(mid)
        try:
            earliest = await self.store.messages_for_user(
                gid, uid, since, 1, since_id=since_id
            )
        except Exception:  # noqa: BLE001
            return True
        if not earliest:
            return False
        first_window_id = min(int(r.id) for r in rows)
        return int(earliest[0].id) < first_window_id

    async def _opted_out_now(self, uid: int) -> bool:
        rows = await self.store.db.execute_fetchall(
            "SELECT 1 FROM optouts WHERE user_id=? LIMIT 1", (uid,)
        )
        return bool(rows)

    async def _record_result(self, gid: int, summary: dict[str, Any]) -> None:
        try:
            await self.store.meta_set("last_realtime_memory_at", str(int(time.time())))
            await self.store.meta_set(
                "last_realtime_memory_result",
                json.dumps({"group_id": gid, **summary}, ensure_ascii=False),
            )
        except Exception:  # noqa: BLE001 - stats are best effort
            log.debug("realtime memory stats write failed", exc_info=True)

    # ---------- validation / review ----------

    def _blocked(self) -> tuple[str, ...]:
        return tuple(getattr(self.settings, "blocked_keyword_list", []) or [])

    def _validate_facts(
        self,
        raw: Any,
        gid: int,
        line_map: dict[int, MessageRow],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_FACTS:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            if type(line) is not int or line not in line_map:
                continue
            row = line_map[line]
            if row.is_bot or row.group_id != gid:
                continue
            key = str(item.get("key") or "").strip()[:30]
            value = str(item.get("value") or "").strip()[:200]
            quote = str(item.get("quote") or item.get("evidence") or "").strip()[:120]
            if not key or not value or not quote:
                continue
            if re.search(r"近期|近况|最近|临时|计划|状态|打算|进度|进展", key):
                continue
            if not safe_memory(key + ":" + value) or not safe_memory(quote):
                continue
            if is_blocked(row.content, blocked):
                continue
            if not verified_excerpt(row.content, quote):
                continue
            try:
                confidence = max(
                    0.0, min(1.0, float(item.get("confidence", 0.7)))
                )
            except (TypeError, ValueError):
                confidence = 0.7
            marker = (line, key.casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append(
                {
                    "line": line,
                    "key": key,
                    "value": value,
                    "quote": quote,
                    "confidence": confidence,
                }
            )
        return sanitize_facts(
            out,
            enabled=bool(getattr(self.settings, "memory_sensitive_filter", True)),
        )

    def _validate_episodes(
        self,
        raw: Any,
        gid: int,
        line_map: dict[int, MessageRow],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        for item in raw:
            if len(out) >= MAX_WINDOW_EPISODES:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            kind = item.get("kind")
            text = str(item.get("text") or "").strip()[:80]
            if (
                type(line) is not int
                or line not in line_map
                or kind not in EPISODE_KINDS
                or not text
            ):
                continue
            row = line_map[line]
            if (
                row.is_bot
                or row.group_id != gid
                or is_blocked(row.content, blocked)
                or not safe_memory(row.content)
                or not safe_memory(text)
                or not verified_excerpt(row.content, text)
            ):
                continue
            topic = str(item.get("topic") or "").strip()[:16]
            if topic and (
                not safe_memory(topic) or not 2 <= len(topic) <= 16 or topic not in text
            ):
                topic = ""
            episode: dict[str, Any] = {
                "line": line,
                "kind": kind,
                "text": text,
                "topic": topic,
            }
            days = item.get("days")
            if kind in ("plan", "status") and type(days) is int and days > 0:
                episode["days"] = days
            out.append(episode)
        return out

    @staticmethod
    def _validate_relations(
        raw: Any, line_map: dict[int, MessageRow]
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_RELATIONS:
                break
            if not isinstance(item, dict):
                continue
            src = item.get("from_line")
            dst = item.get("to_line")
            if type(src) is not int or type(dst) is not int:
                continue
            if src not in line_map or dst not in line_map or src == dst:
                continue
            src_row, dst_row = line_map[src], line_map[dst]
            if src_row.is_bot or dst_row.is_bot:
                continue
            if src_row.user_id == dst_row.user_id:
                continue
            rel = normalize_relation_label(str(item.get("rel") or ""))[:6]
            if not rel:
                continue
            try:
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0.7))))
            except (TypeError, ValueError):
                confidence = 0.7
            if confidence < 0.5:
                continue
            marker = (src, dst, rel)
            if marker in seen:
                continue
            seen.add(marker)
            out.append(
                {
                    "from_line": src,
                    "to_line": dst,
                    "rel": rel,
                    "confidence": confidence,
                }
            )
        return out

    @staticmethod
    def _validate_entities(
        raw: Any, line_map: dict[int, MessageRow]
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_ENTITIES:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            if type(line) is not int or line not in line_map:
                continue
            row = line_map[line]
            if row.is_bot:
                continue
            name = str(item.get("name") or "").strip()[:16]
            kind = str(item.get("kind") or "").strip()[:6]
            if len(name) < 2 or not safe_memory(name):
                continue
            if name not in row.content:
                continue
            if kind not in ENTITY_KINDS:
                kind = ""
            marker = (line, name.casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append({"line": line, "name": name, "kind": kind})
        return out

    @staticmethod
    def _render_facts(facts: list[dict[str, Any]]) -> str:
        lines = []
        for i, fact in enumerate(facts):
            lines.append(
                f"事实[{i}]: line={fact['line']} key={fact['key']!r} "
                f"value={fact['value']!r} quote={fact['quote']!r} "
                f"confidence={fact.get('confidence', 0.7)}"
            )
        return "\n".join(lines)

    @staticmethod
    def _render_episodes(episodes: list[dict[str, Any]]) -> str:
        lines = []
        for i, ep in enumerate(episodes):
            days = f" days={ep['days']}" if "days" in ep else ""
            lines.append(
                f"片段[{i}]: line={ep['line']} kind={ep['kind']} "
                f"text={ep['text']!r} topic={ep.get('topic', '')!r}{days}"
            )
        return "\n".join(lines)

    @staticmethod
    def _render_relations(relations: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"关系[{i}]: from_line={r['from_line']} to_line={r['to_line']} "
            f"rel={r['rel']!r} confidence={r.get('confidence', 0.7)}"
            for i, r in enumerate(relations)
        )

    @staticmethod
    def _render_entities(entities: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"事物[{i}]: line={e['line']} name={e['name']!r} kind={e.get('kind', '')!r}"
            for i, e in enumerate(entities)
        )

    def _apply_fact_review(
        self,
        facts: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        gid: int,
        line_map: dict[int, MessageRow],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, fact in enumerate(facts):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(fact)
            elif action == "fix":
                candidate = {
                    "line": fact["line"],
                    "key": decision.get("key") or fact["key"],
                    "value": decision.get("value") or fact["value"],
                    "quote": decision.get("quote") or fact["quote"],
                    "confidence": decision.get(
                        "confidence", fact.get("confidence", 0.7)
                    ),
                }
                fixed = self._validate_facts(
                    [candidate], gid, line_map, self._blocked()
                )
                if fixed:
                    kept.append(fixed[0])
        # Re-cap after fixes can alter keys; validation already caps each call.
        return kept[:MAX_WINDOW_FACTS]

    def _apply_episode_review(
        self,
        episodes: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        gid: int,
        line_map: dict[int, MessageRow],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, episode in enumerate(episodes):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(episode)
            elif action == "fix":
                candidate = {
                    "line": episode["line"],
                    "kind": decision.get("kind") or episode["kind"],
                    "text": decision.get("text") or episode["text"],
                    "topic": (
                        decision["topic"]
                        if "topic" in decision
                        else episode.get("topic", "")
                    ),
                    "days": (
                        decision["days"]
                        if "days" in decision
                        else episode.get("days")
                    ),
                }
                fixed = self._validate_episodes(
                    [candidate], gid, line_map, self._blocked()
                )
                if fixed:
                    kept.append(fixed[0])
        return kept[:MAX_WINDOW_EPISODES]

    @staticmethod
    def _apply_keep_review(
        items: list[dict[str, Any]], decisions: dict[int, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        kept = []
        for i, item in enumerate(items):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action in ("keep", "fix"):
                kept.append(item)
        return kept

    # ---------- formatting ----------

    def _row(self, raw: Any) -> MessageRow:
        return MessageRow(
            id=int(raw["id"]),
            message_id=int(raw["message_id"])
            if raw["message_id"] is not None
            else None,
            group_id=int(raw["group_id"]),
            user_id=int(raw["user_id"]),
            nickname=str(raw["nickname"]),
            content=str(raw["content"]),
            ts=int(raw["ts"]),
            is_bot=bool(raw["is_bot"]),
        )

    def _format_context_line(self, row: MessageRow) -> str:
        stamp = datetime.fromtimestamp(row.ts, self.tz).strftime("%m-%d %H:%M")
        if row.is_bot:
            return f"{stamp} 🤖 {_name(row.nickname)}: {_clean_content(row.content)}"
        return f"{stamp} {_name(row.nickname)}: {_clean_content(row.content)}"

    # ---------- model calls ----------

    async def _ask_parse(
        self,
        prompt: str,
        parser: Callable[[str], Any],
        *,
        max_tokens: int = 2600,
        group_id: int | None = None,
    ) -> Any:
        messages = [
            {
                "role": "system",
                "content": "你只输出严格 JSON，不要输出解释、Markdown 或额外文字。",
            },
            {"role": "user", "content": prompt},
        ]
        for attempt in range(2):
            try:
                with group_llm_scope(group_id):
                    result = await self.router.chat(
                        messages,
                        mode="extract",
                        max_tokens=max_tokens,
                        temperature=0.1,
                    )
            except Exception as exc:  # noqa: BLE001 - memory must not crash chat
                log.warning(
                    "realtime memory LLM call failed: %s", str(exc)[:300]
                )
                return None
            parsed = parser(result.text)
            if parsed is not None:
                return parsed
            log.warning(
                "realtime memory invalid JSON attempt=%d provider=%s",
                attempt + 1,
                getattr(result, "provider", ""),
            )
        return None

    async def _ask_verify(
        self,
        prompt: str,
        counts: dict[str, int],
        *,
        group_id: int | None = None,
    ) -> dict[str, dict[int, dict[str, Any]]] | None:
        messages = [
            {
                "role": "system",
                "content": "你只输出严格 JSON，不要输出解释、Markdown 或额外文字。",
            },
            {"role": "user", "content": prompt},
        ]
        review: dict[str, dict[int, dict[str, Any]]] | None = None
        for attempt in range(2):
            try:
                with group_llm_scope(group_id):
                    result = await self.router.chat(
                        messages,
                        mode="extract",
                        max_tokens=1800,
                        temperature=0.1,
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    "realtime memory verify call failed: %s", str(exc)[:300]
                )
                return None
            review = parse_window_review(result.text)
            if review is None:
                log.warning(
                    "realtime memory verify invalid JSON attempt=%d provider=%s",
                    attempt + 1,
                    getattr(result, "provider", ""),
                )
                continue
            missing = any(
                i not in review.get(key, {})
                for key, count in counts.items()
                for i in range(count)
            )
            if not missing:
                return review
            log.warning(
                "realtime memory verify omitted decisions attempt=%d", attempt + 1
            )
        return None
