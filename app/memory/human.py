"""Human-like memory: scenes, evidence-backed person memories, relationships
and prospective items, built from complete conversation contexts.

Every stored memory item is grounded in real chat rows; model self-assessed
confidence is never stored. A scene is processed as one conversation unit
(not per message) and verified semantically before anything is written.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime, tzinfo
from typing import Any, Iterable

from ..prompts import build_scene_memory_prompt, build_scene_verify_prompt
from ..llm.usage import group_llm_scope
from ..safety import is_blocked
from .identity import identity_prompt_block
from .episodes import safe_memory
from .parse import normalize_relation_label, sanitize_summary, usable_name
from .policy import (
    MODALITIES,
    POLARITIES,
    base_salience,
    decay_class_for,
    effective_salience,
    memory_expired,
    parse_allowed_groups,
    visibility_for,
)

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    started_ts INTEGER NOT NULL,
    ended_ts INTEGER NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    participants TEXT NOT NULL DEFAULT '[]',
    message_ids TEXT NOT NULL DEFAULT '[]',
    importance INTEGER NOT NULL DEFAULT 3,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_memory_scenes_group_ts
    ON memory_scenes(group_id, started_ts);

CREATE TABLE IF NOT EXISTS person_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL DEFAULT '',
    key_label TEXT NOT NULL DEFAULT '',
    statement TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    status TEXT NOT NULL DEFAULT 'active',
    source_type TEXT NOT NULL DEFAULT 'self_stated',
    evidence TEXT NOT NULL DEFAULT '[]',
    evidence_count INTEGER NOT NULL DEFAULT 1,
    first_seen_ts INTEGER NOT NULL,
    last_seen_ts INTEGER NOT NULL,
    mention_count INTEGER NOT NULL DEFAULT 1,
    supersedes_id INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_person_memories_user
    ON person_memories(user_id, status, last_seen_ts);

CREATE TABLE IF NOT EXISTS person_relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    src_user INTEGER NOT NULL,
    dst_user INTEGER NOT NULL,
    rel TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    first_seen_ts INTEGER NOT NULL,
    last_seen_ts INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    UNIQUE(group_id, src_user, dst_user, rel)
);

CREATE TABLE IF NOT EXISTS prospective_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    group_id INTEGER NOT NULL,
    kind TEXT NOT NULL DEFAULT 'plan',
    content TEXT NOT NULL,
    due_ts INTEGER NOT NULL DEFAULT 0,
    expires_ts INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    evidence TEXT NOT NULL DEFAULT '[]',
    source_ts INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_prospective_user
    ON prospective_items(user_id, status, expires_ts);

CREATE TABLE IF NOT EXISTS memory_processed (
    group_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    PRIMARY KEY (group_id, message_id)
);

-- Event threads: a scene is what happened once; a thread is the continuing
-- story of a goal, plan or event across scenes.
CREATE TABLE IF NOT EXISTS memory_threads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_qq INTEGER NOT NULL DEFAULT 0,
    group_id INTEGER NOT NULL DEFAULT 0,
    topic TEXT NOT NULL DEFAULT '',
    goal TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    scope TEXT NOT NULL DEFAULT 'group',
    started_at INTEGER NOT NULL DEFAULT 0,
    last_event_at INTEGER NOT NULL DEFAULT 0,
    next_check_at INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_memory_threads_subject
    ON memory_threads(subject_qq, status, last_event_at);

CREATE TABLE IF NOT EXISTS thread_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id INTEGER NOT NULL,
    scene_id INTEGER NOT NULL DEFAULT 0,
    event_type TEXT NOT NULL DEFAULT 'update',
    description TEXT NOT NULL DEFAULT '',
    occurred_at INTEGER NOT NULL DEFAULT 0,
    previous_event_id INTEGER NOT NULL DEFAULT 0,
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_thread_events_thread
    ON thread_events(thread_id, occurred_at);

-- First-class evidence rows and relations between memory claims.
CREATE TABLE IF NOT EXISTS memory_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL DEFAULT 0,
    stance TEXT NOT NULL DEFAULT 'supports',
    episode_id INTEGER NOT NULL DEFAULT 0,
    quote TEXT NOT NULL DEFAULT '',
    recorded_at INTEGER NOT NULL DEFAULT 0,
    UNIQUE(memory_id, message_id, stance, quote)
);
CREATE INDEX IF NOT EXISTS ix_memory_evidence_memory
    ON memory_evidence(memory_id);

CREATE TABLE IF NOT EXISTS memory_links (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_id INTEGER NOT NULL,
    to_id INTEGER NOT NULL,
    relation TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE(from_id, to_id, relation)
);
CREATE INDEX IF NOT EXISTS ix_memory_links_to ON memory_links(to_id, relation);

-- Strong-model review queue: ambiguous conflicts/corrections and thread
-- progress are reviewed asynchronously instead of being silently guessed.
CREATE TABLE IF NOT EXISTS memory_review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_qq INTEGER NOT NULL DEFAULT 0,
    thread_id INTEGER NOT NULL DEFAULT 0,
    group_id INTEGER NOT NULL DEFAULT 0,
    reason TEXT NOT NULL DEFAULT '',
    priority INTEGER NOT NULL DEFAULT 5,
    input_revision TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_memory_review_queue_status
    ON memory_review_queue(status, priority, created_at);

CREATE TABLE IF NOT EXISTS memory_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    queue_id INTEGER NOT NULL DEFAULT 0,
    subject_qq INTEGER NOT NULL DEFAULT 0,
    input_ids TEXT NOT NULL DEFAULT '[]',
    decision TEXT NOT NULL DEFAULT '',
    supporting_ids TEXT NOT NULL DEFAULT '[]',
    opposing_ids TEXT NOT NULL DEFAULT '[]',
    patch TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL
);

-- The bot's own side of the relationship: shared experiences and promises.
CREATE TABLE IF NOT EXISTS shared_experiences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    qq INTEGER NOT NULL,
    group_id INTEGER NOT NULL,
    thread_id INTEGER NOT NULL DEFAULT 0,
    scene_id INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    bot_role TEXT NOT NULL DEFAULT '',
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    happened_at INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_shared_experiences_qq
    ON shared_experiences(qq, group_id, happened_at);

CREATE TABLE IF NOT EXISTS bot_commitments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    qq INTEGER NOT NULL,
    group_id INTEGER NOT NULL,
    content TEXT NOT NULL,
    source_message_id INTEGER NOT NULL DEFAULT 0,
    due_at INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'open',
    resolved_at INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_bot_commitments_qq
    ON bot_commitments(qq, group_id, status);

CREATE TABLE IF NOT EXISTS profile_facets (
    user_id INTEGER NOT NULL,
    facet TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    updated_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, facet)
);
"""

MEMORY_KINDS = (
    "身份", "学业", "职业", "所在地", "家庭", "性格", "偏好", "习惯",
    "经历", "观点", "目标", "技能", "其他",
)
SOURCE_TYPES = ("self_stated", "corroborated", "observed")
SINGLE_VALUE_KEYS = {
    "年龄", "年级", "学历", "学校", "专业", "职业", "所在地", "性别",
    "真实姓名", "生日", "单位", "籍贯", "身高", "体重",
}
ENTITY_KINDS = ("事件", "地点", "项目", "作品", "游戏", "工具", "活动", "组织")
PROSPECTIVE_KINDS = ("plan", "promise", "deadline")
THREAD_EVENT_TYPES = ("goal", "progress", "delay", "success", "failure", "cancel", "update")
THREAD_STATUSES = ("open", "done", "failed", "cancelled", "stalled")
MODALITY_VALUES = set(MODALITIES) | {"hypothetical", "joking", "relayed", "quoted"}
POLARITY_VALUES = set(POLARITIES)
MAX_WINDOW_MEMORIES = 10
MAX_WINDOW_RELATIONSHIPS = 4
MAX_WINDOW_PROSPECTIVE = 5
MAX_WINDOW_ENTITIES = 5
MAX_WINDOW_THREADS = 4
_SHORT_QUOTE_OK = re.compile(
    r"过了|黄了|没去|成了|失败|取消|延期|推迟|挂了|凉了|上岸|录取|录用|"
    r"通过|落榜|没戏|没考上|考上了|成功|搞定|结束|offer",
    re.IGNORECASE,
)
_CORRECTION_RE = re.compile(
    r"其实|更正|纠正|说错|改成|改为|不再|不是.{0,12}而是|取消|算了"
)
_DEFAULT_DAYS = {"plan": 60, "promise": 30, "deadline": 7}
_TEMP_KEY = re.compile(r"近期|近况|最近|临时|当前|计划|状态|打算|进度|进展|行程|明日|昨天|今天|下周|本周|周末")
_TEMP_STATEMENT = re.compile(
    r"(?:今天|昨天|明天|后天|今晚|明早|凌晨|本周|这周|下周|周末|周[一二三四五六日天]|"
    r"目前|眼下|正在|将要|近期|最近|还在|仍在|到达|抵达|度假|旅游|出差|"
    r"还有[0-9一二两三四五六七八九十]+(?:个)?(?:小时|天|分钟)|"
    r"[0-9一二两三四五六七八九十]+月[0-9一二两三四五六七八九十]+[日号]|"
    r"[0-9一二两三四五六七八九十]+(?:个)?(?:小时|天|分钟|周))"
)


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


def parse_scene_payload(text: str) -> dict[str, Any] | None:
    data = _json_object(text)
    if data is None:
        return None
    keys = ("scene", "memories", "relationships", "prospective", "entities", "threads")
    if not any(k in data for k in keys):
        return None
    for key in ("memories", "relationships", "prospective", "entities", "threads"):
        if not isinstance(data.get(key), list):
            data[key] = []
    if not isinstance(data.get("scene"), dict):
        data["scene"] = {}
    return data


def parse_scene_review(text: str) -> dict[str, Any] | None:
    data = _json_object(text)
    if data is None:
        return None
    keys = ("memories", "relationships", "prospective", "entities")
    if not any(k in data for k in keys) and not isinstance(data.get("scene"), dict):
        return None
    result: dict[str, Any] = {}
    if isinstance(data.get("scene"), dict):
        result["scene"] = data["scene"]
    else:
        result["scene"] = {}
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


def _name(raw: str, uid: int) -> str:
    if not usable_name(raw) or not safe_memory(raw):
        return f"群友{uid}" if uid else "群友"
    return " ".join(str(raw).replace("★", "").splitlines())[:40]


def _clean(text: str) -> str:
    return " ".join(str(text or "")[:300].replace("★", "").splitlines())


def _canonical_key(key: str) -> str:
    key = str(key or "").strip().casefold()
    if not key:
        return ""
    for needle, canon in (
        ("年龄", "年龄"), ("岁数", "年龄"), ("几岁", "年龄"),
        ("年级", "年级"), ("学历", "学历"), ("学位", "学历"),
        ("学校", "学校"), ("大学", "学校"), ("院校", "学校"), ("就读", "学校"),
        ("专业", "专业"), ("职业", "职业"), ("工作", "职业"),
        ("所在地", "所在地"), ("城市", "所在地"), ("居住", "所在地"), ("常住", "所在地"),
        ("性别", "性别"), ("真名", "真实姓名"), ("姓名", "真实姓名"),
        ("生日", "生日"), ("出生", "生日"), ("单位", "单位"),
        ("籍贯", "籍贯"), ("家乡", "籍贯"), ("身高", "身高"), ("体重", "体重"),
    ):
        if needle in key:
            return canon
    return key


def _quote_ok(source: str, quote: str) -> bool:
    quote = str(quote or "").strip()
    if not 2 <= len(quote) <= 80 or not quote.isprintable():
        return False
    return quote in str(source or "")


def _evidence_entry(gid: int, row: Any, quote: str, scene_id: int = 0) -> dict[str, Any]:
    entry = {
        "message_id": int(row.id),
        "message_qq_id": row.message_id,
        "group_id": int(gid),
        "ts": int(row.ts),
        "quote": str(quote or "")[:120],
    }
    if scene_id:
        entry["scene_id"] = int(scene_id)
    return entry


def _norm_value(statement: str) -> str:
    return " ".join(str(statement or "").split()).casefold()[:200]


class HumanMemory:
    """Scene-based live + backlog memory engine."""

    def __init__(self, *, store: Any, router: Any, settings: Any, tz: tzinfo):
        self.store = store
        self.router = router
        self.settings = settings
        self.tz = tz
        self._pending: dict[int, list[Any]] = defaultdict(list)
        self._timers: dict[int, asyncio.Task] = {}
        self._first_at: dict[int, float] = {}
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._tasks: set[asyncio.Task] = set()
        self._closed = False

    # ---------- live queue ----------

    def _enabled(self) -> bool:
        return bool(
            getattr(self.settings, "memory_enabled", False)
            and getattr(self.settings, "memory_live_enabled", False)
        )

    def enqueue(self, msg: Any) -> None:
        if self._closed or not self._enabled():
            return
        if getattr(msg, "is_bot", False) or getattr(msg, "db_id", None) is None:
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
        timer = self._timers.pop(gid, None)
        if timer is not None and not timer.done():
            timer.cancel()
        await self._flush_safe(gid)

    async def _flush_safe(self, gid: int) -> None:
        try:
            async with self._locks[gid]:
                await self._flush(gid)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("human memory live flush failed group=%s", gid)

    async def _flush(self, gid: int) -> None:
        if not self._enabled():
            self._pending.pop(gid, None)
            self._first_at.pop(gid, None)
            return
        snapshot = self._pending.get(gid, [])
        if not snapshot:
            return
        self._pending[gid] = []
        self._first_at.pop(gid, None)
        unique = sorted(
            {
                int(m.db_id): m
                for m in snapshot
                if getattr(m, "db_id", None) is not None
            }.values(),
            key=lambda m: int(m.db_id or 0),
        )
        if not unique:
            return
        first_id = min(int(m.db_id or 0) for m in unique)
        last_id = max(int(m.db_id or 0) for m in unique)
        snapshot_ts = int(time.time())
        rows = await self.store.db.execute_fetchall(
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
        db_rows = [self._row(r) for r in rows]
        have = {r.id for r in db_rows}
        for msg in unique:
            if int(msg.db_id or 0) not in have:
                from .db import MessageRow

                db_rows.append(
                    MessageRow(
                        id=int(msg.db_id or 0),
                        message_id=getattr(msg, "message_id", None),
                        group_id=gid,
                        user_id=int(msg.user_id),
                        nickname=str(msg.nickname),
                        content=str(msg.text),
                        ts=int(msg.ts),
                        is_bot=False,
                    )
                )
        db_rows.sort(key=lambda r: (r.id, r.ts))
        await self._process_scene(gid, db_rows)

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

    # ---------- backlog / unified run ----------

    async def run(
        self,
        group_ids: Any = None,
        *,
        concurrency: int = 1,
        max_scenes: int | None = None,
    ) -> dict[str, Any]:
        """Process all unprocessed conversations into scenes/memories."""
        if not getattr(self.settings, "memory_enabled", False):
            return {"enabled": False}
        if group_ids:
            groups = [int(g) for g in group_ids]
        else:
            whitelist = set(getattr(self.settings, "group_whitelist_set", set()) or set())
            if whitelist:
                groups = sorted(whitelist)
            else:
                rows = await self.store.db.execute_fetchall(
                    "SELECT DISTINCT group_id FROM messages ORDER BY group_id"
                )
                groups = [int(r[0]) for r in rows]
        # 潜水群（memory_lurk_group_ids）不看不记：未处理的消息直接标记已
        # 处理，不调用模型；已有记忆保留可用。加强群（memory_boost_group_ids）
        # 排到队列最前面先整理。显式指定群（管理脚本）时潜水不生效。
        lurk = getattr(self.settings, "memory_lurk_group_set", set()) or set()
        boost = getattr(self.settings, "memory_boost_group_set", set()) or set()
        lurked: list[int] = []
        if not group_ids:
            lurked = [g for g in groups if g in lurk]
            groups = [g for g in groups if g not in lurk]
        groups.sort(key=lambda g: (g not in boost, g))
        counters: dict[str, Any] = {
            "groups": len(groups) + len(lurked),
            "messages": 0,
            "scenes": 0,
            "memories": 0,
            "relationships": 0,
            "prospective": 0,
            "entities": 0,
            "threads": 0,
            "shared": 0,
            "skipped": 0,
            "lurked_messages": 0,
            "failed": 0,
            "users": set(),
        }
        for gid in lurked:
            rows = await self._unprocessed_rows(gid)
            if not rows:
                continue
            await self._mark_processed(gid, rows)
            counters["messages"] += len(rows)
            counters["skipped"] += len(rows)
            counters["lurked_messages"] += len(rows)
        # Build scene tasks for every unprocessed group, then run the model
        # extraction/verification concurrently; apply results per group in
        # chronological scene order so consolidation stays deterministic.
        prepared_tasks: list[tuple[int, int, list[Any]]] = []
        for gid in groups:
            rows = await self._unprocessed_rows(gid)
            if not rows:
                continue
            for seq, segment in enumerate(self._segment(rows)):
                prepared_tasks.append((int(gid), seq, segment))
        if max_scenes is not None:
            prepared_tasks = prepared_tasks[: max(1, int(max_scenes))]
        sem = asyncio.Semaphore(max(1, int(concurrency)))

        async def prepare(gid: int, seq: int, rows: list[Any]):
            if getattr(self.router, "exceeded", False):
                return None
            async with sem:
                if getattr(self.router, "exceeded", False):
                    return None
                result = await self._prepare_scene(gid, rows)
                return gid, seq, result

        gathered = await asyncio.gather(
            *(prepare(gid, seq, seg) for gid, seq, seg in prepared_tasks),
            return_exceptions=True,
        )
        grouped: dict[int, list[tuple[int, Any]]] = defaultdict(list)
        for item in gathered:
            if isinstance(item, Exception):
                log.warning("human memory scene preparation failed: %s", str(item)[:160])
                counters["failed"] += 1
                continue
            if item is None:
                continue
            gid, seq, prepared = item
            grouped[int(gid)].append((int(seq), prepared))

        for gid in groups:
            for _seq, prepared in sorted(grouped.get(int(gid), []), key=lambda x: x[0]):
                if prepared is None:
                    counters["failed"] += 1
                    continue
                if prepared.get("skip"):
                    await self._mark_processed(gid, prepared["rows"])
                    counters["messages"] += len(prepared["rows"])
                    counters["skipped"] += 1
                    continue
                result = await self._apply_prepared(prepared)
                if result is None:
                    counters["failed"] += 1
                    continue
                counters["messages"] += int(result.get("messages", 0))
                counters["scenes"] += int(result.get("scene", 0))
                counters["memories"] += int(result.get("memories", 0))
                counters["relationships"] += int(result.get("relationships", 0))
                counters["prospective"] += int(result.get("prospective", 0))
                counters["entities"] += int(result.get("entities", 0))
                counters["threads"] += int(result.get("threads", 0))
                counters["shared"] += int(result.get("shared", 0))
                counters["skipped"] += int(result.get("skipped", 0))
                counters["users"].update(result.get("users", []))

        finished = int(time.time())
        result: dict[str, Any] = {
            "enabled": True,
            "groups": counters["groups"],
            "profiles_updated": len(counters["users"]),
            "users_failed": counters["failed"],
            "notes_updated": 0,
            "scenes": counters["scenes"],
            "memories": counters["memories"],
            "relationships": counters["relationships"],
            "prospective": counters["prospective"],
            "entities": counters["entities"],
            "threads": counters["threads"],
            "shared": counters["shared"],
            "messages": counters["messages"],
            "skipped": counters["skipped"],
            "lurked_messages": counters.get("lurked_messages", 0),
            "failed": counters["failed"],
            "finished_at": finished,
        }
        try:
            await self.store.meta_set("last_memory_job_at", str(finished))
            await self.store.meta_set(
                "last_memory_job_date",
                datetime.now(self.tz).strftime("%Y-%m-%d"),
            )
            await self.store.meta_set(
                "last_memory_job_result", json.dumps(result, ensure_ascii=False)
            )
        except Exception:  # noqa: BLE001
            log.debug("memory job meta write failed", exc_info=True)
        return result

    def _segment(self, rows: list[Any]) -> list[list[Any]]:
        if not rows:
            return []
        gap = max(10, int(getattr(self.settings, "memory_scene_gap_seconds", 180) or 180))
        max_rows = max(10, int(getattr(self.settings, "memory_scene_max_messages", 120) or 120))
        max_chars = max(1000, int(getattr(self.settings, "memory_scene_max_chars", 12000) or 12000))
        scenes: list[list[Any]] = []
        current: list[Any] = []
        chars = 0
        for row in rows:
            size = min(len(str(row.content)), 300) + 32
            if current and (
                int(row.ts) - int(current[-1].ts) > gap
                or len(current) >= max_rows
                or chars + size > max_chars
            ):
                scenes.append(current)
                current = []
                chars = 0
            current.append(row)
            chars += size
        if current:
            scenes.append(current)
        return scenes

    async def _unprocessed_rows(self, gid: int) -> list[Any]:
        rows = await self.store.db.execute_fetchall(
            """
            SELECT m.* FROM messages m
            LEFT JOIN memory_processed p
              ON p.group_id=m.group_id AND p.message_id=m.id
            WHERE m.group_id=? AND p.message_id IS NULL
            ORDER BY m.ts ASC, m.id ASC
            """,
            (int(gid),),
        )
        return [self._row(r) for r in rows]

    async def _mark_processed(self, gid: int, rows: Iterable[Any]) -> None:
        values = [
            (int(gid), int(r.id)) for r in rows if getattr(r, "id", None) is not None
        ]
        if not values:
            return
        await self.store.db.executemany(
            "INSERT OR IGNORE INTO memory_processed(group_id, message_id) VALUES (?,?)",
            values,
        )
        await self.store.db.commit()

    # ---------- one scene ----------

    async def _process_scene(
        self, gid: int, rows: list[Any]
    ) -> dict[str, Any] | None:
        prepared = await self._prepare_scene(gid, rows)
        if prepared is None:
            return None
        if prepared.get("skip"):
            await self._mark_processed(gid, prepared["rows"])
            return {"messages": len(prepared["rows"]), "scene": 0, "skipped": 1}
        return await self._apply_prepared(prepared)

    async def _prepare_scene(
        self, gid: int, rows: list[Any]
    ) -> dict[str, Any] | None:
        """Read one scene, call the models, validate/verify; no DB writes."""
        if not rows:
            return {"skip": True, "rows": []}
        blocked = tuple(getattr(self.settings, "blocked_keyword_list", []) or [])
        opted = {
            int(r["user_id"])
            for r in await self.store.db.execute_fetchall("SELECT user_id FROM optouts")
        }
        forgotten_rows = await self.store.db.execute_fetchall(
            "SELECT key, value FROM meta WHERE key LIKE 'forgotten_before:%'"
        )
        forgotten: dict[int, int] = {}
        for raw in forgotten_rows:
            try:
                uid = int(str(raw["key"]).split(":", 1)[1])
                forgotten[uid] = int(float(raw["value"]))
            except (ValueError, IndexError):
                continue

        def visible(row: Any) -> bool:
            if row.is_bot:
                return True
            if int(row.user_id) in opted:
                return False
            if int(row.ts) <= forgotten.get(int(row.user_id), 0):
                return False
            if is_blocked(row.content, blocked):
                return False
            return safe_memory(row.content)

        human_rows = [r for r in rows if not r.is_bot and visible(r)]
        if not human_rows:
            return {"skip": True, "rows": rows}

        first_id = min(int(r.id) for r in rows)
        context_limit = max(
            0, int(getattr(self.settings, "memory_live_context_messages", 12))
        )
        earlier_lines: list[str] = []
        if context_limit:
            raw_context = await self.store.recent_messages(
                gid, max(context_limit * 3, context_limit + 8), before_id=first_id
            )
            kept = [r for r in raw_context if int(r.id) < first_id and visible(r)]
            for r in kept[-context_limit:]:
                earlier_lines.append(self._format_line(r, None, None))

        reply_hints = await self._reply_hints(gid, rows)
        existing_threads = await self._threads_context(gid, rows)
        participant_uids: set[int] = set()
        for row in rows:
            try:
                is_bot = row["is_bot"] if isinstance(row, dict) else getattr(row, "is_bot", False)
                uid = row["user_id"] if isinstance(row, dict) else getattr(row, "user_id", 0)
                if not is_bot and int(uid or 0) > 0:
                    participant_uids.add(int(uid))
            except (TypeError, ValueError, KeyError):
                continue
        alias_block = await identity_prompt_block(self.store, participant_uids)
        line_map: dict[int, Any] = {}
        window_lines: list[str] = []
        for row in rows:
            if not visible(row):
                continue
            if row.is_bot:
                window_lines.append(self._format_line(row, None, None))
                continue
            number = len(line_map) + 1
            line_map[number] = row
            window_lines.append(self._format_line(row, number, None))
            hint = reply_hints.get(int(row.id))
            if hint:
                window_lines.append(f"    ↪ 回复 {hint}")

        if not line_map:
            return {"skip": True, "rows": rows}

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
        prompt = build_scene_memory_prompt(
            group_name=group_name,
            conversation=conversation,
            threads=existing_threads,
            aliases=alias_block,
        )
        payload = await self._ask_json(
            prompt, parse_scene_payload, max_tokens=2800, group_id=gid
        )
        if payload is None:
            log.warning(
                "human memory extraction failed group=%s messages=%s; leaving for retry",
                gid,
                len(rows),
            )
            return None

        scene = self._validate_scene(payload.get("scene"), blocked)
        memories = self._validate_memories(
            payload.get("memories"), gid, line_map, blocked
        )
        relationships = self._validate_relationships(
            payload.get("relationships"), line_map
        )
        prospective = self._validate_prospective(
            payload.get("prospective"), line_map, blocked
        )
        entities = self._validate_entities(payload.get("entities"), line_map)
        threads = self._validate_threads(payload.get("threads"), gid, line_map, blocked)

        verified = False
        if getattr(self.settings, "memory_live_verify", True) and (
            memories or relationships or prospective or entities
        ):
            existing = await self._existing_context(line_map, memories)
            review_prompt = build_scene_verify_prompt(
                group_name=group_name,
                conversation=conversation,
                scene=(
                    f"topic={scene.get('topic')!r} summary={scene.get('summary')!r} "
                    f"importance={scene.get('importance')}"
                ),
                memories=self._render_memories(memories),
                relationships=self._render_relationships(relationships),
                prospective=self._render_prospective(prospective),
                entities=self._render_entities(entities),
                existing=existing,
                aliases=alias_block,
            )
            review = await self._ask_verify(
                review_prompt,
                {
                    "memories": len(memories),
                    "relationships": len(relationships),
                    "prospective": len(prospective),
                    "entities": len(entities),
                },
                group_id=gid,
            )
            if review is None:
                log.warning(
                    "human memory verification failed group=%s messages=%s; leaving for retry",
                    gid,
                    len(rows),
                )
                return None
            scene = self._apply_scene_review(scene, review.get("scene") or {})
            memories = self._apply_memory_review(
                memories, review.get("memories", {}), gid, line_map, blocked
            )
            relationships = self._apply_relationship_review(
                relationships, review.get("relationships", {}), line_map
            )
            prospective = self._apply_prospective_review(
                prospective, review.get("prospective", {}), line_map, blocked
            )
            entities = self._apply_entity_review(
                entities, review.get("entities", {}), line_map
            )
            verified = True

        if (
            not scene.get("summary")
            and not memories
            and not relationships
            and not prospective
            and not entities
            and not threads
        ):
            return {"skip": True, "rows": rows, "verified": verified}
        return {
            "gid": int(gid),
            "rows": rows,
            "line_map": line_map,
            "scene": scene,
            "memories": memories,
            "relationships": relationships,
            "prospective": prospective,
            "entities": entities,
            "threads": threads,
            "verified": verified,
        }

    async def _apply_prepared(self, prepared: dict[str, Any]) -> dict[str, Any]:
        gid = int(prepared["gid"])
        rows = prepared["rows"]
        line_map = prepared["line_map"]
        scene = prepared["scene"]
        memories = prepared["memories"]
        relationships = prepared["relationships"]
        prospective = prepared["prospective"]
        entities = prepared["entities"]
        threads = prepared.get("threads") or []
        verified = bool(prepared.get("verified"))

        wrote_scene = 0
        scene_id = 0
        if scene.get("summary"):
            scene_id = int(await self._insert_scene(gid, rows, line_map, scene) or 0)
            wrote_scene = 1

        users: set[int] = set()
        nickname_map: dict[int, str] = {}
        for row in rows:
            if not row.is_bot:
                nickname_map[int(row.user_id)] = str(row.nickname)

        threads_written = 0
        for item in threads:
            row = line_map.get(item.get("line"))
            if row is None or row.is_bot:
                continue
            if await self._apply_thread_event(gid, row, item, scene_id):
                threads_written += 1
                users.add(int(row.user_id))

        memories_written = 0
        for item in memories:
            row = line_map.get(item.get("line"))
            if row is None or row.is_bot:
                continue
            nickname_map[int(row.user_id)] = str(row.nickname)
            if await self._apply_person_memory(gid, row, item, scene_id=scene_id):
                memories_written += 1
                users.add(int(row.user_id))

        rel_written = 0
        for item in relationships:
            a = line_map.get(item.get("from_line"))
            b = line_map.get(item.get("to_line"))
            if a is None or b is None or a.is_bot or b.is_bot or a.user_id == b.user_id:
                continue
            await self._apply_relationship(gid, a, b, item)
            rel_written += 1

        pros_written = 0
        for item in prospective:
            row = line_map.get(item.get("line"))
            if row is None or row.is_bot:
                continue
            if await self._apply_prospective(gid, row, item):
                pros_written += 1
                users.add(int(row.user_id))

        ent_written = 0
        for item in entities:
            row = line_map.get(item.get("line"))
            if row is None or row.is_bot:
                continue
            try:
                entity_id = await self.store.upsert_entity(
                    item["name"], item.get("kind", ""), int(row.ts)
                )
                await self.store.add_user_entity(
                    gid, int(row.user_id), entity_id, int(row.ts)
                )
                ent_written += 1
            except Exception:  # noqa: BLE001
                log.exception("human memory entity failed group=%s", gid)

        shared_written = 0
        if scene_id and scene.get("summary"):
            shared_written = await self._record_shared_and_commitments(
                gid, rows, scene, scene_id
            )

        for uid in users:
            await self._refresh_summary(uid, gid, nickname_map.get(uid, ""))

        await self._mark_processed(gid, rows)
        await self.store.db.commit()
        summary = {
            "messages": len(rows),
            "scene": wrote_scene,
            "memories": memories_written,
            "relationships": rel_written,
            "prospective": pros_written,
            "entities": ent_written,
            "threads": threads_written,
            "shared": shared_written,
            "users": sorted(users),
            "verified": verified,
        }
        await self._record_result(gid, summary)
        log.info(
            "human memory group=%s messages=%s scene=%s memories=%s relations=%s "
            "prospective=%s entities=%s threads=%s users=%s verified=%s",
            gid,
            len(rows),
            wrote_scene,
            memories_written,
            rel_written,
            pros_written,
            ent_written,
            threads_written,
            len(users),
            verified,
        )
        return summary

    # ---------- validation ----------

    def _validate_scene(self, raw: Any, _blocked: tuple[str, ...]) -> dict[str, Any]:
        data = raw if isinstance(raw, dict) else {}
        topic = _clean(str(data.get("topic") or ""))[:16]
        summary = _clean(str(data.get("summary") or ""))[:500]
        if summary:
            summary = sanitize_summary(
                summary,
                enabled=bool(getattr(self.settings, "memory_sensitive_filter", True)),
            )
        if not safe_memory(topic):
            topic = ""
        try:
            importance = int(data.get("importance", 3))
        except (TypeError, ValueError):
            importance = 3
        importance = max(1, min(5, importance))
        return {"topic": topic, "summary": summary, "importance": importance}

    async def _threads_context(self, gid: int, rows: list[Any]) -> str:
        uids = sorted({int(r.user_id) for r in rows if not r.is_bot})
        if not uids:
            return ""
        marks = ",".join("?" for _ in uids)
        try:
            thread_rows = await self.store.db.execute_fetchall(
                f"""SELECT t.id,t.subject_qq,t.topic,t.goal,t.status,
                           t.last_event_at,
                           (SELECT description FROM thread_events e
                            WHERE e.thread_id=t.id
                            ORDER BY e.occurred_at DESC, e.id DESC LIMIT 1) AS last_desc
                    FROM memory_threads t
                    WHERE t.group_id=? AND t.subject_qq IN ({marks})
                    ORDER BY t.last_event_at DESC, t.id DESC LIMIT 5""",
                (int(gid), *uids),
            )
        except Exception:  # noqa: BLE001 - old database before migration
            return ""
        names = {int(r.user_id): r.nickname for r in rows if not r.is_bot}
        lines: list[str] = []
        for t in thread_rows:
            uid = int(t["subject_qq"] or 0)
            who = names.get(uid) or f"QQ{uid}"
            desc = str(t["last_desc"] or "").replace("\n", " ")[:80]
            lines.append(
                f"- 主线#{int(t['id'])} 对象={who} 主题={t['topic'] or ''} "
                f"目标={t['goal'] or ''} 状态={t['status'] or 'open'} 最近={desc}"
            )
        return "\n".join(lines)

    def _validate_threads(
        self,
        raw: Any,
        gid: int,
        line_map: dict[int, Any],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_THREADS:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            if type(line) is not int or line not in line_map:
                continue
            row = line_map[line]
            if row.is_bot or int(row.group_id) != int(gid):
                continue
            if is_blocked(str(row.content), blocked):
                continue
            event_type = str(item.get("event_type") or "update").strip().lower()
            if event_type not in THREAD_EVENT_TYPES:
                event_type = "update"
            status = str(item.get("status") or "").strip().lower()
            if status not in THREAD_STATUSES:
                status = {
                    "success": "done",
                    "failure": "failed",
                    "cancel": "cancelled",
                    "delay": "open",
                }.get(event_type, "open")
            topic = _clean(str(item.get("topic") or ""))[:16]
            goal = _clean(str(item.get("goal") or ""))[:80]
            description = _clean(str(item.get("description") or ""))[:160]
            quote = str(item.get("quote") or "").strip()[:120]
            if not quote or not _quote_ok(str(row.content), quote):
                continue
            if not safe_memory(topic + goal + description + quote):
                continue
            if not topic and not description:
                continue
            try:
                thread_id = int(item.get("thread_id") or 0)
            except (TypeError, ValueError):
                thread_id = 0
            marker = (line, event_type, (topic + description).casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append(
                {
                    "line": line,
                    "thread_id": max(0, thread_id),
                    "topic": topic,
                    "goal": goal,
                    "event_type": event_type,
                    "description": description,
                    "status": status,
                    "quote": quote,
                }
            )
        return out

    def _validate_memories(
        self,
        raw: Any,
        gid: int,
        line_map: dict[int, Any],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        others: dict[int, set[str]] = {}
        for number, row in line_map.items():
            if row.is_bot:
                continue
            name = _name(str(row.nickname), int(row.user_id))
            if len(name) >= 2:
                others.setdefault(int(row.user_id), set()).add(name)
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_MEMORIES:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            if type(line) is not int or line not in line_map:
                continue
            row = line_map[line]
            if row.is_bot or int(row.group_id) != int(gid):
                continue
            kind = str(item.get("kind") or "").strip()[:10]
            if kind not in MEMORY_KINDS:
                kind = "其他"
            key = _clean(str(item.get("key") or item.get("key_label") or ""))[:30]
            statement = _clean(str(item.get("statement") or item.get("value") or ""))[:200]
            quote = str(item.get("quote") or item.get("evidence") or "").strip()[:120]
            if not key or not statement or not quote:
                continue
            modality = str(item.get("modality") or "asserted").strip().lower()
            if modality in ("hypothetical", "joking", "relayed", "quoted", "rumor"):
                continue
            if modality not in MODALITY_VALUES:
                modality = "asserted"
            polarity = str(item.get("polarity") or "").strip().lower()
            if modality == "negative":
                polarity = "negative"
            if polarity not in POLARITY_VALUES:
                polarity = "neutral"
            short_ok = (
                len(quote) >= 2
                and len(str(row.content or "").strip()) <= 20
                and bool(_SHORT_QUOTE_OK.search(quote))
            ) or modality in ("corrected", "negative")
            if (len(quote) < 4 and not short_ok) or len(statement) < 4:
                continue
            if _TEMP_KEY.search(key) or _TEMP_STATEMENT.search(statement):
                continue
            if any(word in key for word in ("学校", "院校", "大学", "专业", "学历", "年级", "成绩", "考试", "六级", "四级")):
                kind = "学业"
            other_names = set()
            for uid, names in others.items():
                if uid != int(row.user_id):
                    other_names.update(names)
            if any(
                statement.startswith(name)
                or f"{name}在" in statement
                or f"{name}正在" in statement
                or f"{name}是" in statement
                for name in other_names
                if len(name) >= 2
            ):
                continue
            if not _quote_ok(str(row.content), quote):
                continue
            if not safe_memory(key + ":" + statement) or not safe_memory(quote):
                continue
            if is_blocked(str(row.content), blocked):
                continue
            scope = str(item.get("scope") or "global").strip().lower()
            if scope not in ("global", "group"):
                scope = "global"
            source_type = str(item.get("source_type") or "").strip().lower()
            if source_type not in SOURCE_TYPES:
                source_type = "self_stated"
            visibility, _allowed = visibility_for(
                scope=scope,
                requested=item.get("visibility"),
                group_id=gid,
                silent_groups=getattr(self.settings, "silent_group_set", set()),
            )
            marker = (line, key.casefold(), statement.casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append(
                {
                    "line": line,
                    "kind": kind,
                    "key": key,
                    "statement": statement,
                    "scope": scope,
                    "visibility": visibility,
                    "polarity": polarity,
                    "modality": modality,
                    "source_type": source_type,
                    "quote": quote,
                }
            )
        return out

    def _validate_relationships(
        self, raw: Any, line_map: dict[int, Any]
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_RELATIONSHIPS:
                break
            if not isinstance(item, dict):
                continue
            a = item.get("from_line")
            b = item.get("to_line")
            if type(a) is not int or type(b) is not int:
                continue
            if a not in line_map or b not in line_map or a == b:
                continue
            ra, rb = line_map[a], line_map[b]
            if ra.is_bot or rb.is_bot or ra.user_id == rb.user_id:
                continue
            rel = normalize_relation_label(str(item.get("rel") or ""))[:6]
            if not rel:
                continue
            quote = str(item.get("quote") or "").strip()
            if quote and not (
                _quote_ok(str(ra.content), quote) or _quote_ok(str(rb.content), quote)
            ):
                continue
            if not quote:
                quote = str(ra.content)[:60]
            marker = (a, b, rel)
            if marker in seen:
                continue
            seen.add(marker)
            out.append({"from_line": a, "to_line": b, "rel": rel, "quote": quote})
        return out

    def _validate_prospective(
        self,
        raw: Any,
        line_map: dict[int, Any],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        out: list[dict[str, Any]] = []
        seen: set[tuple[int, str]] = set()
        for item in raw:
            if len(out) >= MAX_WINDOW_PROSPECTIVE:
                break
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            if type(line) is not int or line not in line_map:
                continue
            row = line_map[line]
            if row.is_bot or is_blocked(str(row.content), blocked):
                continue
            kind = str(item.get("kind") or "plan").strip().lower()
            if kind not in PROSPECTIVE_KINDS:
                kind = "plan"
            content = _clean(str(item.get("content") or item.get("text") or ""))[:160]
            quote = str(item.get("quote") or "").strip()[:120]
            if not content or not quote or not _quote_ok(str(row.content), quote):
                continue
            if not safe_memory(content) or not safe_memory(quote):
                continue
            try:
                days = int(item.get("days", _DEFAULT_DAYS[kind]))
            except (TypeError, ValueError):
                days = _DEFAULT_DAYS[kind]
            days = max(1, min(365, days))
            marker = (line, content.casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append(
                {
                    "line": line,
                    "kind": kind,
                    "content": content,
                    "quote": quote,
                    "days": days,
                }
            )
        return out

    def _validate_entities(self, raw: Any, line_map: dict[int, Any]) -> list[dict[str, Any]]:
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
            name = _clean(str(item.get("name") or ""))[:16]
            kind = str(item.get("kind") or "").strip()[:6]
            if len(name) < 2 or not safe_memory(name) or name not in str(row.content):
                continue
            if kind not in ENTITY_KINDS:
                kind = ""
            marker = (line, name.casefold())
            if marker in seen:
                continue
            seen.add(marker)
            out.append({"line": line, "name": name, "kind": kind})
        return out

    # ---------- review application ----------

    def _apply_scene_review(
        self, scene: dict[str, Any], decision: dict[str, Any]
    ) -> dict[str, Any]:
        action = str(decision.get("action") or "keep").strip().lower()
        if action == "drop":
            return {"topic": "", "summary": "", "importance": scene.get("importance", 3)}
        if action == "fix":
            topic = _clean(str(decision.get("topic", scene.get("topic"))))[:16]
            summary = _clean(str(decision.get("summary", scene.get("summary"))))[:500]
            try:
                importance = int(decision.get("importance", scene.get("importance", 3)))
            except (TypeError, ValueError):
                importance = int(scene.get("importance", 3))
            summary = sanitize_summary(
                summary,
                enabled=bool(getattr(self.settings, "memory_sensitive_filter", True)),
            )
            return {
                "topic": topic if safe_memory(topic) else "",
                "summary": summary,
                "importance": max(1, min(5, importance)),
            }
        return scene

    def _apply_memory_review(
        self,
        memories: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        gid: int,
        line_map: dict[int, Any],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, item in enumerate(memories):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(item)
            elif action == "fix":
                candidate = {
                    "line": item["line"],
                    "kind": decision.get("kind") or item["kind"],
                    "key": decision.get("key") or item["key"],
                    "statement": decision.get("statement")
                    or decision.get("value")
                    or item["statement"],
                    "scope": decision.get("scope") or item["scope"],
                    "visibility": decision.get("visibility")
                    or item.get("visibility", "global"),
                    "polarity": decision.get("polarity") or item.get("polarity", "neutral"),
                    "modality": decision.get("modality") or item.get("modality", "asserted"),
                    "source_type": decision.get("source_type") or item["source_type"],
                    "quote": decision.get("quote") or item["quote"],
                }
                fixed = self._validate_memories([candidate], gid, line_map, blocked)
                if fixed:
                    kept.append(fixed[0])
        return kept[:MAX_WINDOW_MEMORIES]

    def _apply_relationship_review(
        self,
        items: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        line_map: dict[int, Any],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(item)
            elif action == "fix":
                candidate = {
                    "from_line": item["from_line"],
                    "to_line": item["to_line"],
                    "rel": decision.get("rel") or item["rel"],
                    "quote": decision.get("quote") or item.get("quote", ""),
                }
                fixed = self._validate_relationships([candidate], line_map)
                if fixed:
                    kept.append(fixed[0])
        return kept[:MAX_WINDOW_RELATIONSHIPS]

    def _apply_prospective_review(
        self,
        items: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        line_map: dict[int, Any],
        blocked: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(item)
            elif action == "fix":
                candidate = {
                    "line": item["line"],
                    "kind": decision.get("kind") or item["kind"],
                    "content": decision.get("content") or item["content"],
                    "quote": decision.get("quote") or item["quote"],
                    "days": decision.get("days", item.get("days")),
                }
                fixed = self._validate_prospective([candidate], line_map, blocked)
                if fixed:
                    kept.append(fixed[0])
        return kept[:MAX_WINDOW_PROSPECTIVE]

    def _apply_entity_review(
        self,
        items: list[dict[str, Any]],
        decisions: dict[int, dict[str, Any]],
        line_map: dict[int, Any],
    ) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            decision = decisions.get(i)
            if not decision:
                continue
            action = str(decision.get("action") or "").strip().lower()
            if action == "keep":
                kept.append(item)
            elif action == "fix":
                candidate = {
                    "line": item["line"],
                    "name": decision.get("name") or item["name"],
                    "kind": decision.get("kind") or item["kind"],
                }
                fixed = self._validate_entities([candidate], line_map)
                if fixed:
                    kept.append(fixed[0])
        return kept[:MAX_WINDOW_ENTITIES]

    # ---------- DB writes ----------

    async def _insert_scene(
        self,
        gid: int,
        rows: list[Any],
        line_map: dict[int, Any],
        scene: dict[str, Any],
    ) -> None:
        ts_values = [int(r.ts) for r in rows]
        human_users = sorted({int(r.user_id) for r in rows if not r.is_bot})
        message_ids = [int(r.id) for r in rows]
        now = int(time.time())
        decay = "episode"
        salience = base_salience(decay, int(scene.get("importance", 3)))
        cur = await self.store.db.execute(
            """
            INSERT INTO memory_scenes
                (group_id,started_ts,ended_ts,topic,summary,participants,
                 message_ids,importance,created_at,updated_at,visibility,
                 decay_class,last_reinforced_at,salience)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                int(gid),
                min(ts_values) if ts_values else now,
                max(ts_values) if ts_values else now,
                scene.get("topic", ""),
                scene.get("summary", ""),
                json.dumps(human_users, ensure_ascii=False),
                json.dumps(message_ids),
                int(scene.get("importance", 3)),
                now,
                now,
                "group",
                decay,
                max(ts_values) if ts_values else now,
                salience,
            ),
        )
        return int(cur.lastrowid or 0)

    async def _active_memories(
        self, uid: int, *, include_uncertain: bool = False
    ) -> list[dict[str, Any]]:
        statuses = "('active','uncertain')" if include_uncertain else "('active')"
        rows = await self.store.db.execute_fetchall(
            f"""SELECT * FROM person_memories
                WHERE user_id=? AND status IN {statuses}
                ORDER BY mention_count DESC, last_seen_ts DESC, id DESC""",
            (int(uid),),
        )
        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                evidence = json.loads(r["evidence"] or "[]")
            except (TypeError, ValueError):
                evidence = []
            out.append(
                {
                    "id": int(r["id"]),
                    "user_id": int(r["user_id"]),
                    "kind": str(r["kind"] or ""),
                    "key_label": str(r["key_label"] or ""),
                    "statement": str(r["statement"] or ""),
                    "scope": str(r["scope"] or "global"),
                    "status": str(r["status"]),
                    "source_type": str(r["source_type"] or "self_stated"),
                    "evidence": evidence if isinstance(evidence, list) else [],
                    "evidence_count": int(r["evidence_count"] or 0),
                    "first_seen_ts": int(r["first_seen_ts"] or 0),
                    "last_seen_ts": int(r["last_seen_ts"] or 0),
                    "mention_count": int(r["mention_count"] or 1),
                    "supersedes_id": int(r["supersedes_id"] or 0),
                    "value_norm": str(r["value_norm"] or ""),
                    "polarity": str(r["polarity"] or "neutral"),
                    "modality": str(r["modality"] or "asserted"),
                    "valid_from": int(r["valid_from"] or 0),
                    "valid_to": int(r["valid_to"] or 0),
                    "origin_group_id": int(r["origin_group_id"] or 0),
                    "visibility": str(r["visibility"] or "global"),
                    "allowed_groups": str(r["allowed_groups"] or "[]"),
                    "salience": float(r["salience"] or 0.5),
                    "decay_class": str(r["decay_class"] or "stable"),
                }
            )
        return out

    @staticmethod
    def _tier(source_type: str) -> int:
        return {"observed": 1, "corroborated": 2, "self_stated": 3}.get(
            str(source_type), 1
        )

    async def _add_memory_evidence(
        self,
        memory_id: int,
        evidence: dict[str, Any],
        stance: str,
        scene_id: int,
        now: int,
    ) -> None:
        if int(memory_id) <= 0:
            return
        await self.store.db.execute(
            """INSERT OR IGNORE INTO memory_evidence
               (memory_id,message_id,stance,episode_id,quote,recorded_at)
               VALUES (?,?,?,?,?,?)""",
            (
                int(memory_id),
                int(evidence.get("message_id") or 0),
                str(stance or "supports"),
                int(scene_id or 0),
                str(evidence.get("quote") or "")[:200],
                int(now),
            ),
        )

    async def _add_memory_link(
        self, from_id: int, to_id: int, relation: str, now: int
    ) -> None:
        if int(from_id) <= 0 or int(to_id) <= 0 or int(from_id) == int(to_id):
            return
        await self.store.db.execute(
            """INSERT OR IGNORE INTO memory_links
               (from_id,to_id,relation,created_at) VALUES (?,?,?,?)""",
            (int(from_id), int(to_id), str(relation), int(now)),
        )

    async def _enqueue_review(
        self,
        subject_qq: int,
        reason: str,
        priority: int,
        group_id: int = 0,
        thread_id: int = 0,
    ) -> None:
        if not getattr(self.settings, "memory_review_enabled", False):
            return
        try:
            from .review import enqueue_review

            await enqueue_review(
                self.store,
                subject_qq=int(subject_qq),
                reason=str(reason),
                priority=int(priority),
                group_id=int(group_id),
                thread_id=int(thread_id),
            )
        except Exception:  # noqa: BLE001 - review queue must never break memory
            log.debug("enqueue memory review failed", exc_info=True)

    async def _apply_person_memory(
        self, gid: int, row: Any, item: dict[str, Any], *, scene_id: int = 0
    ) -> bool:
        uid = int(row.user_id)
        existing = await self._active_memories(uid, include_uncertain=True)
        new_key = item["key"]
        canon = _canonical_key(new_key)
        single = canon in SINGLE_VALUE_KEYS or new_key in SINGLE_VALUE_KEYS
        evidence = _evidence_entry(gid, row, item["quote"], scene_id)
        now = int(time.time())
        stamp = int(row.ts)
        statement = item["statement"]
        source_type = item.get("source_type") or "self_stated"
        scope = item.get("scope", "global")
        visibility, allowed = visibility_for(
            scope=scope,
            requested=item.get("visibility"),
            group_id=gid,
            silent_groups=getattr(self.settings, "silent_group_set", set()),
        )
        modality = item.get("modality") or "asserted"
        polarity = item.get("polarity") or "neutral"
        if modality == "negative":
            polarity = "negative"
        value_norm = _norm_value(statement)
        decay_class = decay_class_for(str(item.get("kind") or ""), statement)
        salience = base_salience(decay_class)
        is_correction = (
            modality in ("corrected", "negative")
            or bool(_CORRECTION_RE.search(statement))
        )
        matches: list[dict[str, Any]] = []
        for old in existing:
            if _canonical_key(old["key_label"]) != canon:
                continue
            if not (single or old["kind"] == item["kind"]):
                continue
            old_vis = old.get("visibility") or "global"
            old_origin = int(old.get("origin_group_id") or 0)
            if old_vis != visibility:
                # A group-only fact must not overwrite a global one (or vice
                # versa); a single-value global claim can still be matched.
                if not (single and old_vis == visibility):
                    continue
            if visibility != "global" and old_origin and old_origin != int(gid):
                continue
            matches.append(old)
        same_match = next(
            (
                old
                for old in matches
                if (old.get("value_norm") or _norm_value(old["statement"]))
                == value_norm
            ),
            None,
        )
        if same_match is not None:
            matches = [same_match]
        else:
            active = [old for old in matches if old.get("status") == "active"]
            matches = active + [old for old in matches if old.get("status") != "active"]
        match = matches[0] if matches else None
        if match is not None:
            old_norm = match.get("value_norm") or _norm_value(match["statement"])
            if old_norm == value_norm:
                ev = list(match["evidence"])
                duplicate = any(
                    int(e.get("message_id") or 0) == int(row.id)
                    or str(e.get("quote") or "") == item["quote"]
                    for e in ev
                    if isinstance(e, dict)
                )
                if not duplicate:
                    ev.append(evidence)
                ev = ev[-12:]
                await self._add_memory_evidence(
                    int(match["id"]), evidence, "supports", scene_id, now
                )
                new_source = match["source_type"]
                if self._tier(source_type) > self._tier(new_source):
                    new_source = source_type
                await self.store.db.execute(
                    """UPDATE person_memories SET evidence=?, evidence_count=?,
                       mention_count=mention_count+CASE WHEN ? THEN 0 ELSE 1 END,
                       last_seen_ts=MAX(last_seen_ts,?),
                       last_confirmed_at=MAX(last_confirmed_at,?),
                       last_reinforced_at=MAX(last_reinforced_at,?),
                       source_type=?, updated_at=? WHERE id=?""",
                    (
                        json.dumps(ev, ensure_ascii=False),
                        len(ev),
                        1 if duplicate else 0,
                        stamp,
                        stamp,
                        stamp,
                        new_source,
                        now,
                        int(match["id"]),
                    ),
                )
                return True
            old_tier = self._tier(match["source_type"])
            new_tier = self._tier(source_type)
            newer = stamp >= int(match["last_seen_ts"])
            supersede = newer and modality != "uncertain" and (
                (
                    single
                    and (
                        is_correction
                        or new_tier > old_tier
                        or (new_tier == old_tier and newer)
                    )
                )
                or (not single and is_correction)
            )
            if supersede:
                relation = "corrects" if is_correction else "updates"
                await self.store.db.execute(
                    """UPDATE person_memories SET status='superseded', valid_to=?,
                       revision=revision+1, updated_at=? WHERE id=?""",
                    (stamp, now, int(match["id"])),
                )
                new_id = await self._insert_memory(
                    uid,
                    gid,
                    item,
                    evidence,
                    statement,
                    source_type,
                    int(match["id"]),
                    now,
                    stamp,
                    visibility=visibility,
                    allowed_groups=allowed,
                    polarity=polarity,
                    modality=modality,
                    decay_class=decay_class,
                    salience=salience,
                    scene_id=scene_id,
                )
                await self._add_memory_link(new_id, int(match["id"]), relation, now)
                await self._enqueue_review(
                    uid,
                    "correction" if is_correction else "conflict",
                    1 if is_correction else 2,
                    gid,
                    0,
                )
                return True
            new_id = await self._insert_memory(
                uid,
                gid,
                item,
                evidence,
                statement,
                source_type,
                0,
                now,
                stamp,
                status="uncertain",
                visibility=visibility,
                allowed_groups=allowed,
                polarity=polarity,
                modality=modality,
                decay_class=decay_class,
                salience=salience,
                scene_id=scene_id,
            )
            await self._add_memory_link(new_id, int(match["id"]), "contradicts", now)
            await self._enqueue_review(uid, "conflict", 1, gid, 0)
            return False
        new_id = await self._insert_memory(
            uid,
            gid,
            item,
            evidence,
            statement,
            source_type,
            0,
            now,
            stamp,
            status="uncertain" if modality == "uncertain" else "active",
            visibility=visibility,
            allowed_groups=allowed,
            polarity=polarity,
            modality=modality,
            decay_class=decay_class,
            salience=salience,
            scene_id=scene_id,
        )
        if is_correction:
            await self._enqueue_review(uid, "correction", 1, gid, 0)
        return True

    async def _insert_memory(
        self,
        uid: int,
        gid: int,
        item: dict[str, Any],
        evidence: dict[str, Any],
        statement: str,
        source_type: str,
        supersedes_id: int,
        now: int,
        stamp: int,
        *,
        status: str = "active",
        visibility: str = "global",
        allowed_groups: list[int] | None = None,
        polarity: str = "neutral",
        modality: str = "asserted",
        decay_class: str = "stable",
        salience: float = 0.5,
        scene_id: int = 0,
    ) -> int:
        cur = await self.store.db.execute(
            """
            INSERT INTO person_memories
                (user_id,kind,key_label,statement,scope,status,source_type,
                 evidence,evidence_count,first_seen_ts,last_seen_ts,mention_count,
                 supersedes_id,created_at,updated_at,value_norm,polarity,modality,
                 valid_from,valid_to,recorded_at,revision,last_confirmed_at,
                 origin_group_id,visibility,allowed_groups,last_accessed_at,
                 last_reinforced_at,salience,decay_class,
                 source_scope,witnessed_by,disclosure_scope,confidence)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                int(uid),
                item.get("kind", "其他"),
                item.get("key", "")[:30],
                statement[:200],
                item.get("scope", "global"),
                status,
                source_type,
                json.dumps([evidence], ensure_ascii=False),
                1,
                stamp,
                stamp,
                1,
                int(supersedes_id),
                now,
                now,
                _norm_value(statement),
                polarity,
                modality,
                stamp,
                0,
                now,
                1,
                stamp,
                int(gid),
                visibility,
                json.dumps(allowed_groups or []),
                0,
                stamp,
                float(salience),
                decay_class,
                "group" if str(visibility) == "group" else "public",
                "[]",
                "group" if str(visibility) == "group" else "public",
                0.8,
            ),
        )
        memory_id = int(cur.lastrowid or 0)
        await self._add_memory_evidence(
            memory_id, evidence, "supports", scene_id, now
        )
        return memory_id

    async def _apply_thread_event(
        self, gid: int, row: Any, item: dict[str, Any], scene_id: int = 0
    ) -> bool:
        uid = int(row.user_id)
        stamp = int(row.ts)
        now = int(time.time())
        topic = str(item.get("topic") or "").strip()[:16]
        goal = str(item.get("goal") or "").strip()[:80]
        description = str(item.get("description") or "").strip()[:160]
        event_type = str(item.get("event_type") or "update")
        status = str(item.get("status") or "open")
        quote = str(item.get("quote") or "")
        evidence = _evidence_entry(gid, row, quote, scene_id)
        thread = None
        requested_id = int(item.get("thread_id") or 0)
        if requested_id > 0:
            rows = await self.store.db.execute_fetchall(
                "SELECT * FROM memory_threads WHERE id=? AND subject_qq=? AND group_id=?",
                (requested_id, uid, int(gid)),
            )
            if rows:
                thread = rows[0]
        if thread is None and topic:
            rows = await self.store.db.execute_fetchall(
                """SELECT * FROM memory_threads
                   WHERE subject_qq=? AND group_id=? AND status IN ('open','stalled')
                     AND lower(topic)=lower(?)
                   ORDER BY last_event_at DESC, id DESC LIMIT 1""",
                (uid, int(gid), topic),
            )
            if rows:
                thread = rows[0]
        if thread is None and event_type != "goal" and not topic:
            await self._enqueue_review(uid, "thread_unlinked", 2, gid, 0)
            return False
        if thread is None:
            topic = topic or description[:16] or "事件主线"
            cur = await self.store.db.execute(
                """INSERT INTO memory_threads
                   (subject_qq,group_id,topic,goal,status,scope,started_at,
                    last_event_at,next_check_at,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    uid,
                    int(gid),
                    topic,
                    goal or topic,
                    status,
                    "group",
                    stamp,
                    stamp,
                    0,
                    now,
                    now,
                ),
            )
            thread_id = int(cur.lastrowid or 0)
            previous_event_id = 0
        else:
            thread_id = int(thread["id"])
            new_goal = goal or str(thread["goal"] or "")
            new_topic = topic or str(thread["topic"] or "")
            latest_at = int(thread["last_event_at"] or 0)
            new_status = status
            if stamp < latest_at:
                # A late-arriving old event belongs in history but must not
                # rewrite the thread's current state.
                new_status = str(thread["status"] or "open")
            elif event_type not in ("success", "failure", "cancel"):
                new_status = str(thread["status"] or "open")
                if new_status in ("done", "failed", "cancelled"):
                    new_status = "open"
            await self.store.db.execute(
                """UPDATE memory_threads SET topic=?, goal=?, status=?,
                       last_event_at=MAX(last_event_at,?), updated_at=?
                   WHERE id=?""",
                (new_topic, new_goal, new_status, stamp, now, thread_id),
            )
            prev = await self.store.db.execute_fetchall(
                "SELECT id FROM thread_events WHERE thread_id=? "
                "AND occurred_at <= ? ORDER BY occurred_at DESC, id DESC LIMIT 1",
                (thread_id, stamp),
            )
            previous_event_id = int(prev[0]["id"]) if prev else 0
        await self.store.db.execute(
            """INSERT INTO thread_events
               (thread_id,scene_id,event_type,description,occurred_at,
                previous_event_id,evidence_ids,created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                thread_id,
                int(scene_id),
                event_type,
                description or topic,
                stamp,
                previous_event_id,
                json.dumps([evidence], ensure_ascii=False),
                now,
            ),
        )
        if event_type in ("success", "failure", "cancel", "delay") or previous_event_id:
            await self._enqueue_review(
                uid,
                f"thread_{event_type}",
                3 if event_type in ("success", "failure", "cancel") else 4,
                gid,
                thread_id,
            )
        return True

    async def _record_shared_and_commitments(
        self,
        gid: int,
        rows: list[Any],
        scene: dict[str, Any],
        scene_id: int,
    ) -> int:
        """Record the bot's own shared experiences and promises.

        Bot lines are never used as evidence for a user fact; they live in
        their own tables instead.
        """
        now = int(time.time())
        summary = str(scene.get("summary") or "").strip()[:240]
        # Privacy gates also apply to shared experiences/commitments: a user
        # who opted out or asked to be forgotten must not appear in new rows.
        try:
            opted = {
                int(r[0])
                for r in await self.store.db.execute_fetchall(
                    "SELECT user_id FROM optouts"
                )
            }
        except Exception:  # noqa: BLE001
            opted = set()
        forgotten: dict[int, int] = {}
        try:
            for key, value in await self.store.db.execute_fetchall(
                "SELECT key,value FROM meta WHERE key LIKE 'forgotten_before:%'"
            ):
                uid_part = str(key).split(":", 1)[-1]
                if uid_part.isdigit():
                    forgotten[int(uid_part)] = int(value or 0)
        except Exception:  # noqa: BLE001
            forgotten = {}

        def _row_allowed(row: Any) -> bool:
            if row.is_bot:
                return True
            uid = int(row.user_id)
            if uid in opted:
                return False
            mark = forgotten.get(uid, 0)
            return not mark or int(row.ts) > mark

        rows = [r for r in rows if _row_allowed(r)]
        bot_rows = [r for r in rows if r.is_bot]
        human_rows = [r for r in rows if not r.is_bot]
        written = 0
        important = int(scene.get("importance", 3) or 3) >= 3
        if summary and important and bot_rows and human_rows:
            seen_users: set[int] = set()
            msg_ids = [int(r.id) for r in rows]
            happened = max(int(r.ts) for r in rows)
            for i, row in enumerate(rows):
                if row.is_bot:
                    continue
                uid = int(row.user_id)
                if uid in seen_users:
                    continue
                seen_users.add(uid)
                exists = await self.store.db.execute_fetchall(
                    "SELECT 1 FROM shared_experiences WHERE qq=? AND scene_id=? LIMIT 1",
                    (uid, int(scene_id)),
                )
                if exists:
                    continue
                await self.store.db.execute(
                    """INSERT INTO shared_experiences
                       (qq,group_id,thread_id,scene_id,summary,bot_role,
                        evidence_ids,happened_at,created_at)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        uid,
                        int(gid),
                        0,
                        int(scene_id),
                        summary,
                        "参与对话并回应",
                        json.dumps(msg_ids),
                        happened,
                        now,
                    ),
                )
                written += 1
        # Explicit commitments in the bot's own lines (e.g. “我明天帮你查”).
        commitment_re = re.compile(
            r"我(?:会|来|帮你|给你|明天|回头|下次|待会|晚点|记得)|"
            r"明天.{0,8}(?:给|帮|发|查|提醒)|回头.{0,8}(?:给|帮|发|查)"
        )
        last_human = None
        for idx, row in enumerate(rows):
            if not row.is_bot:
                last_human = row
                continue
            content = str(row.content or "").strip()
            if not content or not commitment_re.search(content):
                continue
            if re.search(r"[?？]|会不会|能不能|可不可以|要不要|是不是|如果", content):
                continue
            if len(content) < 4 or not safe_memory(content):
                continue
            target_uid = 0
            if row.message_id is not None:
                try:
                    rel = await self.store.db.execute_fetchall(
                        """SELECT dst_user FROM edge_events
                           WHERE group_id=? AND message_id=? AND kind='reply'
                           ORDER BY id DESC LIMIT 1""",
                        (int(gid), int(row.message_id)),
                    )
                    if rel:
                        target_uid = int(rel[0]["dst_user"] or 0)
                except Exception:  # noqa: BLE001
                    target_uid = 0
            if not target_uid and last_human is not None:
                target_uid = int(last_human.user_id)
            if not target_uid:
                continue
            if int(target_uid) in opted:
                continue
            if int(row.ts) <= forgotten.get(int(target_uid), 0):
                continue
            if is_blocked(content, tuple(getattr(self.settings, "blocked_keyword_list", []) or [])):
                continue
            exists = await self.store.db.execute_fetchall(
                "SELECT 1 FROM bot_commitments WHERE source_message_id=? LIMIT 1",
                (int(row.id),),
            )
            if exists:
                continue
            await self.store.db.execute(
                """INSERT INTO bot_commitments
                   (qq,group_id,content,source_message_id,due_at,status,
                    resolved_at,created_at,updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    int(target_uid),
                    int(gid),
                    content[:160],
                    int(row.id),
                    0,
                    "open",
                    0,
                    now,
                    now,
                ),
            )
            written += 1
        return written

    async def _apply_relationship(
        self, gid: int, a: Any, b: Any, item: dict[str, Any]
    ) -> None:
        now = int(time.time())
        stamp = max(int(a.ts), int(b.ts))
        evidence = _evidence_entry(gid, a, item.get("quote", ""))
        rows = await self.store.db.execute_fetchall(
            """SELECT id,evidence FROM person_relationships
               WHERE group_id=? AND ((src_user=? AND dst_user=? AND rel=?)
                   OR (src_user=? AND dst_user=? AND rel=?))""",
            (
                int(gid), int(a.user_id), int(b.user_id), item["rel"],
                int(b.user_id), int(a.user_id), item["rel"],
            ),
        )
        if rows:
            ev = []
            try:
                ev = json.loads(rows[0]["evidence"] or "[]")
            except (TypeError, ValueError):
                ev = []
            if isinstance(ev, list):
                ev.append(evidence)
            await self.store.db.execute(
                """UPDATE person_relationships SET evidence=?, last_seen_ts=MAX(last_seen_ts,?)
                   WHERE id=?""",
                (json.dumps(ev[-8:], ensure_ascii=False), stamp, int(rows[0]["id"])),
            )
            return
        await self.store.db.execute(
            """INSERT INTO person_relationships
               (group_id,src_user,dst_user,rel,evidence,first_seen_ts,last_seen_ts,status)
               VALUES (?,?,?,?,?,?,?,'active')""",
            (
                int(gid),
                int(a.user_id),
                int(b.user_id),
                item["rel"],
                json.dumps([evidence], ensure_ascii=False),
                min(int(a.ts), int(b.ts)),
                stamp,
            ),
        )

    async def _apply_prospective(
        self, gid: int, row: Any, item: dict[str, Any]
    ) -> bool:
        uid = int(row.user_id)
        now = int(time.time())
        content = item["content"]
        stamp = int(row.ts)
        expires = stamp + int(item.get("days", 30)) * 86400
        rows = await self.store.db.execute_fetchall(
            """SELECT id,evidence,expires_ts FROM prospective_items
               WHERE user_id=? AND status='open' AND content=?""",
            (uid, content),
        )
        evidence = _evidence_entry(gid, row, item["quote"])
        if rows:
            ev = []
            try:
                ev = json.loads(rows[0]["evidence"] or "[]")
            except (TypeError, ValueError):
                ev = []
            if isinstance(ev, list):
                ev.append(evidence)
            await self.store.db.execute(
                """UPDATE prospective_items SET evidence=?, expires_ts=MAX(expires_ts,?),
                   source_ts=MAX(source_ts,?), updated_at=? WHERE id=?""",
                (
                    json.dumps(ev[-8:], ensure_ascii=False),
                    expires,
                    stamp,
                    now,
                    int(rows[0]["id"]),
                ),
            )
            return True
        await self.store.db.execute(
            """INSERT INTO prospective_items
               (user_id,group_id,kind,content,due_ts,expires_ts,status,evidence,source_ts,created_at,updated_at)
               VALUES (?,?,?,?,?,?,'open',?,?,?,?)""",
            (
                uid,
                int(gid),
                item.get("kind", "plan"),
                content,
                0,
                expires,
                json.dumps([evidence], ensure_ascii=False),
                stamp,
                now,
                now,
            ),
        )
        return True

    async def _refresh_summary(self, uid: int, gid: int, nickname: str) -> None:
        now = int(time.time())
        memories = [
            m
            for m in await self._active_memories(uid)
            if not memory_expired(m, now) and effective_salience(m, now) >= 0.05
        ]
        # The stored profile summary/facets are shared across groups: only
        # global-visible facts may enter them. Group-scoped facts stay in
        # person_memories and are filtered per room at recall time.
        memories = [
            m for m in memories if str(m.get("visibility") or "global") == "global"
        ]
        parts: list[str] = []
        facet_items: dict[str, list[str]] = {
            "stable_facts": [],
            "long_term_interests": [],
            "recent_goals": [],
            "important_experiences": [],
            "interaction_prefs": [],
        }
        facet_ids: dict[str, list[int]] = {k: [] for k in facet_items}
        for m in memories:
            stmt = str(m["statement"]).strip()
            if not stmt:
                continue
            if len(parts) < 12 and len("；".join([*parts, stmt])) <= 320:
                parts.append(stmt)
            kind = str(m.get("kind") or "")
            if kind in ("偏好", "观点"):
                facet = "long_term_interests"
            elif kind in ("目标",):
                facet = "recent_goals"
            elif kind in ("经历", "其他"):
                facet = "important_experiences"
            elif kind in ("家庭", "性格", "习惯", "技能"):
                facet = "interaction_prefs"
            else:
                facet = "stable_facts"
            if len(facet_items[facet]) < 8:
                facet_items[facet].append(stmt[:120])
                facet_ids[facet].append(int(m["id"]))
        if not parts:
            for facet in facet_items:
                try:
                    await self.store.db.execute(
                        "DELETE FROM profile_facets WHERE user_id=? AND facet=?",
                        (int(uid), facet),
                    )
                except Exception:  # noqa: BLE001
                    pass
            return
        for facet, items in facet_items.items():
            if not items:
                await self.store.db.execute(
                    "DELETE FROM profile_facets WHERE user_id=? AND facet=?",
                    (int(uid), facet),
                )
                continue
            await self.store.db.execute(
                """INSERT INTO profile_facets
                   (user_id,facet,summary,evidence_ids,updated_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(user_id,facet) DO UPDATE SET
                       summary=excluded.summary,
                       evidence_ids=excluded.evidence_ids,
                       updated_at=excluded.updated_at""",
                (
                    int(uid),
                    facet,
                    "；".join(items)[:300],
                    json.dumps(facet_ids[facet]),
                    now,
                ),
            )
        name = nickname
        if not usable_name(name):
            profile = await self.store.get_profile(uid, raw=True)
            name = profile.nickname if profile else f"群友{uid}"
        summary = f"{name}：" + "；".join(parts)
        await self.store.touch_human_profile(
            user_id=uid,
            group_id=gid,
            nickname=name,
            summary=summary[:500],
            last_extracted_ts=0,
        )

    # ---------- helper queries / prompts ----------

    async def _reply_hints(self, gid: int, rows: list[Any]) -> dict[int, str]:
        qq_ids = [r.message_id for r in rows if r.message_id is not None]
        if not qq_ids:
            return {}
        marks = ",".join("?" for _ in qq_ids)
        try:
            events = await self.store.db.execute_fetchall(
                f"""SELECT e.message_id,e.dst_user,
                           COALESCE(p.nickname,'') AS nickname
                    FROM edge_events e
                    LEFT JOIN profiles p ON p.user_id=e.dst_user
                    WHERE e.group_id=? AND e.kind='reply' AND e.message_id IN ({marks})""",
                [int(gid), *qq_ids],
            )
        except Exception:  # noqa: BLE001
            return {}
        by_qq = {int(r.message_id): r for r in rows if r.message_id is not None}
        hints: dict[int, str] = {}
        for ev in events:
            row = by_qq.get(int(ev["message_id"] or 0))
            if row is None:
                continue
            name = _name(str(ev["nickname"] or ""), int(ev["dst_user"] or 0))
            hints[int(row.id)] = f"{name} 的消息"
        return hints

    async def _existing_context(
        self,
        line_map: dict[int, Any],
        memories: list[dict[str, Any]],
    ) -> str:
        relevant = {
            int(line_map[item["line"]].user_id)
            for item in memories
            if item.get("line") in line_map
        }
        speakers = {int(r.user_id) for r in line_map.values()}
        targets = relevant or speakers
        lines: list[str] = []
        for uid in sorted(targets):
            rows = await self._active_memories(uid)
            if not rows:
                continue
            nick = ""
            for r in line_map.values():
                if int(r.user_id) == uid:
                    nick = _name(str(r.nickname), uid)
                    break
            items = []
            for m in rows[:10]:
                date = datetime.fromtimestamp(
                    int(m["last_seen_ts"] or 0), self.tz
                ).strftime("%m-%d")
                items.append(
                    f"{m['key_label'] or m['kind']}={m['statement']}（{date}，{m['source_type']}）"
                )
            lines.append(f"{nick}（QQ {uid}）：" + "；".join(items))
        return "\n".join(lines)[:3000]

    @staticmethod
    def _render_memories(items: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"记忆[{i}]: line={m['line']} kind={m['kind']!r} key={m['key']!r} "
            f"statement={m['statement']!r} scope={m['scope']} "
            f"source_type={m['source_type']} quote={m['quote']!r}"
            for i, m in enumerate(items)
        )

    @staticmethod
    def _render_relationships(items: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"关系[{i}]: from_line={r['from_line']} to_line={r['to_line']} "
            f"rel={r['rel']!r} quote={r.get('quote','')!r}"
            for i, r in enumerate(items)
        )

    @staticmethod
    def _render_prospective(items: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"计划[{i}]: line={p['line']} kind={p['kind']} content={p['content']!r} "
            f"quote={p['quote']!r} days={p.get('days')}"
            for i, p in enumerate(items)
        )

    @staticmethod
    def _render_entities(items: list[dict[str, Any]]) -> str:
        return "\n".join(
            f"事物[{i}]: line={e['line']} name={e['name']!r} kind={e.get('kind','')!r}"
            for i, e in enumerate(items)
        )

    @staticmethod
    def _row(raw: Any) -> Any:
        from .db import MessageRow

        return MessageRow(
            id=int(raw["id"]),
            message_id=(
                int(raw["message_id"]) if raw["message_id"] is not None else None
            ),
            group_id=int(raw["group_id"]),
            user_id=int(raw["user_id"]),
            nickname=str(raw["nickname"]),
            content=str(raw["content"]),
            ts=int(raw["ts"]),
            is_bot=bool(raw["is_bot"]),
        )

    def _format_line(self, row: Any, number: int | None, _unused: Any) -> str:
        stamp = datetime.fromtimestamp(int(row.ts), self.tz).strftime("%m-%d %H:%M")
        name = _name(str(row.nickname), int(row.user_id))
        content = _clean(str(row.content))
        if row.is_bot:
            return f"    {stamp} 🤖 {name}: {content}"
        prefix = f"[{number}] " if number is not None else ""
        return f"{prefix}{stamp} {name}: {content}"

    async def _record_result(self, gid: int, summary: dict[str, Any]) -> None:
        try:
            await self.store.meta_set("last_realtime_memory_at", str(int(time.time())))
            await self.store.meta_set(
                "last_realtime_memory_result",
                json.dumps({"group_id": int(gid), **summary}, ensure_ascii=False),
            )
        except Exception:  # noqa: BLE001
            log.debug("human memory stats write failed", exc_info=True)

    async def _ask_json(
        self,
        prompt: str,
        parser: Any,
        *,
        max_tokens: int = 2800,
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
            except Exception as exc:  # noqa: BLE001
                log.warning("human memory LLM call failed: %s", str(exc)[:300])
                return None
            parsed = parser(result.text)
            if parsed is not None:
                return parsed
            log.warning(
                "human memory invalid JSON attempt=%d provider=%s",
                attempt + 1,
                getattr(result, "provider", ""),
            )
            await asyncio.sleep(1)
        return None

    async def _ask_parse(
        self,
        prompt: str,
        parser: Any,
        *,
        max_tokens: int = 2800,
        group_id: int | None = None,
    ) -> Any:
        return await self._ask_json(
            prompt, parser, max_tokens=max_tokens, group_id=group_id
        )

    async def _ask_verify(
        self,
        prompt: str,
        counts: dict[str, int],
        *,
        group_id: int | None = None,
    ) -> dict[str, Any] | None:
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
                        max_tokens=2200,
                        temperature=0.1,
                    )
            except Exception as exc:  # noqa: BLE001
                log.warning("human memory verify call failed: %s", str(exc)[:300])
                return None
            review = parse_scene_review(result.text)
            if review is None:
                log.warning(
                    "human memory verify invalid JSON attempt=%d provider=%s",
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
                "human memory verify omitted decisions attempt=%d; dropping omitted items",
                attempt + 1,
            )
            return review
        return None
