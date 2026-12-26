from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite

from .naming import merge_key, name_map
from .parse import merge_facts

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER,
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    nickname TEXT NOT NULL,
    content TEXT NOT NULL,
    ts INTEGER NOT NULL,
    is_bot INTEGER NOT NULL DEFAULT 0
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_messages_group_message
    ON messages(group_id, message_id) WHERE message_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_messages_group_ts
    ON messages(group_id, ts);
CREATE INDEX IF NOT EXISTS ix_messages_group_user_ts
    ON messages(group_id, user_id, ts);

CREATE TABLE IF NOT EXISTS profiles (
    user_id INTEGER PRIMARY KEY,
    nickname TEXT NOT NULL,
    facts TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '',
    last_extracted_ts INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL,
    group_ids TEXT NOT NULL DEFAULT '[]',
    aliases TEXT NOT NULL DEFAULT '[]',
    watermarks TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS group_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE (group_id, date)
);

-- 每群每天的模型调用量与 token 用量（聊天、主动搭话、入群判断、记忆抽取）。
CREATE TABLE IF NOT EXISTS group_llm_usage (
    group_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (group_id, day)
);

-- 群内「撅人」互动记录（纯娱乐，不经过模型）。
CREATE TABLE IF NOT EXISTS prank_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    actor_id INTEGER NOT NULL,
    target_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_prank_events_group_day
    ON prank_events(group_id, day, target_id);

CREATE TABLE IF NOT EXISTS optouts (
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (group_id, user_id)
);

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- 每群一局进行中的文字游戏（猜数字/24点/五子棋）。
CREATE TABLE IF NOT EXISTS games (
    group_id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    state TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

-- 群内游戏战绩，只用来做小排行榜。
CREATE TABLE IF NOT EXISTS game_scores (
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    game TEXT NOT NULL,
    wins INTEGER NOT NULL DEFAULT 0,
    played INTEGER NOT NULL DEFAULT 0,
    last_won INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (group_id, user_id, game)
);

CREATE TABLE IF NOT EXISTS stickers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    name TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    triggers TEXT NOT NULL DEFAULT '[]',
    content_type TEXT NOT NULL DEFAULT '',
    size INTEGER NOT NULL DEFAULT 0,
    source_user INTEGER NOT NULL DEFAULT 0,
    use_count INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    last_used_ts INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS member_names (
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    qq_nickname TEXT NOT NULL DEFAULT '',
    card TEXT NOT NULL DEFAULT '',
    names TEXT NOT NULL DEFAULT '[]',
    last_seen INTEGER NOT NULL,
    PRIMARY KEY (group_id, user_id)
);

-- 角色边：谁在哪个群是群主/管理员/成员（成员列表 + 消息事件）。
CREATE TABLE IF NOT EXISTS member_roles (
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    role TEXT NOT NULL DEFAULT 'member',
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (group_id, user_id)
);

-- 事物/事件节点：比赛、活动、地点、项目、作品、工具……
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL DEFAULT '',
    first_seen INTEGER NOT NULL,
    last_seen INTEGER NOT NULL
);

-- 人—事物边：谁提到/参与了什么。
CREATE TABLE IF NOT EXISTS user_entities (
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    entity_id INTEGER NOT NULL,
    weight INTEGER NOT NULL DEFAULT 1,
    first_seen INTEGER NOT NULL,
    last_seen INTEGER NOT NULL,
    PRIMARY KEY (group_id, user_id, entity_id)
);

-- 互动边：人与人之间的真实互动（@、回复）；weight 为累计次数。
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    src_user INTEGER NOT NULL,
    dst_user INTEGER NOT NULL,
    kind TEXT NOT NULL,
    weight INTEGER NOT NULL DEFAULT 1,
    first_seen INTEGER NOT NULL,
    last_seen INTEGER NOT NULL,
    UNIQUE (group_id, src_user, dst_user, kind)
);

-- 逐事件层：每一次互动/提及一条记录，时间取真实消息时间（时效性）。
CREATE TABLE IF NOT EXISTS edge_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    src_user INTEGER NOT NULL,
    dst_user INTEGER NOT NULL,
    kind TEXT NOT NULL,
    ts INTEGER NOT NULL,
    message_id INTEGER,
    UNIQUE (group_id, src_user, dst_user, kind, ts, message_id)
);

-- 逐事件层：每一次实体提及一条记录（谁、何时、哪个群提到了哪个实体）。
CREATE TABLE IF NOT EXISTS entity_mentions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    entity_id INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    message_id INTEGER,
    UNIQUE (group_id, user_id, entity_id, ts, message_id)
);

-- 入群申请：QQ 推来的申请留一份（seq 是这条申请在 QQ 那边的编号，flag 是
-- 审批时要交回去的凭证；同一条申请从事件和 QQ 列表各来一次也只算一条），
-- 处理过或已被别人处理的会标上状态。
CREATE TABLE IF NOT EXISTS join_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    group_id INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    flag TEXT NOT NULL DEFAULT '',
    nickname TEXT NOT NULL DEFAULT '',
    comment TEXT NOT NULL DEFAULT '',
    invitor_id INTEGER NOT NULL DEFAULT 0,
    doubt INTEGER,
    ts INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_join_requests
    ON join_requests(group_id, seq);
CREATE INDEX IF NOT EXISTS ix_messages_user
    ON messages(user_id);
"""


@dataclass
class MessageRow:
    id: int
    message_id: int | None
    group_id: int
    user_id: int
    nickname: str
    content: str
    ts: int
    is_bot: bool


@dataclass
class ProfileRow:
    user_id: int
    nickname: str
    facts: list[dict[str, Any]]
    summary: str
    last_extracted_ts: int
    group_ids: list[int]
    aliases: list[str] = field(default_factory=list)  # all display names seen
    watermarks: dict[int, int] = field(default_factory=dict)  # group -> extracted ts


@dataclass
class UserActivity:
    user_id: int
    nickname: str
    count: int
    last_ts: int


ALIAS_JUNK = (
    "加入了本群",
    "退出了本群",
    "撤回",
    "踢出",
    "禁言",
    "邀请",
    "群公告",
    "开启了",
    "修改了",
    "上传了",
    "分享",
)


def alias_ok(name: str) -> bool:
    """A display name worth remembering as an alias."""
    name = (name or "").strip()
    if not name:
        return False
    return not any(word in name for word in ALIAS_JUNK)


def merge_group_profiles(rows: Any) -> list[dict[str, Any]]:
    """Merge legacy per-(group,user) profile rows into one record per QQ
    user, oldest first so newer values win: facts unify by key, summaries
    and nicknames keep the newest non-empty, timestamps take the max."""
    by_user: dict[int, dict[str, Any]] = {}
    ordered = sorted(rows, key=lambda r: int(r["updated_at"] or 0))
    for row in ordered:
        try:
            facts = json.loads(row["facts"] or "[]")
            if not isinstance(facts, list):
                facts = []
        except json.JSONDecodeError:
            facts = []
        uid = int(row["user_id"])
        acc = by_user.setdefault(
            uid,
            {
                "user_id": uid,
                "nickname": "",
                "facts": [],
                "summary": "",
                "last_extracted_ts": 0,
                "group_ids": [],
            },
        )
        gid = int(row["group_id"])
        if gid not in acc["group_ids"]:
            acc["group_ids"].append(gid)
        if row["nickname"]:
            acc["nickname"] = str(row["nickname"])
        acc["facts"] = merge_facts(acc["facts"], facts, max_facts=200)
        if row["summary"]:
            acc["summary"] = str(row["summary"])
        acc["last_extracted_ts"] = max(
            acc["last_extracted_ts"], int(row["last_extracted_ts"] or 0)
        )
    return list(by_user.values())


@dataclass
class StickerRow:
    id: int
    filename: str
    name: str
    tags: list[str]
    triggers: list[str]
    content_type: str
    size: int
    source_user: int
    use_count: int
    created_at: int
    last_used_ts: int


class Store:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._db: aiosqlite.Connection | None = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Store.init() has not been called")
        return self._db

    async def init(self) -> None:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        from .episodes import SCHEMA as episodes_schema
        from .human import SCHEMA as human_schema
        from .semantic import SCHEMA as vector_schema

        await self._db.executescript(
            SCHEMA
            + episodes_schema
            + vector_schema
            + human_schema
            + """
            CREATE TABLE IF NOT EXISTS memory_impressions (
                user_id INTEGER PRIMARY KEY, impression TEXT NOT NULL DEFAULT '',
                recent TEXT NOT NULL DEFAULT '', impression_refs TEXT NOT NULL DEFAULT '[]',
                recent_refs TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE IF NOT EXISTS followup_offers (
                source_id INTEGER PRIMARY KEY, group_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL, offered INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS private_contacts (
                user_id INTEGER PRIMARY KEY,
                nickname TEXT NOT NULL DEFAULT '',
                remark TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                added_ts INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS private_blacklist (
                user_id INTEGER PRIMARY KEY,
                nickname TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                ts INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS voice_prefs (
                user_id INTEGER PRIMARY KEY,
                mode TEXT NOT NULL,
                ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS private_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                is_bot INTEGER NOT NULL,
                content TEXT NOT NULL,
                ts INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS private_modes (
                user_id INTEGER PRIMARY KEY,
                mode TEXT NOT NULL DEFAULT 'normal',
                ts INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS ix_private_messages_user
                ON private_messages(user_id, ts);
            CREATE INDEX IF NOT EXISTS ix_episodes_source ON episodes(source_id);
            CREATE TRIGGER IF NOT EXISTS expire_old_impression AFTER UPDATE OF facts ON profiles
            WHEN OLD.facts IS NOT NEW.facts BEGIN
                DELETE FROM memory_impressions WHERE user_id=NEW.user_id;
            END;
            CREATE TRIGGER IF NOT EXISTS forget_memory_source AFTER DELETE ON messages BEGIN
                DELETE FROM memory_vectors WHERE doc_id=old.id;
                DELETE FROM episodes WHERE source_id=old.id;
                DELETE FROM memory_processed WHERE message_id=old.id;
                DELETE FROM followup_offers WHERE source_id=old.id;
            END;
        """
        )
        await self._migrate_profiles_to_global()
        await self._migrate_profile_aliases()
        await self._migrate_profile_watermarks()
        await self._migrate_human_v2()
        await self._db.commit()

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def _migrate_profiles_to_global(self) -> None:
        """One brain: merge the legacy per-(group,user) profile rows into a
        single profile per QQ user. Runs once (file-level DB backup is taken
        before deploying this)."""
        if await self.meta_get("profile_schema") in ("2", "3", "4"):
            return
        rows = await self.db.execute_fetchall("SELECT * FROM profiles")
        if rows and "group_id" in rows[0].keys():
            merged = merge_group_profiles(rows)
            await self.db.execute("DROP TABLE profiles")
            await self._db.executescript(SCHEMA)
            for item in merged:
                await self.db.execute(
                    """
                    INSERT INTO profiles
                        (user_id, nickname, facts, summary,
                         last_extracted_ts, updated_at, group_ids)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["user_id"],
                        item["nickname"][:80],
                        json.dumps(item["facts"], ensure_ascii=False),
                        item["summary"][:500],
                        item["last_extracted_ts"],
                        int(time.time()),
                        json.dumps(item["group_ids"], ensure_ascii=False),
                    ),
                )
            log.info(
                "profiles migrated to global schema: %d legacy rows -> %d users",
                len(rows),
                len(merged),
            )
        await self.meta_set("profile_schema", "2")
        await self.db.commit()

    async def _migrate_profile_watermarks(self) -> None:
        """v4: per-group extraction watermarks (a global ts skipped older
        messages in other groups once full-history extraction started)."""
        if await self.meta_get("profile_schema") == "4":
            return
        cols = await self.db.execute_fetchall("PRAGMA table_info(profiles)")
        names = {str(row["name"]) for row in cols}
        if "watermarks" not in names:
            await self.db.execute(
                "ALTER TABLE profiles ADD COLUMN watermarks TEXT NOT NULL DEFAULT '{}'"
            )
        await self.meta_set("profile_schema", "4")
        await self.db.commit()

    async def _migrate_profile_aliases(self) -> None:
        """v3: remember every display name a person uses, so group cards do
        not break name recall (the 小蓝 case: card in one group, "." in
        another)."""
        if await self.meta_get("profile_schema") in ("3", "4"):
            return
        cols = await self.db.execute_fetchall("PRAGMA table_info(profiles)")
        names = {str(row["name"]) for row in cols}
        if "aliases" not in names:
            await self.db.execute(
                "ALTER TABLE profiles ADD COLUMN aliases TEXT NOT NULL DEFAULT '[]'"
            )
        await self.meta_set("profile_schema", "3")
        await self.db.commit()

    async def _migrate_human_v2(self) -> None:
        """Memory v2: evidence-correctable fields, event threads, shared
        experiences, visibility and decay metadata. Idempotent so every
        container start can repair an older database."""
        from .policy import base_salience, decay_class_for, visibility_for

        async def add_columns(table: str, columns: list[tuple[str, str]]) -> None:
            rows = await self.db.execute_fetchall(f"PRAGMA table_info({table})")
            names = {str(row["name"]) for row in rows}
            for name, definition in columns:
                if name not in names:
                    await self.db.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                    )

        await add_columns(
            "memory_scenes",
            [
                ("visibility", "TEXT NOT NULL DEFAULT 'group'"),
                ("decay_class", "TEXT NOT NULL DEFAULT 'episode'"),
                ("last_accessed_at", "INTEGER NOT NULL DEFAULT 0"),
                ("last_reinforced_at", "INTEGER NOT NULL DEFAULT 0"),
                ("salience", "REAL NOT NULL DEFAULT 0.5"),
            ],
        )
        await add_columns(
            "person_memories",
            [
                ("value_norm", "TEXT NOT NULL DEFAULT ''"),
                ("polarity", "TEXT NOT NULL DEFAULT 'neutral'"),
                ("modality", "TEXT NOT NULL DEFAULT 'asserted'"),
                ("valid_from", "INTEGER NOT NULL DEFAULT 0"),
                ("valid_to", "INTEGER NOT NULL DEFAULT 0"),
                ("recorded_at", "INTEGER NOT NULL DEFAULT 0"),
                ("revision", "INTEGER NOT NULL DEFAULT 1"),
                ("last_confirmed_at", "INTEGER NOT NULL DEFAULT 0"),
                ("origin_group_id", "INTEGER NOT NULL DEFAULT 0"),
                ("visibility", "TEXT NOT NULL DEFAULT 'global'"),
                ("allowed_groups", "TEXT NOT NULL DEFAULT '[]'"),
                ("last_accessed_at", "INTEGER NOT NULL DEFAULT 0"),
                ("last_reinforced_at", "INTEGER NOT NULL DEFAULT 0"),
                ("salience", "REAL NOT NULL DEFAULT 0.5"),
                ("decay_class", "TEXT NOT NULL DEFAULT 'stable'"),
            ],
        )
        await add_columns(
            "memory_review_queue",
            [("attempts", "INTEGER NOT NULL DEFAULT 0")],
        )
        if await self.meta_get("memory_schema") == "2":
            await self.db.commit()
            return
        rows = await self.db.execute_fetchall("SELECT * FROM person_memories")
        for row in rows:
            evidence = []
            try:
                loaded = json.loads(row["evidence"] or "[]")
                if isinstance(loaded, list):
                    evidence = loaded
            except (TypeError, ValueError):
                evidence = []
            first = evidence[0] if evidence and isinstance(evidence[0], dict) else {}
            try:
                gid = int(first.get("group_id") or 0)
            except (TypeError, ValueError):
                gid = 0
            scope = str(row["scope"] or "global")
            visibility, allowed = visibility_for(
                scope=scope, requested="", group_id=gid, silent_groups=set()
            )
            decay = decay_class_for(str(row["kind"] or ""))
            statement = str(row["statement"] or "").strip()
            created = int(row["created_at"] or 0)
            seen = int(row["last_seen_ts"] or created)
            await self.db.execute(
                """UPDATE person_memories SET
                       value_norm=?, polarity='neutral', modality='asserted',
                       valid_from=CASE WHEN valid_from=0 THEN first_seen_ts ELSE valid_from END,
                       recorded_at=CASE WHEN recorded_at=0 THEN ? ELSE recorded_at END,
                       revision=CASE WHEN revision<1 THEN 1 ELSE revision END,
                       last_confirmed_at=CASE WHEN last_confirmed_at=0 THEN ? ELSE last_confirmed_at END,
                       origin_group_id=?, visibility=?, allowed_groups=?,
                       last_reinforced_at=CASE WHEN last_reinforced_at=0 THEN ? ELSE last_reinforced_at END,
                       salience=CASE WHEN salience=0 THEN ? ELSE salience END,
                       decay_class=CASE WHEN decay_class='' THEN ? ELSE decay_class END
                   WHERE id=?""",
                (
                    statement.casefold(),
                    created,
                    seen,
                    gid,
                    visibility,
                    json.dumps(allowed),
                    seen,
                    base_salience(decay),
                    decay,
                    int(row["id"]),
                ),
            )
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                await self.db.execute(
                    """INSERT OR IGNORE INTO memory_evidence
                       (memory_id, message_id, stance, episode_id, quote, recorded_at)
                       VALUES (?,?, 'supports', 0, ?, ?)""",
                    (
                        int(row["id"]),
                        int(item.get("message_id") or 0),
                        str(item.get("quote") or "")[:200],
                        created,
                    ),
                )
        await self.meta_set("memory_schema", "2")
        await self.db.commit()

    async def enforce_silent_group_visibility(self, silent_groups: set[int]) -> int:
        """Silent observation rooms never export memories; repair any rows
        that were extracted before those rooms were marked silent."""
        silent = sorted({int(g) for g in (silent_groups or set()) if int(g)})
        if not silent:
            return 0
        marks = ",".join("?" for _ in silent)
        cur = await self.db.execute(
            f"""UPDATE person_memories
                SET visibility='group',
                    allowed_groups=json_array(origin_group_id),
                    updated_at=?
                WHERE origin_group_id IN ({marks})
                  AND origin_group_id>0
                  AND (visibility!='group' OR allowed_groups != json_array(origin_group_id))""",
            (int(time.time()), *silent),
        )
        await self.db.execute(
            f"UPDATE memory_scenes SET visibility='group' WHERE group_id IN ({marks})",
            silent,
        )
        await self.db.commit()
        return int(cur.rowcount or 0)

    # ---------- messages ----------

    async def add_message(
        self,
        *,
        message_id: int | None,
        group_id: int,
        user_id: int,
        nickname: str,
        content: str,
        ts: int,
        is_bot: bool = False,
    ) -> tuple[int | None, bool]:
        content = (content or "").strip()
        if not content:
            return None, False
        content = content[:2000]
        nickname = (nickname or str(user_id))[:80]
        cur = await self.db.execute(
            """
            INSERT OR IGNORE INTO messages
                (message_id, group_id, user_id, nickname, content, ts, is_bot)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message_id,
                group_id,
                user_id,
                nickname,
                content,
                int(ts),
                1 if is_bot else 0,
            ),
        )
        await self.db.commit()
        if cur.rowcount == 1 and cur.lastrowid is not None:
            return int(cur.lastrowid), True
        if message_id is not None:
            existing = await self.get_message(group_id, message_id)
            if existing is not None:
                return existing.id, False
        return None, False

    async def get_message(self, group_id: int, message_id: int) -> MessageRow | None:
        rows = await self.db.execute_fetchall(
            "SELECT * FROM messages WHERE group_id = ? AND message_id = ? LIMIT 1",
            (group_id, message_id),
        )
        return self._to_message(rows[0]) if rows else None

    async def recent_messages(
        self,
        group_id: int,
        limit: int,
        *,
        before_id: int | None = None,
        since_ts: int | None = None,
    ) -> list[MessageRow]:
        clauses = ["group_id = ?"]
        params: list[Any] = [group_id]
        if before_id is not None:
            clauses.append("id < ?")
            params.append(before_id)
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(since_ts)
        params.append(max(1, limit))
        rows = await self.db.execute_fetchall(
            f"SELECT * FROM messages WHERE {' AND '.join(clauses)} "
            "ORDER BY id DESC LIMIT ?",
            params,
        )
        return [self._to_message(row) for row in reversed(rows)]

    async def messages_for_user(
        self,
        group_id: int,
        user_id: int,
        since_ts: int,
        limit: int,
        *,
        since_id: int = 2**63 - 1,
    ) -> list[MessageRow]:
        rows = await self.db.execute_fetchall(
            """
            SELECT * FROM messages
            WHERE group_id = ? AND user_id = ? AND is_bot = 0 AND (ts,id) > (?,?)
            ORDER BY ts, id LIMIT ?
            """,
            (group_id, user_id, since_ts, since_id, max(1, limit)),
        )
        return [self._to_message(row) for row in rows]

    async def users_to_extract(
        self,
        group_id: int,
        since_ts: int,
        min_count: int,
    ) -> list[UserActivity]:
        rows = await self.db.execute_fetchall(
            """
            SELECT
                m.user_id AS user_id,
                (
                    SELECT m2.nickname FROM messages m2
                    WHERE m2.group_id = m.group_id AND m2.user_id = m.user_id
                    ORDER BY m2.id DESC LIMIT 1
                ) AS nickname,
                COUNT(*) AS count,
                MAX(m.ts) AS last_ts
            FROM messages m
            WHERE m.group_id = ? AND m.is_bot = 0 AND m.ts >= ?
            GROUP BY m.user_id
            HAVING COUNT(*) >= ?
            ORDER BY last_ts DESC
            """,
            (group_id, since_ts, max(1, min_count)),
        )
        return [
            UserActivity(
                user_id=int(row["user_id"]),
                nickname=str(row["nickname"] or row["user_id"]),
                count=int(row["count"]),
                last_ts=int(row["last_ts"]),
            )
            for row in rows
        ]

    async def last_bot_message_ts(self, group_id: int) -> int:
        rows = await self.db.execute_fetchall(
            "SELECT MAX(ts) AS ts FROM messages WHERE group_id = ? AND is_bot = 1",
            (group_id,),
        )
        return int(rows[0]["ts"] or 0) if rows else 0

    async def last_message_ts(self, group_id: int) -> int:
        """Timestamp of the newest message in the group, anyone's."""
        rows = await self.db.execute_fetchall(
            "SELECT MAX(ts) AS ts FROM messages WHERE group_id = ?",
            (group_id,),
        )
        return int(rows[0]["ts"] or 0) if rows else 0

    async def activity_counts(self, group_id: int, since_ts: int) -> tuple[int, int]:
        """(human, bot) message counts since a timestamp.

        Used to tell the model how much of the recent conversation is hers, so
        she can notice she has been talking too much.
        """
        rows = await self.db.execute_fetchall(
            """
            SELECT is_bot, COUNT(*) AS c FROM messages
            WHERE group_id = ? AND ts >= ?
            GROUP BY is_bot
            """,
            (group_id, int(since_ts)),
        )
        counts = {int(row["is_bot"]): int(row["c"]) for row in rows}
        return counts.get(0, 0), counts.get(1, 0)

    async def active_groups(self, since_ts: int) -> list[int]:
        rows = await self.db.execute_fetchall(
            "SELECT DISTINCT group_id FROM messages WHERE ts >= ? ORDER BY group_id",
            (since_ts,),
        )
        return [int(row["group_id"]) for row in rows]

    # ---------- profiles (global: one brain across groups) ----------

    async def _human_facts_for(
        self, user_ids: list[int]
    ) -> dict[int, list[dict[str, Any]]]:
        """Adapt active human-like memories to the legacy fact shape used by
        the recall/prompt layer; no model confidence is fabricated."""
        ids = sorted({int(u) for u in user_ids if int(u)})
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = await self.db.execute_fetchall(
            f"""SELECT * FROM person_memories
                WHERE user_id IN ({marks}) AND status='active'
                ORDER BY mention_count DESC, last_seen_ts DESC, id DESC""",
            ids,
        )
        grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            try:
                evidence = json.loads(r["evidence"] or "[]")
            except (TypeError, ValueError):
                evidence = []
            if not isinstance(evidence, list):
                evidence = []
            first = evidence[0] if evidence and isinstance(evidence[0], dict) else {}
            grouped[int(r["user_id"])].append(
                {
                    "id": int(r["id"]),
                    "key": str(r["key_label"] or r["kind"] or "记忆"),
                    "value": str(r["statement"] or ""),
                    "kind": str(r["kind"] or ""),
                    "scope": str(r["scope"] or "global"),
                    "status": str(r["status"] or "active"),
                    "source_type": str(r["source_type"] or "self_stated"),
                    "evidence": evidence,
                    "first_seen_ts": int(r["first_seen_ts"] or 0),
                    "last_seen_ts": int(r["last_seen_ts"] or 0),
                    "mention_count": int(r["mention_count"] or 1),
                    "source_id": first.get("message_id"),
                    "source_ts": first.get("ts") or int(r["last_seen_ts"] or 0),
                    "group_id": first.get("group_id"),
                    "quote": str(first.get("quote") or ""),
                    "human": True,
                    "value_norm": str(r["value_norm"] or ""),
                    "polarity": str(r["polarity"] or "neutral"),
                    "modality": str(r["modality"] or "asserted"),
                    "valid_from": int(r["valid_from"] or 0),
                    "valid_to": int(r["valid_to"] or 0),
                    "recorded_at": int(r["recorded_at"] or 0),
                    "revision": int(r["revision"] or 1),
                    "last_confirmed_at": int(r["last_confirmed_at"] or 0),
                    "origin_group_id": int(r["origin_group_id"] or 0),
                    "visibility": str(r["visibility"] or "global"),
                    "allowed_groups": str(r["allowed_groups"] or "[]"),
                    "last_accessed_at": int(r["last_accessed_at"] or 0),
                    "last_reinforced_at": int(r["last_reinforced_at"] or 0),
                    "salience": float(r["salience"] or 0.5),
                    "decay_class": str(r["decay_class"] or "stable"),
                }
            )
        return grouped

    async def _filter_fact_sources(self, profiles: list[ProfileRow]) -> None:
        """Hide retracted or edited evidence without rewriting stored profiles."""
        from .episodes import safe_memory, verified_excerpt

        ids = {
            f["source_id"]
            for p in profiles
            for f in p.facts
            if isinstance(f, dict)
            and type(f.get("source_id")) is int
            and 0 < f["source_id"] < 2**63
        }
        sources = {}
        if ids:
            rows = await self.db.execute_fetchall(
                """SELECT id,group_id,user_id,ts,content FROM messages m
                   WHERE id IN (SELECT value FROM json_each(?)) AND is_bot=0
                     AND NOT EXISTS (SELECT 1 FROM optouts o WHERE o.user_id=m.user_id)
                     AND m.ts > COALESCE((SELECT CAST(value AS INTEGER) FROM meta
                         WHERE key='forgotten_before:' || m.user_id),0)""",
                (json.dumps(list(ids)),),
            )
            sources = {row[0]: row for row in rows}
        for p in profiles:
            visible = []
            for fact in p.facts:
                if not isinstance(fact, dict):
                    continue
                if fact.get("human"):
                    visible.append(fact)
                    continue
                if "source_id" not in fact:
                    visible.append(fact)
                    continue
                sid = fact["source_id"]
                row = sources.get(sid) if type(sid) is int else None
                if (
                    row
                    and (row[1], row[2], row[3])
                    == (fact.get("group_id"), p.user_id, fact.get("source_ts"))
                    and safe_memory(row[4])
                    and safe_memory(fact.get("value"))
                    and safe_memory(str(fact.get("quote") or fact.get("value") or ""))
                    and verified_excerpt(
                        row[4], str(fact.get("quote") or fact.get("value") or "")
                    )
                ):
                    visible.append(fact)
            p.facts = visible

    async def get_profile(
        self, user_id: int, *, raw: bool = False
    ) -> ProfileRow | None:
        rows = await self.db.execute_fetchall(
            "SELECT * FROM profiles WHERE user_id = ? LIMIT 1",
            (user_id,),
        )
        if not rows:
            return None
        row = rows[0]
        try:
            facts = json.loads(row["facts"] or "[]")
            if not isinstance(facts, list):
                facts = []
        except json.JSONDecodeError:
            facts = []
        try:
            group_ids = json.loads(row["group_ids"] or "[]")
            if not isinstance(group_ids, list):
                group_ids = []
        except json.JSONDecodeError:
            group_ids = []
        try:
            aliases = json.loads(row["aliases"] or "[]")
            if not isinstance(aliases, list):
                aliases = []
        except (json.JSONDecodeError, KeyError):
            aliases = []
        try:
            watermarks = json.loads(row["watermarks"] or "{}")
            if not isinstance(watermarks, dict):
                watermarks = {}
        except (json.JSONDecodeError, KeyError):
            watermarks = {}
        watermarks = {int(k): int(v) for k, v in watermarks.items()}
        profile = ProfileRow(
            user_id=int(row["user_id"]),
            nickname=str(row["nickname"]),
            facts=facts,
            summary=str(row["summary"] or ""),
            last_extracted_ts=int(row["last_extracted_ts"] or 0),
            group_ids=[int(g) for g in group_ids],
            aliases=[str(a) for a in aliases],
            watermarks=watermarks,
        )
        if not raw:
            human = await self._human_facts_for([profile.user_id])
            if human.get(profile.user_id):
                profile.facts = human[profile.user_id]
            await self._filter_fact_sources([profile])
        return profile

    async def upsert_profile(
        self,
        *,
        user_id: int,
        group_id: int,
        nickname: str,
        facts: list[dict[str, Any]],
        summary: str,
        last_extracted_ts: int,
        aliases: list[str] | None = None,
        watermarks: dict[int, int] | None = None,
        chunk: list[MessageRow] | None = None,
    ) -> bool:
        """Keep the legacy timestamp map. Pair new extractions with an id in meta."""
        existing = await self.get_profile(user_id, raw=True)
        group_ids = list(existing.group_ids) if existing else []
        if group_id and group_id not in group_ids:
            group_ids.append(int(group_id))
        merged_aliases: list[str] = list(existing.aliases) if existing else []
        for alias in aliases or []:
            alias = str(alias).strip()[:40]
            if alias and alias not in merged_aliases:
                merged_aliases.append(alias)
        merged_aliases = merged_aliases[-12:]
        merged_watermarks: dict[int, int] = (
            dict(existing.watermarks) if existing else {}
        )
        for gid, ts in (watermarks or {}).items():
            merged_watermarks[int(gid)] = max(
                int(ts), merged_watermarks.get(int(gid), 0)
            )
        # Revalidate the entire extraction snapshot inside the actual write.
        snapshot = [[r.id, r.ts, r.content] for r in chunk or []]
        cur = await self.db.execute(
            """
            INSERT INTO profiles
                (user_id, nickname, facts, summary, last_extracted_ts,
                 updated_at, group_ids, aliases, watermarks)
            SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?
            WHERE ? = 0 OR (
                NOT EXISTS (SELECT 1 FROM optouts WHERE user_id=?)
                AND NOT EXISTS (
                    SELECT 1 FROM json_each(?) j LEFT JOIN messages m
                      ON m.id=json_extract(j.value,'$[0]') AND m.ts=json_extract(j.value,'$[1]')
                     AND m.content=json_extract(j.value,'$[2]') AND m.user_id=? AND m.group_id=?
                     AND m.is_bot=0 AND m.ts > COALESCE((SELECT CAST(value AS INTEGER)
                         FROM meta WHERE key='forgotten_before:' || m.user_id),0)
                    WHERE m.id IS NULL
                )
            )
            ON CONFLICT(user_id) DO UPDATE SET
                nickname = excluded.nickname,
                facts = excluded.facts,
                summary = excluded.summary,
                last_extracted_ts = MAX(last_extracted_ts, excluded.last_extracted_ts),
                updated_at = excluded.updated_at,
                group_ids = excluded.group_ids,
                aliases = excluded.aliases,
                watermarks = excluded.watermarks
            """,
            (
                user_id,
                nickname[:80],
                json.dumps(facts, ensure_ascii=False),
                summary[:500],
                int(last_extracted_ts),
                int(time.time()),
                json.dumps(group_ids, ensure_ascii=False),
                json.dumps(merged_aliases, ensure_ascii=False),
                json.dumps(merged_watermarks, ensure_ascii=False),
                len(snapshot),
                user_id,
                json.dumps(snapshot, ensure_ascii=False),
                user_id,
                group_id,
            ),
        )
        if cur.rowcount and chunk:
            await self.db.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)",
                (
                    f"extract_cursor:{user_id}:{group_id}",
                    f"{chunk[-1].ts}:{chunk[-1].id}",
                ),
            )
        await self.db.commit()
        return cur.rowcount == 1

    async def touch_human_profile(
        self,
        *,
        user_id: int,
        group_id: int,
        nickname: str,
        summary: str = "",
        last_extracted_ts: int = 0,
        aliases: list[str] | None = None,
        commit: bool = True,
    ) -> None:
        """Update identity/summary for the new memory model without touching
        the legacy `facts` column (which is being retired)."""
        existing = await self.get_profile(user_id, raw=True)
        group_ids = list(existing.group_ids) if existing else []
        if group_id and int(group_id) not in group_ids:
            group_ids.append(int(group_id))
        merged_aliases: list[str] = list(existing.aliases) if existing else []
        for alias in aliases or []:
            alias = str(alias).strip()[:40]
            if alias and alias not in merged_aliases:
                merged_aliases.append(alias)
        merged_aliases = merged_aliases[-12:]
        now = int(time.time())
        if existing is None:
            await self.db.execute(
                """INSERT INTO profiles
                   (user_id,nickname,facts,summary,last_extracted_ts,updated_at,group_ids,aliases,watermarks)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    int(user_id),
                    str(nickname or "")[:80],
                    "[]",
                    str(summary or "")[:500],
                    int(last_extracted_ts or 0),
                    now,
                    json.dumps(group_ids, ensure_ascii=False),
                    json.dumps(merged_aliases, ensure_ascii=False),
                    "{}",
                ),
            )
        else:
            await self.db.execute(
                """UPDATE profiles SET
                       nickname=CASE WHEN ?<>'' THEN ? ELSE nickname END,
                       summary=CASE WHEN ?<>'' THEN ? ELSE summary END,
                       last_extracted_ts=MAX(last_extracted_ts, ?),
                       updated_at=?,
                       group_ids=?,
                       aliases=?
                   WHERE user_id=?""",
                (
                    str(nickname or "")[:80],
                    str(nickname or "")[:80],
                    str(summary or "")[:500],
                    str(summary or "")[:500],
                    int(last_extracted_ts or 0),
                    now,
                    json.dumps(group_ids, ensure_ascii=False),
                    json.dumps(merged_aliases, ensure_ascii=False),
                    int(user_id),
                ),
            )
        if commit:
            await self.db.commit()

    async def all_profiles(self) -> list[ProfileRow]:
        """Every known person, for name-triggered recall (small table)."""
        rows = await self.db.execute_fetchall(
            "SELECT * FROM profiles ORDER BY updated_at DESC"
        )
        result: list[ProfileRow] = []
        for row in rows:
            try:
                facts = json.loads(row["facts"] or "[]")
                if not isinstance(facts, list):
                    facts = []
            except json.JSONDecodeError:
                facts = []
            try:
                group_ids = json.loads(row["group_ids"] or "[]")
                if not isinstance(group_ids, list):
                    group_ids = []
            except json.JSONDecodeError:
                group_ids = []
            try:
                aliases = json.loads(row["aliases"] or "[]")
                if not isinstance(aliases, list):
                    aliases = []
            except (json.JSONDecodeError, KeyError):
                aliases = []
            try:
                watermarks = json.loads(row["watermarks"] or "{}")
                if not isinstance(watermarks, dict):
                    watermarks = {}
            except (json.JSONDecodeError, KeyError):
                watermarks = {}
            watermarks = {int(k): int(v) for k, v in watermarks.items()}
            result.append(
                ProfileRow(
                    user_id=int(row["user_id"]),
                    nickname=str(row["nickname"]),
                    facts=facts,
                    summary=str(row["summary"] or ""),
                    last_extracted_ts=int(row["last_extracted_ts"] or 0),
                    group_ids=[int(g) for g in group_ids],
                    aliases=[str(a) for a in aliases],
                    watermarks=watermarks,
                )
            )
        human = await self._human_facts_for([p.user_id for p in result])
        for profile in result:
            if human.get(profile.user_id):
                profile.facts = human[profile.user_id]
        await self._filter_fact_sources(result)
        return result

    async def messages_in_range(
        self,
        group_id: int,
        start_ts: int,
        end_ts: int,
        limit: int = 400,
    ) -> list[MessageRow]:
        """All human messages in a time window, in order — the context the
        extractor needs to tell who said what (attribution fix)."""
        rows = await self.db.execute_fetchall(
            """
            SELECT * FROM messages m
            WHERE group_id = ? AND is_bot = 0 AND ts >= ? AND ts <= ?
              AND NOT EXISTS (SELECT 1 FROM optouts o WHERE o.user_id=m.user_id)
              AND ts > COALESCE((SELECT CAST(value AS INTEGER) FROM meta
                  WHERE key='forgotten_before:' || m.user_id),0)
            ORDER BY ts ASC, id ASC
            LIMIT ?
            """,
            (group_id, start_ts, end_ts, max(1, limit)),
        )
        return [
            MessageRow(
                id=int(row["id"]),
                message_id=row["message_id"],
                group_id=int(row["group_id"]),
                user_id=int(row["user_id"]),
                nickname=str(row["nickname"]),
                content=str(row["content"]),
                ts=int(row["ts"]),
                is_bot=bool(row["is_bot"]),
            )
            for row in rows
        ]

    async def touch_member(
        self,
        group_id: int,
        user_id: int,
        *,
        qq_nickname: str = "",
        card: str = "",
        ts: int | None = None,
    ) -> None:
        """Keep the QQ number -> names mapping for one group.

        A QQ account has a nickname of its own and may wear a different group
        card in every group; both belong to the same person. Every distinct
        name is kept in `names` so a rename never loses the old identity.
        """
        now = int(ts or time.time())
        rows = await self.db.execute_fetchall(
            "SELECT names FROM member_names WHERE group_id = ? AND user_id = ?",
            (group_id, user_id),
        )
        existing: list[str] = []
        if rows:
            try:
                existing = json.loads(rows[0]["names"] or "[]")
            except (TypeError, ValueError):
                existing = []
        added = 0
        for name in (qq_nickname, card):
            name = (name or "").strip()[:60]
            if name and name not in existing:
                existing.append(name)
                added += 1
        existing = existing[-20:]
        await self.db.execute(
            """
            INSERT INTO member_names (group_id, user_id, qq_nickname, card, names, last_seen)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(group_id, user_id) DO UPDATE SET
                qq_nickname = CASE WHEN excluded.qq_nickname != ''
                    THEN excluded.qq_nickname ELSE qq_nickname END,
                card = CASE WHEN excluded.card != ''
                    THEN excluded.card ELSE card END,
                names = excluded.names,
                last_seen = excluded.last_seen
            """,
            (
                group_id,
                user_id,
                (qq_nickname or "").strip()[:60],
                (card or "").strip()[:60],
                json.dumps(existing, ensure_ascii=False),
                now,
            ),
        )
        # Without this the row only lands when some other write happens to
        # commit; a batch importer that closes the store would roll it back.
        await self.db.commit()
        try:
            setattr(self, "_identity_cache", None)
        except Exception:  # noqa: BLE001
            pass
        # Keep the global profile's alias history in step with new cards so
        # profile-level recall sees every historical name too.
        if added:
            try:
                rows = await self.db.execute_fetchall(
                    "SELECT aliases FROM profiles WHERE user_id=?", (user_id,)
                )
                if rows:
                    try:
                        aliases = json.loads(rows[0]["aliases"] or "[]")
                        if not isinstance(aliases, list):
                            aliases = []
                    except (TypeError, ValueError):
                        aliases = []
                    changed = False
                    for label in (qq_nickname, card):
                        label = (label or "").strip()[:60]
                        if label and label not in aliases:
                            aliases.append(label)
                            changed = True
                    if changed:
                        await self.db.execute(
                            "UPDATE profiles SET aliases=? WHERE user_id=?",
                            (json.dumps(aliases[-24:], ensure_ascii=False), user_id),
                        )
                        await self.db.commit()
            except Exception:  # noqa: BLE001 - alias sync must never fail a message
                pass

    async def upsert_member_role(
        self, group_id: int, user_id: int, role: str, ts: int | None = None
    ) -> None:
        """Remember who is owner/admin/member here (role edge, person-group)."""
        now = int(ts or time.time())
        await self.db.execute(
            """
            INSERT INTO member_roles (group_id, user_id, role, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(group_id, user_id) DO UPDATE SET
                role = excluded.role,
                updated_at = excluded.updated_at
            """,
            (group_id, user_id, (role or "member")[:12], now),
        )
        await self.db.commit()

    async def role_of(self, group_id: int, user_id: int) -> str:
        rows = await self.db.execute_fetchall(
            "SELECT role FROM member_roles WHERE group_id=? AND user_id=?",
            (group_id, user_id),
        )
        return str(rows[0]["role"]) if rows else ""

    async def roles_of_user(self, user_id: int) -> list[tuple[int, str]]:
        """Every group this person has a role in, owner/admin first."""
        rows = await self.db.execute_fetchall(
            "SELECT group_id, role FROM member_roles WHERE user_id=?",
            (user_id,),
        )
        order = {"owner": 0, "admin": 1, "member": 2}
        return sorted(
            ((int(r["group_id"]), str(r["role"])) for r in rows),
            key=lambda item: order.get(item[1], 3),
        )

    async def member_roles_for(self, group_id: int) -> dict[int, str]:
        rows = await self.db.execute_fetchall(
            "SELECT user_id, role FROM member_roles WHERE group_id=?",
            (group_id,),
        )
        return {int(row["user_id"]): str(row["role"]) for row in rows}

    async def add_edge(
        self,
        group_id: int,
        src_user: int,
        dst_user: int,
        kind: str,
        ts: int | None = None,
    ) -> None:
        """One interaction between two people; repeats raise the weight."""
        now = int(ts or time.time())
        await self.db.execute(
            """
            INSERT INTO edges
                (group_id, src_user, dst_user, kind, weight, first_seen, last_seen)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(group_id, src_user, dst_user, kind) DO UPDATE SET
                weight = weight + 1,
                first_seen = MIN(first_seen, excluded.first_seen),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (group_id, src_user, dst_user, kind[:20], now, now),
        )
        await self.db.commit()

    async def edge_of(
        self, group_id: int, src_user: int, dst_user: int, kind: str
    ) -> dict[str, int] | None:
        rows = await self.db.execute_fetchall(
            "SELECT weight FROM edges WHERE group_id=? AND src_user=? AND dst_user=? AND kind=?",
            (group_id, src_user, dst_user, kind),
        )
        return {"weight": int(rows[0]["weight"])} if rows else None

    async def add_edge_events(
        self, events: list[tuple[int, int, int, str, int, int | None]]
    ) -> int:
        """Per-occurrence interaction events, each stamped with the real
        message time. Idempotent (INSERT OR IGNORE)."""
        if not events:
            return 0
        rows = [
            (int(g), int(s), int(d), str(k)[:20], int(t), int(mid) if mid else None)
            for (g, s, d, k, t, mid) in events
        ]
        await self.db.executemany(
            """
            INSERT OR IGNORE INTO edge_events
                (group_id, src_user, dst_user, kind, ts, message_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        await self.db.commit()
        return len(rows)

    async def add_entity_mentions(
        self, mentions: list[tuple[int, int, int, int, int | None]]
    ) -> int:
        """Per-occurrence entity mentions, each stamped with the real message
        time. Idempotent (INSERT OR IGNORE)."""
        if not mentions:
            return 0
        rows = [
            (int(g), int(u), int(e), int(t), int(mid) if mid else None)
            for (g, u, e, t, mid) in mentions
        ]
        await self.db.executemany(
            """
            INSERT OR IGNORE INTO entity_mentions
                (group_id, user_id, entity_id, ts, message_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        await self.db.commit()
        return len(rows)

    async def link_user_entity(
        self,
        group_id: int,
        user_id: int,
        entity_id: int,
        *,
        first_ts: int,
        last_ts: int,
        occurrences: int = 1,
    ) -> None:
        """Person–thing link refreshed from real mention times: create the
        link when absent (weight = occurrences), else widen its time span
        while keeping the larger count — extraction weights are preserved."""
        await self.db.execute(
            """
            INSERT INTO user_entities
                (group_id, user_id, entity_id, weight, first_seen, last_seen)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(group_id, user_id, entity_id) DO UPDATE SET
                weight = MAX(weight, excluded.weight),
                first_seen = MIN(first_seen, excluded.first_seen),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (
                group_id,
                user_id,
                entity_id,
                max(1, int(occurrences)),
                int(first_ts),
                int(last_ts),
            ),
        )
        await self.db.commit()

    async def refresh_entity_times(
        self, entity_id: int, first_ts: int, last_ts: int
    ) -> None:
        """Widen an entity node's time span to the real mention range."""
        await self.db.execute(
            """
            UPDATE entities
            SET first_seen = MIN(first_seen, ?), last_seen = MAX(last_seen, ?)
            WHERE id = ?
            """,
            (int(first_ts), int(last_ts), int(entity_id)),
        )
        await self.db.commit()

    async def all_entity_names(self) -> dict[str, int]:
        """Canonical entity names plus their unambiguous spellings, for
        mention matching: "6.3" points at GPT-6.3 the way people mean it."""
        rows = await self.db.execute_fetchall("SELECT id, name FROM entities")
        return name_map({str(r["name"]): int(r["id"]) for r in rows})

    async def add_relation_edge(
        self,
        group_id: int,
        src_user: int,
        dst_user: int,
        label: str,
        ts: int | None = None,
    ) -> None:
        """A typed relation edge (LLM-extracted): kind = rel:<label>."""
        await self.add_edge(group_id, src_user, dst_user, f"rel:{label[:12]}", ts)

    async def relations_for(
        self, group_id: int, user_id: int, limit: int = 5
    ) -> list[dict[str, object]]:
        rows = await self.db.execute_fetchall(
            """
            SELECT src_user, dst_user, kind, weight
            FROM edges
            WHERE group_id=? AND kind LIKE 'rel:%'
              AND (src_user=? OR dst_user=?)
            ORDER BY weight DESC, last_seen DESC
            LIMIT ?
            """,
            (group_id, user_id, user_id, max(1, int(limit))),
        )
        result: list[dict[str, object]] = []
        for row in rows:
            src = int(row["src_user"])
            result.append(
                {
                    "other": int(row["dst_user"]) if src == user_id else src,
                    "label": str(row["kind"])[4:],
                    "weight": int(row["weight"]),
                }
            )
        return result

    async def all_member_names_for(self, group_id: int) -> list[tuple[int, list[str]]]:
        """(user_id, [names...]) for everyone known in this group."""
        rows = await self.db.execute_fetchall(
            "SELECT user_id, qq_nickname, card, names FROM member_names WHERE group_id=?",
            (group_id,),
        )
        out: list[tuple[int, list[str]]] = []
        for row in rows:
            names = []
            for key in ("qq_nickname", "card"):
                value = str(row[key] or "").strip()
                if value:
                    names.append(value)
            try:
                names.extend(str(n) for n in json.loads(row["names"] or "[]"))
            except (TypeError, ValueError):
                pass
            out.append((int(row["user_id"]), names))
        return out

    async def top_partners(
        self, group_id: int, user_id: int, limit: int = 2
    ) -> list[dict[str, object]]:
        """Who this person interacts with most (@ / reply), by total weight,
        plus when they last interacted (real message time)."""
        rows = await self.db.execute_fetchall(
            """
            SELECT CASE WHEN src_user=? THEN dst_user ELSE src_user END AS other,
                   SUM(weight) AS total,
                   MAX(last_seen) AS last_ts
            FROM edges
            WHERE group_id=? AND kind IN ('at', 'reply')
              AND (src_user=? OR dst_user=?)
            GROUP BY other
            ORDER BY total DESC
            LIMIT ?
            """,
            (user_id, group_id, user_id, user_id, max(1, int(limit))),
        )
        return [
            {
                "other": int(row["other"]),
                "count": int(row["total"]),
                "last_ts": int(row["last_ts"] or 0),
            }
            for row in rows
        ]

    async def upsert_entity(self, name: str, kind: str, ts: int | None = None) -> int:
        """Get-or-create an entity node; returns its id.

        A spelling that differs from an existing node only in case, spaces or
        punctuation is the same thing, so the existing spelling is reused
        instead of growing a near-duplicate ("GPT 6.3" vs "GPT-6.3")."""
        name = name[:16]
        key = merge_key(name)
        existing = await self.db.execute_fetchall("SELECT name FROM entities")
        for row in existing:
            if merge_key(str(row["name"])) == key:
                name = str(row["name"])
                break
        now = int(ts or time.time())
        await self.db.execute(
            """
            INSERT INTO entities (name, kind, first_seen, last_seen)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                first_seen = MIN(first_seen, excluded.first_seen),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (name, (kind or "")[:6], now, now),
        )
        await self.db.commit()
        rows = await self.db.execute_fetchall(
            "SELECT id FROM entities WHERE name=?", (name,)
        )
        return int(rows[0]["id"])

    async def merge_entity_duplicates(self) -> int:
        """Fold entities whose names differ only in case, spaces or
        punctuation into the one with the most evidence. Deterministic,
        idempotent, zero tokens. Returns how many rows were folded."""
        rows = await self.db.execute_fetchall(
            """
            SELECT e.id, e.name,
                   COALESCE(SUM(ue.weight), 0) AS weight,
                   (SELECT COUNT(*) FROM entity_mentions m
                    WHERE m.entity_id = e.id) AS mentions
            FROM entities e
            LEFT JOIN user_entities ue ON ue.entity_id = e.id
            GROUP BY e.id
            """
        )
        groups: dict[str, list[tuple[int, str, int, int]]] = {}
        for row in rows:
            groups.setdefault(merge_key(str(row["name"])), []).append(
                (
                    int(row["id"]),
                    str(row["name"]),
                    int(row["weight"]),
                    int(row["mentions"]),
                )
            )
        merged = 0
        for items in groups.values():
            if len(items) < 2:
                continue
            keep = max(items, key=lambda item: (item[2], item[3], -item[0]))[0]
            for eid, *_rest in items:
                if eid != keep:
                    await self._fold_entity(eid, keep)
                    merged += 1
        if merged:
            await self.db.commit()
        return merged

    async def _fold_entity(self, old: int, keep: int) -> None:
        """Move one entity's links and mentions onto another, then delete it."""
        await self.db.execute(
            """
            INSERT INTO user_entities
                (group_id, user_id, entity_id, weight, first_seen, last_seen)
            SELECT group_id, user_id, ?, weight, first_seen, last_seen
            FROM user_entities WHERE entity_id = ?
            ON CONFLICT(group_id, user_id, entity_id) DO UPDATE SET
                weight = weight + excluded.weight,
                first_seen = MIN(first_seen, excluded.first_seen),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (keep, old),
        )
        await self.db.execute(
            """
            INSERT OR IGNORE INTO entity_mentions
                (group_id, user_id, entity_id, ts, message_id)
            SELECT group_id, user_id, ?, ts, message_id
            FROM entity_mentions WHERE entity_id = ?
            """,
            (keep, old),
        )
        await self.db.execute("DELETE FROM entity_mentions WHERE entity_id = ?", (old,))
        await self.db.execute("DELETE FROM user_entities WHERE entity_id = ?", (old,))
        await self.db.execute(
            """
            UPDATE entities SET
                first_seen = MIN(first_seen,
                    (SELECT first_seen FROM entities WHERE id = ?)),
                last_seen = MAX(last_seen,
                    (SELECT last_seen FROM entities WHERE id = ?)),
                kind = CASE WHEN kind = ''
                    THEN (SELECT kind FROM entities WHERE id = ?) ELSE kind END
            WHERE id = ?
            """,
            (old, old, old, keep),
        )
        await self.db.execute("DELETE FROM entities WHERE id = ?", (old,))

    async def add_user_entity(
        self,
        group_id: int,
        user_id: int,
        entity_id: int,
        ts: int | None = None,
    ) -> None:
        """Person–thing edge; repeats raise the weight."""
        now = int(ts or time.time())
        await self.db.execute(
            """
            INSERT INTO user_entities
                (group_id, user_id, entity_id, weight, first_seen, last_seen)
            VALUES (?, ?, ?, 1, ?, ?)
            ON CONFLICT(group_id, user_id, entity_id) DO UPDATE SET
                weight = weight + 1,
                first_seen = MIN(first_seen, excluded.first_seen),
                last_seen = MAX(last_seen, excluded.last_seen)
            """,
            (group_id, user_id, entity_id, now, now),
        )
        await self.db.commit()

    async def entities_for(
        self, group_id: int, user_id: int, limit: int = 3
    ) -> list[dict[str, object]]:
        rows = await self.db.execute_fetchall(
            """
            SELECT e.name, e.kind, ue.weight, ue.last_seen
            FROM user_entities ue JOIN entities e ON e.id = ue.entity_id
            WHERE ue.group_id=? AND ue.user_id=?
            ORDER BY ue.weight DESC, ue.last_seen DESC
            LIMIT ?
            """,
            (group_id, user_id, max(1, int(limit))),
        )
        return [
            {
                "name": str(r["name"]),
                "kind": str(r["kind"]),
                "weight": int(r["weight"]),
                "last_seen": int(r["last_seen"]),
            }
            for r in rows
        ]

    async def entity_people(
        self, group_id: int, entity_id: int, limit: int = 3
    ) -> list[dict[str, object]]:
        rows = await self.db.execute_fetchall(
            """
            SELECT user_id, weight FROM user_entities
            WHERE group_id=? AND entity_id=?
            ORDER BY weight DESC, last_seen DESC
            LIMIT ?
            """,
            (group_id, entity_id, max(1, int(limit))),
        )
        return [
            {"user_id": int(r["user_id"]), "weight": int(r["weight"])} for r in rows
        ]

    async def group_entities(
        self, group_id: int, limit: int = 300
    ) -> list[dict[str, object]]:
        rows = await self.db.execute_fetchall(
            """
            SELECT e.id, e.name, e.kind, COALESCE(SUM(ue.weight), 0) AS weight
            FROM entities e JOIN user_entities ue ON ue.entity_id = e.id
            WHERE ue.group_id=?
            GROUP BY e.id
            ORDER BY e.id DESC
            LIMIT ?
            """,
            (group_id, max(1, int(limit))),
        )
        return [
            {
                "id": int(r["id"]),
                "name": str(r["name"]),
                "kind": str(r["kind"]),
                "weight": int(r["weight"]),
            }
            for r in rows
        ]

    async def group_topic_entities(
        self, group_id: int, limit: int = 5
    ) -> list[dict[str, object]]:
        """What this group talks about most (group↔thing, summed over people)."""
        rows = await self.db.execute_fetchall(
            """
            SELECT e.name, SUM(ue.weight) AS total
            FROM user_entities ue JOIN entities e ON e.id = ue.entity_id
            WHERE ue.group_id=?
            GROUP BY e.id
            ORDER BY total DESC
            LIMIT ?
            """,
            (group_id, max(1, int(limit))),
        )
        return [{"name": str(r["name"]), "count": int(r["total"])} for r in rows]

    async def activate_nearby(
        self, group_id: int, seed_names: list[str], limit: int = 10
    ) -> list[dict[str, object]]:
        """Spreading activation: entities in the text light up linked people
        (weight) and, one hop further, the other things those people talk
        about (half weight). The caller lets the model pick what matters."""
        seeds = [name for name in seed_names if name]
        if not seeds:
            return []
        placeholders = ",".join("?" for _ in seeds)
        rows = await self.db.execute_fetchall(
            f"SELECT id, name FROM entities WHERE name IN ({placeholders})",
            tuple(seeds),
        )
        seed_ids = [int(r["id"]) for r in rows]
        if not seed_ids:
            return []
        ph = ",".join("?" for _ in seed_ids)
        scores: dict[tuple[str, int], float] = {}
        links: dict[tuple[str, int], set[str]] = {}
        seed_names_by_id = {int(r["id"]): str(r["name"]) for r in rows}

        node_ts: dict[tuple[str, int], int] = {}
        for r in await self.db.execute_fetchall(
            f"""
            SELECT entity_id, user_id, weight, last_seen FROM user_entities
            WHERE group_id=? AND entity_id IN ({ph})
            """,
            (group_id, *seed_ids),
        ):
            key = ("person", int(r["user_id"]))
            scores[key] = scores.get(key, 0.0) + float(r["weight"])
            links.setdefault(key, set()).add(seed_names_by_id[int(r["entity_id"])])
            node_ts[key] = max(node_ts.get(key, 0), int(r["last_seen"] or 0))

        people = [uid for (kind, uid) in scores if kind == "person"]
        if people:
            pph = ",".join("?" for _ in people)
            for r in await self.db.execute_fetchall(
                f"""
                SELECT user_id, entity_id, weight, last_seen FROM user_entities
                WHERE group_id=? AND user_id IN ({pph})
                """,
                (group_id, *people),
            ):
                eid = int(r["entity_id"])
                if eid in seed_ids:
                    continue
                key = ("entity", eid)
                scores[key] = scores.get(key, 0.0) + 0.5 * float(r["weight"])
                node_ts[key] = max(node_ts.get(key, 0), int(r["last_seen"] or 0))

        if not scores:
            return []
        # resolve labels in bulk
        entity_ids = [keyid for (kind, keyid) in scores if kind == "entity"]
        entity_names: dict[int, str] = {}
        if entity_ids:
            eph = ",".join("?" for _ in entity_ids)
            for r in await self.db.execute_fetchall(
                f"SELECT id, name FROM entities WHERE id IN ({eph})",
                tuple(entity_ids),
            ):
                entity_names[int(r["id"])] = str(r["name"])
        person_names: dict[int, str] = {}
        for uid in people:
            qq_name, card, _old = await self.member_names_for(group_id, uid)
            person_names[uid] = card or qq_name or str(uid)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        out: list[dict[str, object]] = []
        for (kind, keyid), score in ranked[: max(1, int(limit))]:
            if kind == "person":
                out.append(
                    {
                        "kind": "person",
                        "id": keyid,
                        "name": person_names.get(keyid, str(keyid)),
                        "score": round(score, 2),
                        "via": "、".join(sorted(links.get((kind, keyid), set()))),
                        "last_seen": node_ts.get((kind, keyid), 0),
                    }
                )
            else:
                out.append(
                    {
                        "kind": "entity",
                        "id": keyid,
                        "name": entity_names.get(keyid, str(keyid)),
                        "score": round(score, 2),
                        "via": "",
                        "last_seen": node_ts.get((kind, keyid), 0),
                    }
                )
        return out

    async def find_entity(self, name: str) -> dict[str, object] | None:
        rows = await self.db.execute_fetchall(
            "SELECT id, name, kind FROM entities WHERE name=?", (name[:16],)
        )
        if not rows:
            return None
        return {
            "id": int(rows[0]["id"]),
            "name": str(rows[0]["name"]),
            "kind": str(rows[0]["kind"]),
        }

    async def message_owner(self, group_id: int, message_id: int) -> int | None:
        """Who sent the message with this id (reply edges resolve through it)."""
        rows = await self.db.execute_fetchall(
            "SELECT user_id FROM messages WHERE group_id=? AND message_id=? LIMIT 1",
            (group_id, message_id),
        )
        return int(rows[0]["user_id"]) if rows else None

    async def user_nicknames(self, user_id: int) -> list[str]:
        """Every display name this person has used in any group: the account
        nickname, group cards, and every name seen in old messages."""
        names: list[str] = []

        def add(name: str) -> None:
            name = str(name or "").strip()[:40]
            if name and name not in names and alias_ok(name):
                names.append(name)

        rows = await self.db.execute_fetchall(
            "SELECT qq_nickname, card, names, MAX(last_seen) AS m "
            "FROM member_names WHERE user_id = ? GROUP BY group_id "
            "ORDER BY m DESC",
            (user_id,),
        )
        for row in rows:
            add(row["qq_nickname"])
            add(row["card"])
            try:
                for name in json.loads(row["names"] or "[]"):
                    add(name)
            except (TypeError, ValueError):
                pass

        # Older names survive only in the message history.
        rows = await self.db.execute_fetchall(
            "SELECT nickname, MAX(ts) AS m FROM messages WHERE user_id = ? "
            "AND ts > COALESCE((SELECT CAST(value AS INTEGER) FROM meta "
            "WHERE key='forgotten_before:' || messages.user_id),0) "
            "AND nickname != '' GROUP BY nickname ORDER BY m DESC LIMIT 40",
            (user_id,),
        )
        for row in rows:
            add(row["nickname"])
        return names[:20]

    async def member_names_for(
        self, group_id: int, user_id: int
    ) -> tuple[str, str, list[str]]:
        """(qq_nickname, card, all names) for one person in one group."""
        rows = await self.db.execute_fetchall(
            "SELECT qq_nickname, card, names FROM member_names "
            "WHERE group_id = ? AND user_id = ?",
            (group_id, user_id),
        )
        if not rows:
            return "", "", []
        try:
            names = json.loads(rows[0]["names"] or "[]")
        except (TypeError, ValueError):
            names = []
        return (
            str(rows[0]["qq_nickname"] or ""),
            str(rows[0]["card"] or ""),
            [str(n) for n in names],
        )

    # ---------- group notes ----------
    async def group_notes(self, group_id: int, limit: int = 2) -> list[tuple[str, str]]:
        rows = await self.db.execute_fetchall(
            "SELECT date, summary FROM group_notes WHERE group_id = ? "
            "ORDER BY date DESC LIMIT ?",
            (group_id, max(1, limit)),
        )
        return [(str(row["date"]), str(row["summary"])) for row in rows]

    async def upsert_group_note(self, group_id: int, date: str, summary: str) -> None:
        await self.db.execute(
            """
            INSERT INTO group_notes (group_id, date, summary, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(group_id, date) DO UPDATE SET
                summary = excluded.summary,
                created_at = excluded.created_at
            """,
            (group_id, date, summary[:1000], int(time.time())),
        )
        await self.db.commit()

    # ---------- text games ----------
    async def load_game(self, group_id: int) -> dict[str, object] | None:
        rows = await self.db.execute_fetchall(
            "SELECT kind,state,updated_at FROM games WHERE group_id=?",
            (int(group_id),),
        )
        if not rows:
            return None
        try:
            state = json.loads(rows[0]["state"] or "{}")
        except (TypeError, ValueError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        return {
            "kind": str(rows[0]["kind"] or ""),
            "state": state,
            "updated_at": int(rows[0]["updated_at"] or 0),
        }

    async def save_game(
        self, group_id: int, kind: str, state: dict[str, object], ts: int
    ) -> None:
        await self.db.execute(
            """INSERT INTO games (group_id,kind,state,updated_at) VALUES (?,?,?,?)
               ON CONFLICT(group_id) DO UPDATE SET
                 kind=excluded.kind,state=excluded.state,updated_at=excluded.updated_at""",
            (
                int(group_id),
                str(kind)[:16],
                json.dumps(state, ensure_ascii=False),
                int(ts),
            ),
        )
        await self.db.commit()

    async def clear_game(self, group_id: int) -> None:
        await self.db.execute("DELETE FROM games WHERE group_id=?", (int(group_id),))
        await self.db.commit()

    async def add_game_score(
        self, group_id: int, user_id: int, game: str, *, won: bool, ts: int
    ) -> None:
        await self.db.execute(
            """INSERT INTO game_scores (group_id,user_id,game,wins,played,last_won)
               VALUES (?,?,?,?,?,?)
               ON CONFLICT(group_id,user_id,game) DO UPDATE SET
                 wins=game_scores.wins+excluded.wins,
                 played=game_scores.played+excluded.played,
                 last_won=MAX(game_scores.last_won,excluded.last_won)""",
            (
                int(group_id),
                int(user_id),
                str(game)[:16],
                1 if won else 0,
                1,
                int(ts) if won else 0,
            ),
        )
        await self.db.commit()

    async def game_leaderboard(
        self, group_id: int, game: str, limit: int = 5
    ) -> list[dict[str, object]]:
        rows = await self.db.execute_fetchall(
            """SELECT user_id,wins,played FROM game_scores
               WHERE group_id=? AND game=? AND wins>0
               ORDER BY wins DESC,last_won DESC LIMIT ?""",
            (int(group_id), str(game)[:16], max(1, int(limit))),
        )
        return [
            {
                "user_id": int(row["user_id"]),
                "wins": int(row["wins"]),
                "played": int(row["played"]),
            }
            for row in rows
        ]

    # ---------- opt-out ----------

    async def is_optout(self, group_id: int, user_id: int) -> bool:
        rows = await self.db.execute_fetchall(
            "SELECT 1 FROM optouts WHERE group_id = ? AND user_id = ? LIMIT 1",
            (group_id, user_id),
        )
        return bool(rows)

    async def set_optout(self, group_id: int, user_id: int) -> None:
        await self.db.execute(
            "INSERT OR IGNORE INTO optouts(group_id, user_id, created_at) VALUES (?, ?, ?)",
            (group_id, user_id, int(time.time())),
        )
        await self.db.commit()

    async def clear_optout(self, group_id: int, user_id: int) -> None:
        await self.db.execute(
            "DELETE FROM optouts WHERE group_id = ? AND user_id = ?",
            (group_id, user_id),
        )
        await self.db.commit()

    # ---------- private chat ----------

    async def allow_private(
        self,
        user_id: int,
        *,
        nickname: str = "",
        remark: str = "",
        source: str = "",
    ) -> None:
        await self.db.execute(
            """INSERT INTO private_contacts(user_id,nickname,remark,source,added_ts)
            VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET
            nickname=excluded.nickname,remark=excluded.remark,
            source=excluded.source,added_ts=excluded.added_ts""",
            (int(user_id), nickname[:40], remark[:40], source[:30], int(time.time())),
        )
        await self.db.commit()

    async def is_private_allowed(self, user_id: int) -> bool:
        rows = await self.db.execute_fetchall(
            "SELECT 1 FROM private_contacts WHERE user_id=?", (int(user_id),)
        )
        return bool(rows)

    async def block_private(
        self,
        user_id: int,
        *,
        nickname: str = "",
        reason: str = "",
        source: str = "",
    ) -> None:
        """Blacklist a private contact and drop them from the whitelist."""
        await self.db.execute(
            """INSERT INTO private_blacklist(user_id,nickname,reason,source,ts)
            VALUES (?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET
            nickname=excluded.nickname, reason=excluded.reason,
            source=excluded.source, ts=excluded.ts""",
            (
                int(user_id),
                nickname[:40],
                reason[:80],
                source[:30],
                int(time.time()),
            ),
        )
        await self.db.execute(
            "DELETE FROM private_contacts WHERE user_id=?", (int(user_id),)
        )
        await self.db.commit()

    async def is_private_blocked(self, user_id: int) -> bool:
        rows = await self.db.execute_fetchall(
            "SELECT 1 FROM private_blacklist WHERE user_id=?", (int(user_id),)
        )
        return bool(rows)

    async def unblock_private(self, user_id: int) -> None:
        await self.db.execute(
            "DELETE FROM private_blacklist WHERE user_id=?", (int(user_id),)
        )
        await self.db.commit()

    async def private_blacklist(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = await self.db.execute_fetchall(
            "SELECT * FROM private_blacklist ORDER BY ts DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [dict(row) for row in rows]

    async def set_voice_pref(self, user_id: int, mode: str) -> None:
        """Remember how this person wants her voice: 'text' (cannot/will not
        listen) or 'voice' (asked for it). Explicit signals flip it both ways."""
        await self.db.execute(
            """INSERT INTO voice_prefs(user_id, mode, ts) VALUES (?,?,?)
            ON CONFLICT(user_id) DO UPDATE SET mode=excluded.mode, ts=excluded.ts""",
            (int(user_id), "text" if mode == "text" else "voice", int(time.time())),
        )
        await self.db.commit()

    async def voice_pref(self, user_id: int) -> str:
        """The stored preference, '' when none."""
        rows = await self.db.execute_fetchall(
            "SELECT mode FROM voice_prefs WHERE user_id=?", (int(user_id),)
        )
        return str(rows[0][0]) if rows else ""

    async def private_contacts(self, limit: int = 200) -> list[dict[str, Any]]:
        rows = await self.db.execute_fetchall(
            "SELECT * FROM private_contacts ORDER BY added_ts DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [dict(row) for row in rows]

    async def add_private_message(
        self, user_id: int, is_bot: bool, content: str, ts: int | None = None
    ) -> None:
        await self.db.execute(
            "INSERT INTO private_messages(user_id,is_bot,content,ts) VALUES (?,?,?,?)",
            (
                int(user_id),
                1 if is_bot else 0,
                str(content)[:1000],
                int(ts or time.time()),
            ),
        )
        await self.db.commit()

    async def private_history(self, user_id: int, limit: int = 20) -> list[dict]:
        rows = await self.db.execute_fetchall(
            "SELECT is_bot,content,ts FROM private_messages WHERE user_id=? "
            "ORDER BY ts DESC,id DESC LIMIT ?",
            (int(user_id), max(1, int(limit))),
        )
        return [dict(row) for row in reversed(rows)]

    async def private_conversation_messages(
        self, user_id: int, limit: int = 100
    ) -> list[dict[str, Any]]:
        rows = await self.db.execute_fetchall(
            "SELECT id,user_id,is_bot,content,ts FROM private_messages "
            "WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (int(user_id), max(1, min(300, int(limit)))),
        )
        return [dict(row) for row in reversed(rows)]

    async def private_mode(self, user_id: int) -> str:
        """Per-contact private reply mode: normal / strict / silent."""
        rows = await self.db.execute_fetchall(
            "SELECT mode FROM private_modes WHERE user_id=?", (int(user_id),)
        )
        mode = str(rows[0]["mode"]) if rows else "normal"
        return mode if mode in ("normal", "strict", "silent") else "normal"

    async def set_private_mode(self, user_id: int, mode: str) -> None:
        value = str(mode or "").strip().lower()
        if value not in ("normal", "strict", "silent"):
            raise ValueError("mode must be normal, strict or silent")
        if value == "normal":
            await self.db.execute(
                "DELETE FROM private_modes WHERE user_id=?", (int(user_id),)
            )
        else:
            await self.db.execute(
                """INSERT INTO private_modes(user_id,mode,ts) VALUES (?,?,?)
                ON CONFLICT(user_id) DO UPDATE SET
                mode=excluded.mode, ts=excluded.ts""",
                (int(user_id), value, int(time.time())),
            )
        await self.db.commit()

    async def private_conversations(self, limit: int = 200) -> list[dict[str, Any]]:
        """One row per known private peer: contact/blacklist/message history."""
        contacts = {
            int(row["user_id"]): row for row in await self.private_contacts(limit)
        }
        blacklist = {
            int(row["user_id"]): row for row in await self.private_blacklist(limit)
        }
        mode_rows = await self.db.execute_fetchall(
            "SELECT user_id, mode FROM private_modes"
        )
        modes = {
            int(row["user_id"]): str(row["mode"]) for row in mode_rows
        }
        stats_rows = await self.db.execute_fetchall(
            "SELECT user_id, COUNT(*) AS c, MAX(ts) AS last_ts, MAX(id) AS last_id "
            "FROM private_messages GROUP BY user_id"
        )
        stats = {int(row["user_id"]): row for row in stats_rows}
        last_messages: dict[int, dict[str, Any]] = {}
        last_ids = [int(row["last_id"]) for row in stats.values() if row["last_id"]]
        if last_ids:
            marks = ",".join("?" for _ in last_ids)
            rows = await self.db.execute_fetchall(
                f"SELECT id,user_id,is_bot,content,ts FROM private_messages "
                f"WHERE id IN ({marks})",
                last_ids,
            )
            for row in rows:
                last_messages[int(row["user_id"])] = dict(row)
        result: list[dict[str, Any]] = []
        for uid in set(contacts) | set(blacklist) | set(stats) | set(modes):
            contact = contacts.get(uid)
            blocked = blacklist.get(uid)
            stat = stats.get(uid)
            last = last_messages.get(uid) or {}
            nickname = (
                (contact["nickname"] if contact else "")
                or (blocked["nickname"] if blocked else "")
                or ""
            )
            remark = (
                (contact["remark"] if contact else "")
                or (blocked["reason"] if blocked else "")
                or ""
            )
            result.append(
                {
                    "user_id": uid,
                    "nickname": nickname,
                    "remark": remark,
                    "source": (
                        (contact["source"] if contact else "")
                        or (blocked["source"] if blocked else "")
                        or ""
                    ),
                    "allowed": contact is not None,
                    "blocked": blocked is not None,
                    "blocked_reason": blocked["reason"] if blocked else "",
                    "mode": modes.get(uid, "normal"),
                    "messages": int(stat["c"]) if stat else 0,
                    "last_ts": int(
                        (stat["last_ts"] if stat else 0)
                        or (contact["added_ts"] if contact else 0)
                        or (blocked["ts"] if blocked else 0)
                        or 0
                    ),
                    "last_content": str(last.get("content") or ""),
                    "last_is_bot": bool(last.get("is_bot")) if last else False,
                    "added_ts": int(
                        (contact["added_ts"] if contact else 0)
                        or (blocked["ts"] if blocked else 0)
                        or 0
                    ),
                }
            )
        result.sort(key=lambda item: (-item["last_ts"], item["user_id"]))
        result = result[: max(1, int(limit))]
        if result:
            ids = [int(item["user_id"]) for item in result]
            marks = ",".join("?" for _ in ids)
            name_rows = await self.db.execute_fetchall(
                f"SELECT user_id, nickname FROM profiles WHERE user_id IN ({marks})",
                ids,
            )
            profile_names = {
                int(row["user_id"]): str(row["nickname"] or "")
                for row in name_rows
            }
            for item in result:
                if not item.get("nickname"):
                    item["nickname"] = profile_names.get(int(item["user_id"]), "")
        return result

    async def delete_user_data(self, group_id: int, user_id: int) -> None:
        # Remove global derivatives as well as the local raw history. A later
        # re-opt-in must not resurrect the former graph or semantic cache.
        await self.db.execute(
            "DELETE FROM memory_vectors WHERE doc_id IN (SELECT id FROM messages WHERE user_id=?)",
            (user_id,),
        )
        for table in (
            "episodes",
            "followup_offers",
            "memory_impressions",
            "user_entities",
            "entity_mentions",
        ):
            await self.db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
        for table in ("edges", "edge_events"):
            await self.db.execute(
                f"DELETE FROM {table} WHERE src_user=? OR dst_user=?",
                (user_id, user_id),
            )
        await self.db.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES (?,?)",
            (f"forgotten_before:{user_id}", str(int(time.time()))),
        )
        for table in ("private_messages", "private_contacts", "private_blacklist"):
            await self.db.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
        tables = await self.db.execute_fetchall(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='management_receipts'"
        )
        if tables:
            await self.db.execute(
                "DELETE FROM management_receipts WHERE requester=? OR json_extract(action,'$.qq')=?",
                (user_id, user_id),
            )
        await self.db.execute("UPDATE memory_vector_epoch SET epoch=epoch+1 WHERE id=1")
        # Purge every derived memory structure for this person: a forget-me
        # must erase conclusions, not merely lower their weight.
        memory_ids_sql = (
            "SELECT id FROM person_memories WHERE user_id=?"
        )
        await self.db.execute(
            f"DELETE FROM memory_links WHERE from_id IN ({memory_ids_sql}) OR to_id IN ({memory_ids_sql})",
            (user_id, user_id),
        )
        await self.db.execute(
            f"DELETE FROM memory_evidence WHERE memory_id IN ({memory_ids_sql})",
            (user_id,),
        )
        await self.db.execute(
            "DELETE FROM person_memories WHERE user_id=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM thread_events WHERE thread_id IN "
            "(SELECT id FROM memory_threads WHERE subject_qq=?)",
            (user_id,),
        )
        await self.db.execute(
            "DELETE FROM memory_threads WHERE subject_qq=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM memory_review_queue WHERE subject_qq=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM memory_reviews WHERE subject_qq=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM shared_experiences WHERE qq=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM bot_commitments WHERE qq=?", (user_id,)
        )
        await self.db.execute(
            "DELETE FROM profile_facets WHERE user_id=?", (user_id,)
        )
        await self.db.execute(
            """DELETE FROM memory_scenes WHERE EXISTS (
                   SELECT 1 FROM json_each(memory_scenes.participants)
                   WHERE CAST(value AS INTEGER)=?
               )""",
            (user_id,),
        )
        await self.db.execute(
            "DELETE FROM messages WHERE group_id = ? AND user_id = ?",
            (group_id, user_id),
        )
        # The profile is the user's global memory ("one brain"), so a
        # forget-me in any group forgets them everywhere.
        await self.db.execute(
            "DELETE FROM profiles WHERE user_id = ?",
            (user_id,),
        )
        await self.db.execute(
            "INSERT OR IGNORE INTO optouts(group_id, user_id, created_at) VALUES (?, ?, ?)",
            (group_id, user_id, int(time.time())),
        )
        await self.db.commit()

    # ---------- stickers ----------

    async def list_stickers(self) -> list[StickerRow]:
        rows = await self.db.execute_fetchall("SELECT * FROM stickers ORDER BY id")
        return [self._to_sticker(row) for row in rows]

    async def get_sticker(self, sticker_id: int) -> StickerRow | None:
        rows = await self.db.execute_fetchall(
            "SELECT * FROM stickers WHERE id = ? LIMIT 1", (sticker_id,)
        )
        return self._to_sticker(rows[0]) if rows else None

    async def add_sticker(
        self,
        *,
        sticker_id: int,
        filename: str,
        name: str,
        tags: list[str],
        triggers: list[str],
        content_type: str,
        size: int,
        source_user: int,
    ) -> StickerRow:
        await self.db.execute(
            """
            INSERT INTO stickers
                (id, filename, name, tags, triggers, content_type, size,
                 source_user, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(sticker_id),
                filename,
                name[:40],
                json.dumps(tags, ensure_ascii=False),
                json.dumps(triggers, ensure_ascii=False),
                content_type,
                int(size),
                int(source_user),
                int(time.time()),
            ),
        )
        await self.db.commit()
        row = await self.get_sticker(sticker_id)
        assert row is not None
        return row

    async def delete_sticker(self, sticker_id: int) -> StickerRow | None:
        row = await self.get_sticker(sticker_id)
        if row is None:
            return None
        await self.db.execute("DELETE FROM stickers WHERE id = ?", (sticker_id,))
        await self.db.commit()
        return row

    async def delete_all_stickers(self) -> list[StickerRow]:
        rows = await self.list_stickers()
        if rows:
            await self.db.execute("DELETE FROM stickers")
            await self.db.commit()
        return rows

    async def mark_sticker_used(self, sticker_id: int, ts: int) -> None:
        await self.db.execute(
            """
            UPDATE stickers
            SET use_count = use_count + 1, last_used_ts = ?
            WHERE id = ?
            """,
            (int(ts), int(sticker_id)),
        )
        await self.db.commit()

    # ---------- maintenance ----------

    async def cleanup_before(self, ts: int) -> int:
        cur = await self.db.execute("DELETE FROM messages WHERE ts < ?", (int(ts),))
        await self.db.commit()
        return int(cur.rowcount or 0)

    async def stats(self) -> dict[str, Any]:
        messages = await self.db.execute_fetchall("SELECT COUNT(*) AS c FROM messages")
        profiles = await self.db.execute_fetchall("SELECT COUNT(*) AS c FROM profiles")
        notes = await self.db.execute_fetchall("SELECT COUNT(*) AS c FROM group_notes")
        optouts = await self.db.execute_fetchall("SELECT COUNT(*) AS c FROM optouts")
        stickers = await self.db.execute_fetchall("SELECT COUNT(*) AS c FROM stickers")
        last = await self.db.execute_fetchall("SELECT MAX(ts) AS ts FROM messages")
        return {
            "messages": int(messages[0]["c"]),
            "profiles": int(profiles[0]["c"]),
            "group_notes": int(notes[0]["c"]),
            "optouts": int(optouts[0]["c"]),
            "stickers": int(stickers[0]["c"]),
            "last_message_ts": int(last[0]["ts"] or 0),
        }

    async def group_message_stats(self) -> dict[int, dict[str, int]]:
        rows = await self.db.execute_fetchall(
            "SELECT group_id, COUNT(*) AS c, MAX(ts) AS last_ts "
            "FROM messages GROUP BY group_id"
        )
        return {
            int(row["group_id"]): {
                "messages": int(row["c"]),
                "last_ts": int(row["last_ts"] or 0),
            }
            for row in rows
        }

    async def add_prank_event(
        self, group_id: int, actor_id: int, target_id: int, day: str, ts: int
    ) -> None:
        await self.db.execute(
            "INSERT INTO prank_events(group_id,actor_id,target_id,day,ts) "
            "VALUES (?,?,?,?,?)",
            (int(group_id), int(actor_id), int(target_id), str(day), int(ts)),
        )
        await self.db.commit()

    async def prank_target_stats(
        self, group_id: int, target_id: int, day: str
    ) -> dict[str, int]:
        rows = await self.db.execute_fetchall(
            """SELECT
                   SUM(CASE WHEN day=? THEN 1 ELSE 0 END) AS today,
                   COUNT(*) AS total
               FROM prank_events WHERE group_id=? AND target_id=?""",
            (str(day), int(group_id), int(target_id)),
        )
        row = rows[0] if rows else None
        return {
            "today": int(row["today"] or 0) if row else 0,
            "total": int(row["total"] or 0) if row else 0,
        }

    async def prank_actor_stats(
        self, group_id: int, actor_id: int, day: str
    ) -> dict[str, int]:
        rows = await self.db.execute_fetchall(
            """SELECT
                   SUM(CASE WHEN day=? THEN 1 ELSE 0 END) AS today,
                   COUNT(*) AS total
               FROM prank_events WHERE group_id=? AND actor_id=?""",
            (str(day), int(group_id), int(actor_id)),
        )
        row = rows[0] if rows else None
        return {
            "today": int(row["today"] or 0) if row else 0,
            "total": int(row["total"] or 0) if row else 0,
        }

    async def prank_ranking(
        self, group_id: int, day: str, *, limit: int = 5
    ) -> list[tuple[int, int]]:
        rows = await self.db.execute_fetchall(
            """SELECT target_id, COUNT(*) AS c FROM prank_events
               WHERE group_id=? AND day=?
               GROUP BY target_id ORDER BY c DESC, target_id ASC LIMIT ?""",
            (int(group_id), str(day), max(1, int(limit))),
        )
        return [(int(r["target_id"]), int(r["c"])) for r in rows]

    async def record_group_llm_usage(
        self,
        group_id: int,
        day: str,
        *,
        requests: int = 0,
        failed: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Accumulate one model call (or failed attempt) into a group's daily
        bucket.  Usage survives restarts and is aggregated per local date."""
        gid = int(group_id or 0)
        if gid <= 0:
            return
        await self.db.execute(
            """
            INSERT INTO group_llm_usage
                (group_id, day, requests, failed, prompt_tokens,
                 completion_tokens, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(group_id, day) DO UPDATE SET
                requests = requests + excluded.requests,
                failed = failed + excluded.failed,
                prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                completion_tokens = completion_tokens + excluded.completion_tokens,
                updated_at = excluded.updated_at
            """,
            (
                gid,
                str(day),
                max(0, int(requests or 0)),
                max(0, int(failed or 0)),
                max(0, int(prompt_tokens or 0)),
                max(0, int(completion_tokens or 0)),
                int(time.time()),
            ),
        )
        await self.db.commit()

    async def group_llm_usage(self, today: str) -> dict[int, dict[str, int]]:
        """Per-group token/call totals plus today's slice for the app."""
        rows = await self.db.execute_fetchall(
            """
            SELECT group_id,
                SUM(requests) AS requests_total,
                SUM(failed) AS failed_total,
                SUM(prompt_tokens) AS prompt_tokens_total,
                SUM(completion_tokens) AS completion_tokens_total,
                SUM(CASE WHEN day=? THEN requests ELSE 0 END) AS requests_today,
                SUM(CASE WHEN day=? THEN failed ELSE 0 END) AS failed_today,
                SUM(CASE WHEN day=? THEN prompt_tokens ELSE 0 END) AS prompt_tokens_today,
                SUM(CASE WHEN day=? THEN completion_tokens ELSE 0 END) AS completion_tokens_today
            FROM group_llm_usage
            GROUP BY group_id
            """,
            (str(today), str(today), str(today), str(today)),
        )
        return {
            int(row["group_id"]): {
                "requests_today": int(row["requests_today"] or 0),
                "failed_today": int(row["failed_today"] or 0),
                "prompt_tokens_today": int(row["prompt_tokens_today"] or 0),
                "completion_tokens_today": int(row["completion_tokens_today"] or 0),
                "requests_total": int(row["requests_total"] or 0),
                "failed_total": int(row["failed_total"] or 0),
                "prompt_tokens_total": int(row["prompt_tokens_total"] or 0),
                "completion_tokens_total": int(row["completion_tokens_total"] or 0),
            }
            for row in rows
        }

    async def group_messages(
        self, group_id: int | None = None, limit: int = 80
    ) -> list[dict[str, Any]]:
        """Latest stored messages, newest last; optionally one group only."""
        count = max(1, min(200, int(limit)))
        if group_id:
            rows = await self.db.execute_fetchall(
                "SELECT id,message_id,group_id,user_id,nickname,content,ts,is_bot "
                "FROM messages WHERE group_id=? ORDER BY id DESC LIMIT ?",
                (int(group_id), count),
            )
        else:
            rows = await self.db.execute_fetchall(
                "SELECT id,message_id,group_id,user_id,nickname,content,ts,is_bot "
                "FROM messages ORDER BY id DESC LIMIT ?",
                (count,),
            )
        return [dict(row) for row in reversed(rows)]

    # ---------- memory archive / display ----------

    async def memory_overview_data(self) -> dict[str, Any]:
        human_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS c, MAX(ts) AS last_ts FROM messages WHERE is_bot=0"
        )
        human_total = int(human_rows[0]["c"] if human_rows else 0)
        last_message_ts = int(human_rows[0]["last_ts"] or 0) if human_rows else 0
        profile_rows = await self.db.execute_fetchall(
            "SELECT facts, updated_at, last_extracted_ts FROM profiles"
        )
        last_profile_update = 0
        last_extracted = 0
        for row in profile_rows:
            last_profile_update = max(
                last_profile_update, int(row["updated_at"] or 0)
            )
            last_extracted = max(
                last_extracted, int(row["last_extracted_ts"] or 0)
            )
        new_mem_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM person_memories WHERE status='active'"
        )
        new_scene_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM memory_scenes"
        )
        new_facts = int(new_mem_rows[0]["c"] if new_mem_rows else 0)
        new_scenes = int(new_scene_rows[0]["c"] if new_scene_rows else 0)
        if new_facts or new_scenes:
            facts_count = new_facts
            episode_count = new_scenes
            counted_profiles = len(
                await self.db.execute_fetchall(
                    """SELECT DISTINCT user_id FROM person_memories
                       WHERE status='active' UNION
                       SELECT DISTINCT user_id FROM profiles p
                       WHERE EXISTS (SELECT 1 FROM person_memories m WHERE m.user_id=p.user_id)"""
                )
            )
            progress_rows = await self.db.execute_fetchall(
                """
                SELECT m.group_id AS group_id,
                       COUNT(*) AS total,
                       MAX(m.ts) AS last_ts,
                       SUM(CASE WHEN p.message_id IS NULL THEN 1 ELSE 0 END) AS pending
                FROM messages m
                LEFT JOIN memory_processed p
                  ON p.group_id = m.group_id AND p.message_id = m.id
                WHERE m.is_bot = 0
                GROUP BY m.group_id
                """
            )
        else:
            facts_count = 0
            for row in profile_rows:
                try:
                    facts = json.loads(row["facts"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    facts = []
                if isinstance(facts, list):
                    facts_count += len(facts)
            episode_rows = await self.db.execute_fetchall(
                "SELECT COUNT(*) AS c FROM episodes WHERE superseded=0"
            )
            episode_count = int(episode_rows[0]["c"] if episode_rows else 0)
            counted_profiles = len(profile_rows)
            progress_rows = await self.db.execute_fetchall(
                """
                SELECT m.group_id AS group_id,
                       COUNT(*) AS total,
                       MAX(m.ts) AS last_ts,
                       SUM(CASE WHEN m.ts > COALESCE(
                           json_extract(p.watermarks, '$."' || m.group_id || '"'), 0
                       ) THEN 1 ELSE 0 END) AS pending
                FROM messages m
                LEFT JOIN profiles p ON p.user_id = m.user_id
                WHERE m.is_bot = 0
                GROUP BY m.group_id
                """
            )
        note_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM group_notes"
        )
        private_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM private_messages"
        )
        groups = [
            {
                "group_id": int(row["group_id"]),
                "total": int(row["total"] or 0),
                "pending": int(row["pending"] or 0),
                "last_ts": int(row["last_ts"] or 0),
            }
            for row in progress_rows
        ]
        return {
            "messages": human_total,
            "last_message_ts": last_message_ts,
            "profiles": counted_profiles,
            "facts": facts_count,
            "episodes": episode_count,
            "scenes": new_scenes,
            "group_notes": int(note_rows[0]["c"] if note_rows else 0),
            "private_messages": int(private_rows[0]["c"] if private_rows else 0),
            "last_profile_update_ts": last_profile_update,
            "last_extracted_ts": last_extracted,
            "groups": groups,
        }

    async def memory_profile_list(
        self, query: str = "", limit: int = 80
    ) -> list[dict[str, Any]]:
        profiles = await self.all_profiles()
        updated_rows = await self.db.execute_fetchall(
            "SELECT user_id, updated_at FROM profiles"
        )
        updated = {int(r["user_id"]): int(r["updated_at"] or 0) for r in updated_rows}
        needle = str(query or "").strip().casefold()
        result: list[dict[str, Any]] = []
        for profile in profiles:
            if needle:
                haystack = " ".join(
                    [
                        profile.nickname,
                        *profile.aliases,
                        profile.summary,
                        *[
                            f"{fact.get('key', '')} {fact.get('value', '')}"
                            for fact in profile.facts
                            if isinstance(fact, dict)
                        ],
                    ]
                ).casefold()
                if needle not in haystack:
                    continue
            result.append(
                {
                    "user_id": profile.user_id,
                    "nickname": profile.nickname,
                    "aliases": profile.aliases[:8],
                    "summary": profile.summary,
                    "facts_count": len(profile.facts),
                    "group_ids": profile.group_ids,
                    "last_extracted_ts": profile.last_extracted_ts,
                    "updated_at": updated.get(profile.user_id, 0),
                }
            )
            if len(result) >= max(1, min(200, int(limit))):
                break
        return result

    async def memory_profile_detail(self, user_id: int) -> dict[str, Any] | None:
        profile = await self.get_profile(user_id)
        if profile is None:
            return None
        rows = await self.db.execute_fetchall(
            "SELECT updated_at FROM profiles WHERE user_id=?", (int(user_id),)
        )
        updated_at = int(rows[0]["updated_at"] or 0) if rows else 0
        human_rows = await self.db.execute_fetchall(
            """SELECT * FROM person_memories WHERE user_id=?
               ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END,
                        last_seen_ts DESC, id DESC""",
            (int(user_id),),
        )
        if human_rows:
            facts: list[dict[str, Any]] = []
            for r in human_rows:
                try:
                    evidence = json.loads(r["evidence"] or "[]")
                except (TypeError, ValueError):
                    evidence = []
                if not isinstance(evidence, list):
                    evidence = []
                first = evidence[0] if evidence and isinstance(evidence[0], dict) else {}
                facts.append(
                    {
                        "key": str(r["key_label"] or r["kind"] or "记忆"),
                        "value": str(r["statement"] or ""),
                        "kind": str(r["kind"] or ""),
                        "scope": str(r["scope"] or "global"),
                        "status": str(r["status"] or "active"),
                        "source_type": str(r["source_type"] or "self_stated"),
                        "evidence": evidence,
                        "evidence_count": int(r["evidence_count"] or len(evidence)),
                        "mention_count": int(r["mention_count"] or 1),
                        "first_seen_ts": int(r["first_seen_ts"] or 0),
                        "last_seen_ts": int(r["last_seen_ts"] or 0),
                        "source_ts": first.get("ts") or int(r["last_seen_ts"] or 0),
                        "group_id": first.get("group_id"),
                        "supersedes_id": int(r["supersedes_id"] or 0),
                        "visibility": str(r["visibility"] or "global"),
                        "origin_group_id": int(r["origin_group_id"] or 0),
                        "modality": str(r["modality"] or "asserted"),
                        "polarity": str(r["polarity"] or "neutral"),
                        "valid_from": int(r["valid_from"] or 0),
                        "valid_to": int(r["valid_to"] or 0),
                        "decay_class": str(r["decay_class"] or "stable"),
                        "salience": float(r["salience"] or 0.5),
                        "revision": int(r["revision"] or 1),
                        "last_confirmed_at": int(r["last_confirmed_at"] or 0),
                        "last_accessed_at": int(r["last_accessed_at"] or 0),
                    }
                )
            scene_rows = await self.db.execute_fetchall(
                """SELECT id,group_id,started_ts,ended_ts,topic,summary,importance
                   FROM memory_scenes
                   WHERE EXISTS (
                       SELECT 1 FROM json_each(memory_scenes.participants)
                       WHERE CAST(value AS INTEGER)=?
                   )
                   ORDER BY started_ts DESC, id DESC LIMIT 12""",
                (int(user_id),),
            )
            try:
                facet_rows = await self.db.execute_fetchall(
                    """SELECT facet,summary,evidence_ids,updated_at FROM profile_facets
                       WHERE user_id=? ORDER BY facet""",
                    (int(user_id),),
                )
            except Exception:  # noqa: BLE001
                facet_rows = []
            try:
                thread_rows = await self.db.execute_fetchall(
                    """SELECT id,group_id,topic,goal,status,last_event_at
                       FROM memory_threads WHERE subject_qq=?
                       ORDER BY last_event_at DESC, id DESC LIMIT 10""",
                    (int(user_id),),
                )
            except Exception:  # noqa: BLE001
                thread_rows = []
            return {
                "user_id": profile.user_id,
                "nickname": profile.nickname,
                "aliases": profile.aliases,
                "summary": profile.summary,
                "facts": facts,
                "scenes": [dict(r) for r in scene_rows],
                "facets": [dict(r) for r in facet_rows],
                "threads": [dict(r) for r in thread_rows],
                "group_ids": profile.group_ids,
                "watermarks": {str(k): int(v) for k, v in profile.watermarks.items()},
                "last_extracted_ts": profile.last_extracted_ts,
                "updated_at": updated_at,
            }
        facts = []
        for fact in profile.facts:
            if not isinstance(fact, dict):
                continue
            facts.append(
                {
                    "key": str(fact.get("key") or ""),
                    "value": str(fact.get("value") or ""),
                    "confidence": fact.get("confidence"),
                    "source_ts": fact.get("source_ts"),
                    "group_id": fact.get("group_id"),
                }
            )
        return {
            "user_id": profile.user_id,
            "nickname": profile.nickname,
            "aliases": profile.aliases,
            "summary": profile.summary,
            "facts": facts,
            "group_ids": profile.group_ids,
            "watermarks": {str(k): int(v) for k, v in profile.watermarks.items()},
            "last_extracted_ts": profile.last_extracted_ts,
            "updated_at": updated_at,
        }

    async def memory_notes(self, limit: int = 60) -> list[dict[str, Any]]:
        rows = await self.db.execute_fetchall(
            "SELECT id,group_id,date,summary,created_at FROM group_notes "
            "ORDER BY date DESC, id DESC LIMIT ?",
            (max(1, min(200, int(limit))),),
        )
        return [dict(row) for row in rows]

    async def memory_episodes(self, limit: int = 60) -> list[dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        scenes = await self.db.execute_fetchall(
            """SELECT id,group_id,started_ts,ended_ts,topic,summary,
                      participants,importance
               FROM memory_scenes WHERE summary<>''
               ORDER BY started_ts DESC, id DESC LIMIT ?""",
            (limit,),
        )
        if scenes:
            out: list[dict[str, Any]] = []
            for r in scenes:
                try:
                    participants = json.loads(r["participants"] or "[]")
                except (TypeError, ValueError):
                    participants = []
                out.append(
                    {
                        "id": int(r["id"]),
                        "group_id": int(r["group_id"]),
                        "user_id": 0,
                        "ts": int(r["started_ts"] or 0),
                        "ended_ts": int(r["ended_ts"] or 0),
                        "kind": "scene",
                        "text": str(r["summary"] or ""),
                        "topic": str(r["topic"] or ""),
                        "nickname": "群聊场景",
                        "participants": participants,
                        "importance": int(r["importance"] or 3),
                    }
                )
            return out
        rows = await self.db.execute_fetchall(
            """
            SELECT e.id,e.group_id,e.user_id,e.ts,e.kind,e.text,e.topic,
                   COALESCE(p.nickname,'') AS nickname
            FROM episodes e LEFT JOIN profiles p ON p.user_id=e.user_id
            WHERE e.superseded=0
            ORDER BY e.ts DESC, e.id DESC LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in rows]

    async def meta_get(self, key: str) -> str | None:
        rows = await self.db.execute_fetchall(
            "SELECT value FROM meta WHERE key = ? LIMIT 1", (key,)
        )
        return str(rows[0]["value"]) if rows else None

    async def meta_set(self, key: str, value: str) -> None:
        await self.db.execute(
            """
            INSERT INTO meta(key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
        await self.db.commit()

    async def add_join_request(
        self,
        group_id: int,
        seq: int,
        user_id: int,
        *,
        flag: str = "",
        nickname: str = "",
        comment: str = "",
        invitor_id: int = 0,
        doubt: bool | None = None,
        ts: int | None = None,
    ) -> None:
        """Keep a join request as pending. The same request arriving twice
        (QQ's event, then QQ's own list) only fills in what was missing."""
        await self.db.execute(
            """
            INSERT INTO join_requests
                (group_id, seq, user_id, flag, nickname, comment, invitor_id, doubt, ts)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(group_id, seq) DO UPDATE SET
                flag = CASE WHEN excluded.flag <> ''
                            THEN excluded.flag ELSE join_requests.flag END,
                nickname = CASE WHEN excluded.nickname <> ''
                                THEN excluded.nickname ELSE join_requests.nickname END,
                comment = CASE WHEN excluded.comment <> ''
                               THEN excluded.comment ELSE join_requests.comment END,
                invitor_id = CASE WHEN excluded.invitor_id <> 0
                                  THEN excluded.invitor_id ELSE join_requests.invitor_id END,
                doubt = COALESCE(excluded.doubt, join_requests.doubt)
            """,
            (
                int(group_id),
                int(seq),
                int(user_id),
                str(flag or ""),
                str(nickname or "")[:60],
                str(comment or "")[:200],
                int(invitor_id or 0),
                None if doubt is None else int(bool(doubt)),
                int(ts or time.time()),
            ),
        )
        await self.db.commit()

    @staticmethod
    def _join_request(row: aiosqlite.Row) -> dict[str, Any]:
        seq = int(row["seq"])
        return {
            "seq": seq,
            "user_id": int(row["user_id"]),
            # The full flag from QQ's event; else QQ's own number for the
            # request, which set_group_add_request resolves just the same.
            "flag": str(row["flag"]) or str(seq),
            "nickname": str(row["nickname"]),
            "comment": str(row["comment"]),
            "invitor_id": int(row["invitor_id"]),
            # None (QQ's list does not say), True or False.
            "doubt": None if row["doubt"] is None else bool(row["doubt"]),
            "ts": int(row["ts"]),
        }

    async def pending_join_request(
        self, group_id: int, user_id: int
    ) -> dict[str, Any] | None:
        """The newest join request of this person still waiting, or None."""
        rows = await self.db.execute_fetchall(
            """
            SELECT seq, user_id, flag, nickname, comment, invitor_id, doubt, ts
            FROM join_requests
            WHERE group_id=? AND user_id=? AND status='pending'
            ORDER BY ts DESC, id DESC LIMIT 1
            """,
            (int(group_id), int(user_id)),
        )
        return self._join_request(rows[0]) if rows else None

    async def pending_join_requests(self, group_id: int) -> list[dict[str, Any]]:
        """Everyone still waiting at this group's door, newest first."""
        rows = await self.db.execute_fetchall(
            """
            SELECT seq, user_id, flag, nickname, comment, invitor_id, doubt, ts
            FROM join_requests
            WHERE group_id=? AND status='pending'
            ORDER BY ts DESC, id DESC
            """,
            (int(group_id),),
        )
        latest: dict[int, dict[str, Any]] = {}
        for row in rows:
            latest.setdefault(int(row["user_id"]), self._join_request(row))
        return list(latest.values())

    async def pending_join_seqs(
        self, group_id: int | None = None
    ) -> list[tuple[int, int, int]]:
        """(group_id, seq, ts) of every request still kept as waiting."""
        query = "SELECT group_id, seq, ts FROM join_requests WHERE status='pending'"
        values: tuple[int, ...] = ()
        if group_id is not None:
            query += " AND group_id=?"
            values = (int(group_id),)
        rows = await self.db.execute_fetchall(query, values)
        return [(int(r["group_id"]), int(r["seq"]), int(r["ts"])) for r in rows]

    async def resolve_join_request(
        self, group_id: int, user_id: int, status: str
    ) -> None:
        """Mark this person's waiting requests here as settled, one way or
        another: approved, rejected, gone (handled elsewhere) or ignored."""
        await self.db.execute(
            """
            UPDATE join_requests SET status=?
            WHERE group_id=? AND user_id=? AND status='pending'
            """,
            (str(status)[:12], int(group_id), int(user_id)),
        )
        await self.db.commit()

    async def resolve_join_seq(self, group_id: int, seq: int, status: str) -> None:
        """Mark one kept request as settled."""
        await self.db.execute(
            "UPDATE join_requests SET status=? WHERE group_id=? AND seq=? AND status='pending'",
            (str(status)[:12], int(group_id), int(seq)),
        )
        await self.db.commit()

    async def count_messages_elsewhere(self, group_id: int, user_id: int) -> int:
        """How many messages of this person she has from the other groups."""
        rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) AS n FROM messages WHERE user_id=? AND group_id<>? AND is_bot=0",
            (int(user_id), int(group_id)),
        )
        return int(rows[0]["n"]) if rows else 0

    @staticmethod
    def _to_message(row: aiosqlite.Row) -> MessageRow:
        return MessageRow(
            id=int(row["id"]),
            message_id=int(row["message_id"])
            if row["message_id"] is not None
            else None,
            group_id=int(row["group_id"]),
            user_id=int(row["user_id"]),
            nickname=str(row["nickname"]),
            content=str(row["content"]),
            ts=int(row["ts"]),
            is_bot=bool(row["is_bot"]),
        )

    @staticmethod
    def _to_sticker(row: aiosqlite.Row) -> StickerRow:
        def _list(value: Any) -> list[str]:
            try:
                items = json.loads(value or "[]")
            except (TypeError, json.JSONDecodeError):
                items = []
            if not isinstance(items, list):
                return []
            return [str(item).strip() for item in items if str(item).strip()]

        return StickerRow(
            id=int(row["id"]),
            filename=str(row["filename"]),
            name=str(row["name"] or ""),
            tags=_list(row["tags"]),
            triggers=_list(row["triggers"]),
            content_type=str(row["content_type"] or ""),
            size=int(row["size"] or 0),
            source_user=int(row["source_user"] or 0),
            use_count=int(row["use_count"] or 0),
            created_at=int(row["created_at"] or 0),
            last_used_ts=int(row["last_used_ts"] or 0),
        )
