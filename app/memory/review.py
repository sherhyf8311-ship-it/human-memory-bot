"""Strong-model asynchronous review of memory conflicts and corrections.

The live extraction pipeline stays cheap and deterministic; ambiguous claims
are queued here and reviewed by a stronger model. Patches are validated and
applied narrowly (never overwriting unrelated rows).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

from ..llm.usage import group_llm_scope
from ..prompts import build_memory_review_prompt
from .episodes import safe_memory
from .identity import get_identity_index
from .parse import sanitize_summary
from .policy import (
    VISIBILITIES,
    effective_salience,
    memory_expired,
)

_REVIEW_LOCK = asyncio.Lock()

log = logging.getLogger(__name__)
FACETS = (
    "stable_facts",
    "long_term_interests",
    "recent_goals",
    "important_experiences",
    "interaction_prefs",
)
STATUSES = ("active", "uncertain", "superseded")
THREAD_STATUSES = ("open", "done", "failed", "cancelled", "stalled")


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
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _int_ids(raw: Any) -> list[int]:
    out: list[int] = []
    if isinstance(raw, list):
        for item in raw:
            try:
                value = int(item)
            except (TypeError, ValueError):
                continue
            if value > 0 and value not in out:
                out.append(value)
    return out[:40]


async def enqueue_review(
    store: Any,
    *,
    subject_qq: int,
    reason: str,
    priority: int = 5,
    group_id: int = 0,
    thread_id: int = 0,
) -> int:
    """Queue one review request, deduplicating pending identical requests."""
    now = int(time.time())
    rows = await store.db.execute_fetchall(
        """SELECT id FROM memory_review_queue
           WHERE subject_qq=? AND reason=? AND status='pending'
             AND COALESCE(group_id,0)=? AND COALESCE(thread_id,0)=?
           LIMIT 1""",
        (int(subject_qq), str(reason or ""), int(group_id or 0), int(thread_id or 0)),
    )
    if rows:
        await store.db.execute(
            "UPDATE memory_review_queue SET priority=MIN(priority,?), updated_at=? WHERE id=?",
            (int(priority), now, int(rows[0]["id"])),
        )
        return int(rows[0]["id"])
    cur = await store.db.execute(
        """INSERT INTO memory_review_queue
           (subject_qq,thread_id,group_id,reason,priority,input_revision,
            status,created_at,updated_at)
           VALUES (?,?,?,?,?,'','pending',?,?)""",
        (
            int(subject_qq),
            int(thread_id or 0),
            int(group_id or 0),
            str(reason or "")[:60],
            int(priority or 5),
            now,
            now,
        ),
    )
    await store.db.commit()
    return int(cur.lastrowid or 0)


async def pending_review_count(store: Any) -> int:
    try:
        rows = await store.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM memory_review_queue WHERE status='pending'"
        )
        return int(rows[0]["c"] or 0) if rows else 0
    except Exception:  # noqa: BLE001
        return 0


async def _gather_subject(store: Any, subject_qq: int) -> dict[str, Any]:
    memories = await store.db.execute_fetchall(
        """SELECT * FROM person_memories
           WHERE user_id=? AND status IN ('active','uncertain')
           ORDER BY mention_count DESC, last_seen_ts DESC, id DESC LIMIT 30""",
        (int(subject_qq),),
    )
    mem_lines: list[str] = []
    mem_ids: list[int] = []
    for r in memories:
        mem_ids.append(int(r["id"]))
        try:
            ev = json.loads(r["evidence"] or "[]")
        except (TypeError, ValueError):
            ev = []
        quotes: list[str] = []
        if isinstance(ev, list):
            for item in ev[-3:]:
                if isinstance(item, dict) and item.get("quote"):
                    quotes.append(str(item.get("quote"))[:60])
        ev_text = " / ".join(f"“{q}”" for q in quotes) or "无"
        mem_lines.append(
            f"#{int(r['id'])} [{r['status']}] kind={r['kind']} key={r['key_label']} "
            f"modality={r['modality']} visibility={r['visibility']} "
            f"statement={r['statement']} 证据={ev_text}"
        )
    threads = await store.db.execute_fetchall(
        """SELECT * FROM memory_threads WHERE subject_qq=?
           ORDER BY last_event_at DESC, id DESC LIMIT 8""",
        (int(subject_qq),),
    )
    thread_lines: list[str] = []
    for t in threads:
        events = await store.db.execute_fetchall(
            """SELECT event_type,description,occurred_at FROM thread_events
               WHERE thread_id=? ORDER BY occurred_at ASC, id ASC LIMIT 6""",
            (int(t["id"]),),
        )
        ev_text = " → ".join(
            f"{e['event_type']}:{str(e['description'])[:60]}" for e in events
        )
        thread_lines.append(
            f"#{int(t['id'])} [group {t['group_id']}] topic={t['topic']} "
            f"goal={t['goal']} status={t['status']} 事件={ev_text or '无'}"
        )
    shared = await store.db.execute_fetchall(
        """SELECT group_id,summary,happened_at FROM shared_experiences
           WHERE qq=? ORDER BY happened_at DESC LIMIT 6""",
        (int(subject_qq),),
    )
    shared_lines = [
        f"- [{s['group_id']}] {str(s['summary'])[:120]}" for s in shared
    ]
    commits = await store.db.execute_fetchall(
        """SELECT group_id,content,status FROM bot_commitments
           WHERE qq=? AND status='open' ORDER BY created_at DESC LIMIT 6""",
        (int(subject_qq),),
    )
    shared_lines += [
        f"- 约定（{c['status']}）：{str(c['content'])[:120]}" for c in commits
    ]
    profile = await store.get_profile(int(subject_qq), raw=True)
    nickname = profile.nickname if profile else f"群友{subject_qq}"
    idx = await get_identity_index(store)
    alias_labels = [
        label
        for label in idx.aliases_for(int(subject_qq))
        if label and label != nickname and not label.isdigit()
    ]
    if not alias_labels and profile is not None:
        try:
            alias_labels = [
                str(label)
                for label in json.loads(profile.aliases or "[]")
                if isinstance(label, str) and label.strip()
            ]
        except (TypeError, ValueError, AttributeError):
            alias_labels = []
    return {
        "nickname": nickname,
        "aliases": "、".join(dict.fromkeys(alias_labels))[:300],
        "memories": mem_lines,
        "memory_ids": mem_ids,
        "threads": thread_lines,
        "thread_ids": [int(t["id"]) for t in threads],
        "shared": shared_lines,
    }


async def _apply_patch(
    store: Any,
    subject_qq: int,
    patch: dict[str, Any],
    supporting: list[int],
    *,
    allowed_memory_ids: set[int] | None = None,
    allowed_thread_ids: set[int] | None = None,
) -> int:
    changed = 0
    now = int(time.time())
    visibility_rank = {"restricted": 0, "group": 1, "global": 2}
    memories = patch.get("memories")
    if isinstance(memories, list):
        supersede_count = sum(
            1
            for item in memories[:30]
            if isinstance(item, dict)
            and str(item.get("status") or "").strip().lower() == "superseded"
        )
        if supersede_count > 8:
            # A single review may not mass-invalidate one person's history.
            # Large purges usually mean the reviewer mistook aliases for
            # different people; leave the queue item failed instead of
            # destroying evidence.
            raise ValueError(
                f"review patch attempts to supersede {supersede_count} memories"
            )
        for item in memories[:30]:
            if not isinstance(item, dict):
                continue
            try:
                mid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if allowed_memory_ids is not None and mid not in allowed_memory_ids:
                continue
            rows = await store.db.execute_fetchall(
                "SELECT id,statement,status,origin_group_id,visibility FROM person_memories WHERE id=? AND user_id=?",
                (mid, int(subject_qq)),
            )
            if not rows:
                continue
            status = str(item.get("status") or "").strip().lower()
            if status not in STATUSES:
                status = str(rows[0]["status"])
            statement = str(item.get("statement") or "").strip()[:200]
            if status == "superseded":
                # Keep the original statement so the old claim stays auditable
                # (and is not replaced by reviewer commentary).
                statement = ""
            if statement and (
                not safe_memory(statement)
                or not sanitize_summary(statement)
            ):
                statement = ""
            key = str(item.get("key") or "").strip()[:30]
            if key and not safe_memory(key):
                key = ""
            kind = str(item.get("kind") or "").strip()[:10]
            visibility = str(item.get("visibility") or "").strip().lower()
            if visibility not in VISIBILITIES:
                visibility = ""
            decay = str(item.get("decay_class") or "").strip().lower()
            if decay not in ("temporary", "episode", "thread", "stable", "shared"):
                decay = ""
            sets = ["status=?", "revision=revision+1", "updated_at=?"]
            args: list[Any] = [status, now]
            if statement and statement != str(rows[0]["statement"]):
                sets += ["statement=?", "value_norm=?"]
                args += [statement, " ".join(statement.split()).casefold()[:200]]
            if key:
                sets.append("key_label=?")
                args.append(key)
            if kind:
                sets.append("kind=?")
                args.append(kind)
            if visibility:
                old_vis = str(rows[0]["visibility"] or "global").lower()
                # The reviewer may keep or narrow visibility, never widen it.
                if visibility_rank.get(visibility, 2) <= visibility_rank.get(old_vis, 2):
                    sets.append("visibility=?")
                    args.append(visibility)
                    origin = int(rows[0]["origin_group_id"] or 0)
                    if visibility == "global":
                        sets.append("allowed_groups=?")
                        args.append("[]")
                    elif origin > 0:
                        sets.append("allowed_groups=?")
                        args.append(json.dumps([origin]))
            if decay:
                sets.append("decay_class=?")
                args.append(decay)
            if status == "superseded":
                sets.append("valid_to=CASE WHEN valid_to=0 THEN ? ELSE valid_to END")
                args.append(now)
            args.append(mid)
            await store.db.execute(
                f"UPDATE person_memories SET {', '.join(sets)} WHERE id=?",
                args,
            )
            changed += 1
    threads = patch.get("threads")
    if isinstance(threads, list):
        for item in threads[:10]:
            if not isinstance(item, dict):
                continue
            try:
                tid = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            if allowed_thread_ids is not None and tid not in allowed_thread_ids:
                continue
            rows = await store.db.execute_fetchall(
                "SELECT id FROM memory_threads WHERE id=? AND subject_qq=?",
                (tid, int(subject_qq)),
            )
            if not rows:
                continue
            status = str(item.get("status") or "").strip().lower()
            sets = ["updated_at=?"]
            args: list[Any] = [now]
            if status in THREAD_STATUSES:
                sets.append("status=?")
                args.append(status)
            topic = str(item.get("topic") or "").strip()[:16]
            if topic:
                sets.append("topic=?")
                args.append(topic)
            goal = str(item.get("goal") or "").strip()[:80]
            if goal:
                sets.append("goal=?")
                args.append(goal)
            args.append(tid)
            await store.db.execute(
                f"UPDATE memory_threads SET {', '.join(sets)} WHERE id=?", args
            )
            changed += 1
    facets = patch.get("facets")
    if isinstance(facets, list):
        for item in facets[:8]:
            if not isinstance(item, dict):
                continue
            facet = str(item.get("facet") or "").strip()
            if facet not in FACETS:
                continue
            summary = sanitize_summary(str(item.get("summary") or "")[:400])
            if not summary:
                continue
            await store.db.execute(
                """INSERT INTO profile_facets
                   (user_id,facet,summary,evidence_ids,updated_at)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(user_id,facet) DO UPDATE SET
                       summary=excluded.summary,
                       evidence_ids=excluded.evidence_ids,
                       updated_at=excluded.updated_at""",
                (
                    int(subject_qq),
                    facet,
                    summary[:300],
                    json.dumps(supporting[:20]),
                    now,
                ),
            )
            changed += 1
    if changed:
        await _refresh_profile_summary(store, subject_qq)
    return changed


async def _refresh_profile_summary(store: Any, subject_qq: int) -> None:
    """Keep the shared profile.summary in sync using only global-visible,
    unexpired active memories (private group facts must not be blended in)."""
    try:
        now = int(time.time())
        rows = await store.db.execute_fetchall(
            """SELECT * FROM person_memories
               WHERE user_id=? AND status='active'
               ORDER BY mention_count DESC, last_seen_ts DESC, id DESC LIMIT 24""",
            (int(subject_qq),),
        )
        parts: list[str] = []
        for row in rows:
            fact = {
                "visibility": row["visibility"],
                "scope": row["scope"],
                "origin_group_id": row["origin_group_id"],
                "allowed_groups": row["allowed_groups"],
                "valid_to": row["valid_to"],
                "status": row["status"],
                "decay_class": row["decay_class"],
                "salience": row["salience"],
                "last_reinforced_at": row["last_reinforced_at"],
                "last_seen_ts": row["last_seen_ts"],
            }
            if str(fact.get("visibility") or "global").lower() != "global":
                continue
            if memory_expired(fact, now) or effective_salience(fact, now) < 0.05:
                continue
            stmt = str(row["statement"] or "").strip()
            if stmt and len("；".join([*parts, stmt])) <= 320 and len(parts) < 12:
                parts.append(stmt)
        if not parts:
            return
        profile = await store.get_profile(int(subject_qq), raw=True)
        if profile is None:
            return
        name = profile.nickname or f"群友{subject_qq}"
        await store.touch_human_profile(
            user_id=int(subject_qq),
            group_id=0,
            nickname=name,
            summary=(f"{name}：" + "；".join(parts))[:500],
            last_extracted_ts=0,
            commit=False,
        )
    except Exception:  # noqa: BLE001 - summary refresh is best effort
        log.debug("review profile summary refresh failed", exc_info=True)


async def run_reviews(
    router: Any,
    settings: Any,
    store: Any,
    *,
    limit: int = 8,
    now: int | None = None,
) -> dict[str, Any]:
    """Process queued reviews with the strong model.

    Rows are claimed atomically before the model call, failed rows retry up to
    three times, and a review's audit row/patch/status are committed together
    (rolled back on error) so a transient failure cannot leave half a patch.
    """
    if not getattr(settings, "memory_review_enabled", False):
        return {"enabled": False, "processed": 0, "failed": 0}
    if router is None:
        return {"enabled": False, "processed": 0, "failed": 0}
    async with _REVIEW_LOCK:
        rows = await store.db.execute_fetchall(
            """SELECT * FROM memory_review_queue
               WHERE status='pending' OR (status='failed' AND attempts<3)
               ORDER BY priority ASC, created_at ASC LIMIT ?""",
            (max(1, int(limit)),),
        )
        processed = 0
        failed = 0
        patches = 0
        for row in rows:
            qid = int(row["id"])
            now_ts = int(time.time())
            claim = await store.db.execute(
                """UPDATE memory_review_queue
                   SET status='running', attempts=attempts+1, updated_at=?
                   WHERE id=? AND (status='pending' OR (status='failed' AND attempts<3))""",
                (now_ts, qid),
            )
            await store.db.commit()
            if int(claim.rowcount or 0) != 1:
                continue
            subject = int(row["subject_qq"] or 0)
            if subject <= 0:
                await store.db.execute(
                    "UPDATE memory_review_queue SET status='skipped', updated_at=? WHERE id=?",
                    (now_ts, qid),
                )
                await store.db.commit()
                continue
            info = await _gather_subject(store, subject)
            prompt = build_memory_review_prompt(
                subject_name=info["nickname"],
                subject_qq=subject,
                memories="\n".join(info["memories"][:30]),
                threads="\n".join(info["threads"]),
                reasons=str(row["reason"] or ""),
                shared="\n".join(info["shared"]),
                subject_aliases=info.get("aliases", ""),
            )
            messages = [
                {
                    "role": "system",
                    "content": "你是严格的记忆审查者，只输出结构化 JSON。",
                },
                {"role": "user", "content": prompt},
            ]
            savepoint = False
            try:
                with group_llm_scope(int(row["group_id"] or 0) or None):
                    result = await router.chat(
                        messages, mode="review", max_tokens=1800, temperature=0.1
                    )
                data = _json_object(getattr(result, "text", ""))
                if data is None:
                    raise ValueError("invalid review JSON")
                decision = str(data.get("decision") or "keep")[:30]
                allowed_ids = set(info["memory_ids"])
                supporting = [
                    i for i in _int_ids(data.get("supporting_ids")) if i in allowed_ids
                ]
                opposing = [
                    i for i in _int_ids(data.get("opposing_ids")) if i in allowed_ids
                ]
                patch = data.get("patch") if isinstance(data.get("patch"), dict) else {}
                await store.db.execute("SAVEPOINT memory_review")
                savepoint = True
                await store.db.execute(
                    """INSERT INTO memory_reviews
                       (queue_id,subject_qq,input_ids,decision,supporting_ids,
                        opposing_ids,patch,created_at)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        qid,
                        subject,
                        json.dumps(info["memory_ids"]),
                        decision,
                        json.dumps(supporting),
                        json.dumps(opposing),
                        json.dumps(patch, ensure_ascii=False),
                        int(time.time()),
                    ),
                )
                patches += await _apply_patch(
                    store,
                    subject,
                    patch,
                    supporting,
                    allowed_memory_ids=allowed_ids,
                    allowed_thread_ids=set(info.get("thread_ids") or []),
                )
                await store.db.execute(
                    "UPDATE memory_review_queue SET status='done', updated_at=? WHERE id=?",
                    (int(time.time()), qid),
                )
                await store.db.execute("RELEASE SAVEPOINT memory_review")
                savepoint = False
                await store.db.commit()
                processed += 1
            except Exception as exc:  # noqa: BLE001 - one failed review must not block others
                failed += 1
                log.warning(
                    "memory review failed queue=%s subject=%s: %s",
                    qid,
                    subject,
                    str(exc)[:200],
                )
                if savepoint:
                    try:
                        await store.db.execute("ROLLBACK TO SAVEPOINT memory_review")
                        await store.db.execute("RELEASE SAVEPOINT memory_review")
                    except Exception:  # noqa: BLE001
                        pass
                await store.db.execute(
                    "UPDATE memory_review_queue SET status='failed', updated_at=? WHERE id=?",
                    (int(time.time()), qid),
                )
                await store.db.commit()
        return {
            "enabled": True,
            "processed": processed,
            "failed": failed,
            "patches": patches,
        }
