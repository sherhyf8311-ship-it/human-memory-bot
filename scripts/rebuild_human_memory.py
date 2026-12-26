#!/usr/bin/env python3
"""Rebuild human-like memory (scenes + person memories) on a COPY database.

Run from the repository root, e.g.:
    python scripts/rebuild_human_memory.py --db ./data/bot.human.db --reset --budget 40 --concurrency 6
    python scripts/rebuild_human_memory.py --db ./data/bot.human.db --summaries --budget 5

Progress lives in memory_processed, so a rerun resumes where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import aiohttp

from app.config import Settings
from app.control import load_control_overrides
from app.llm.router import LLMRouter, load_providers
from app.memory.db import Store
from app.memory.episodes import safe_memory
from app.memory.human import HumanMemory
from app.memory.parse import sanitize_summary, usable_name

IN_PER_M = float(os.environ.get("REBUILD_IN_PER_M", "1.2"))
OUT_PER_M = float(os.environ.get("REBUILD_OUT_PER_M", "7.2"))
MICRO = 1_000_000
log = logging.getLogger("human_rebuild")


class BudgetRouter:
    def __init__(self, inner, store, cap_micro: int, spent_micro: int):
        self.inner = inner
        self.store = store
        self.cap = cap_micro
        self.spent = spent_micro
        self.exceeded = False
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.providers: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        if self.spent >= self.cap:
            self.exceeded = True
            raise RuntimeError("budget reached")
        result = await self.inner.chat(
            messages, mode=mode, max_tokens=max_tokens, temperature=temperature
        )
        prompt = int(getattr(result, "prompt_tokens", 0) or 0)
        completion = int(getattr(result, "completion_tokens", 0) or 0)
        inc = int(prompt * IN_PER_M + completion * OUT_PER_M)
        async with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            provider = str(getattr(result, "provider", "") or "")
            self.providers[provider] = self.providers.get(provider, 0) + 1
            self.spent += inc
            if self.spent >= self.cap:
                self.exceeded = True
            try:
                await self.store.meta_set("human_rebuild_spent", str(self.spent))
            except Exception:  # noqa: BLE001
                pass
        return result

    def status(self):
        return {}

    def stats(self):
        return {"requests": self.calls}


async def summarize_profiles(
    store: Store, router: BudgetRouter, settings, tz, concurrency: int = 4
) -> dict:
    rows = await store.db.execute_fetchall(
        "SELECT user_id,nickname,summary FROM profiles WHERE user_id IN "
        "(SELECT DISTINCT user_id FROM person_memories WHERE status='active') ORDER BY user_id"
    )
    targets = []
    skipped = 0
    for row in rows:
        uid = int(row["user_id"])
        if await store.meta_get(f"human_summary_done:{uid}"):
            skipped += 1
            continue
        targets.append(row)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    done = 0
    failed = 0

    async def one(row) -> None:
        nonlocal done, failed
        if router.exceeded:
            return
        uid = int(row["user_id"])
        async with sem:
            if router.exceeded:
                return
            memories = await store.db.execute_fetchall(
                "SELECT kind,key_label,statement,source_type,last_seen_ts FROM person_memories "
                "WHERE user_id=? AND status='active' ORDER BY mention_count DESC, last_seen_ts DESC LIMIT 24",
                (uid,),
            )
            if not memories:
                return
            scenes = await store.db.execute_fetchall(
                "SELECT topic,summary,started_ts FROM memory_scenes "
                "WHERE EXISTS (SELECT 1 FROM json_each(memory_scenes.participants) WHERE CAST(value AS INTEGER)=?) "
                "ORDER BY started_ts DESC LIMIT 6",
                (uid,),
            )
            nick = str(row["nickname"] or f"群友{uid}")
            fact_lines = [
                f"- {m['key_label'] or m['kind']}：{m['statement']}（{m['source_type']}）"
                for m in memories
            ]
            scene_lines = [
                f"- {s['topic'] or '场景'}：{s['summary']}"
                for s in scenes
                if s["summary"]
            ]
            prompt = f"""你是人物档案编辑。请根据下面已经核实过的长期记忆和近期场景，为群友「{nick}」写一段自然、克制、2到3句的中文人物摘要（不超过150字）。
要求：只写材料里直接支持的内容，不要脑补、不要编造细节、不要写未证实的推测，不要提“记忆条目”“AI”等词，不要加引号或Markdown；材料有矛盾时以更近的事实为准并保持谨慎。

长期记忆：
{chr(10).join(fact_lines)}

近期场景：
{chr(10).join(scene_lines) or '（无）'}
"""
            try:
                result = await router.chat(
                    [
                        {"role": "system", "content": "只输出摘要正文，不要解释或 Markdown。"},
                        {"role": "user", "content": prompt},
                    ],
                    mode="extract",
                    max_tokens=260,
                    temperature=0.2,
                )
                text = " ".join(str(result.text or "").strip().split())
                if text.startswith("```"):
                    text = text.strip("`").splitlines()[-1].strip()
                text = sanitize_summary(
                    text[:240],
                    enabled=bool(getattr(settings, "memory_sensitive_filter", True)),
                )
                if not text or not safe_memory(text):
                    failed += 1
                    return
                await store.touch_human_profile(
                    user_id=uid,
                    group_id=0,
                    nickname=nick,
                    summary=text,
                    last_extracted_ts=0,
                )
                await store.meta_set(f"human_summary_done:{uid}", str(int(time.time())))
                done += 1
                if done % 25 == 0:
                    log.info("summaries %s spent=%.2f", done, router.spent / MICRO)
            except Exception as exc:  # noqa: BLE001
                if router.exceeded:
                    return
                failed += 1
                log.warning("summary failed user=%s: %s", uid, str(exc)[:160])

    await asyncio.gather(*(one(row) for row in targets), return_exceptions=True)
    return {"summaries_done": done, "skipped": skipped, "failed": failed}


async def rebuild_sequential(
    hm: HumanMemory,
    groups: list[int],
    *,
    concurrency: int = 4,
    max_scenes: int | None = None,
) -> dict:
    """Chronological per-group rebuild for memory v2.

    HumanMemory.run() prepares every scene before applying any of them, which
    is fine for a flat fact archive but wrong for v2: later scenes must see
    the threads, active memories and conflict evidence created by earlier
    scenes.  Here each group is processed strictly scene by scene (prepare ->
    apply -> mark processed), while different groups run concurrently and
    persistent writes are serialized by one lock.
    """
    store = hm.store
    router = hm.router
    counters: dict = {
        "groups": len(groups),
        "scenes": 0,
        "memories": 0,
        "relationships": 0,
        "prospective": 0,
        "entities": 0,
        "threads": 0,
        "shared": 0,
        "skipped": 0,
        "failed": 0,
        "messages": 0,
        "users": set(),
    }
    workers = max(1, int(concurrency))
    group_sem = asyncio.Semaphore(workers)
    apply_lock = asyncio.Lock()
    state_lock = asyncio.Lock()
    limit = max_scenes if max_scenes and max_scenes > 0 else None
    claimed = 0
    done = 0
    last_log = 0.0
    stop = False

    def log_progress(force: bool = False) -> None:
        nonlocal last_log
        now = time.time()
        if not force and not (
            done <= 5 or done % 25 == 0 or now - last_log >= 60
        ):
            return
        last_log = now
        log.info(
            "sequential progress done=%s claimed=%s scenes=%s memories=%s "
            "threads=%s skipped=%s failed=%s spent=%.3f",
            done,
            claimed,
            counters["scenes"],
            counters["memories"],
            counters["threads"],
            counters["skipped"],
            counters["failed"],
            router.spent / MICRO,
        )

    async def one_group(gid: int) -> None:
        nonlocal claimed, done, stop
        async with group_sem:
            if stop:
                return
            rows = await hm._unprocessed_rows(gid)
            if not rows:
                return
            segments = hm._segment(rows)
            for seq, segment in enumerate(segments):
                if stop or getattr(router, "exceeded", False):
                    stop = True
                    return
                async with state_lock:
                    if stop:
                        return
                    if limit is not None and claimed >= limit:
                        stop = True
                        return
                    claimed += 1
                try:
                    prepared = await hm._prepare_scene(gid, segment)
                except Exception as exc:  # noqa: BLE001
                    log.warning(
                        "scene prepare failed group=%s seq=%s: %s",
                        gid,
                        seq,
                        str(exc)[:200],
                    )
                    async with state_lock:
                        counters["failed"] += 1
                        done += 1
                        log_progress(force=True)
                    return
                if prepared is None:
                    async with state_lock:
                        counters["failed"] += 1
                        done += 1
                        log_progress(force=True)
                    if getattr(router, "exceeded", False):
                        stop = True
                        log.info("budget reached; stopping for resume")
                    else:
                        log.warning(
                            "scene failed group=%s seq=%s; stop group for resume",
                            gid,
                            seq,
                        )
                    return
                if prepared.get("skip"):
                    async with apply_lock:
                        await hm._mark_processed(gid, prepared["rows"])
                    async with state_lock:
                        counters["messages"] += len(prepared["rows"])
                        counters["skipped"] += 1
                        done += 1
                        log_progress()
                    continue
                async with apply_lock:
                    result = await hm._apply_prepared(prepared)
                if result is None:
                    async with state_lock:
                        counters["failed"] += 1
                        done += 1
                        log_progress(force=True)
                    log.warning(
                        "scene apply failed group=%s seq=%s; stop group for resume",
                        gid,
                        seq,
                    )
                    return
                async with state_lock:
                    counters["messages"] += int(result.get("messages", 0))
                    counters["scenes"] += int(result.get("scene", 0))
                    counters["memories"] += int(result.get("memories", 0))
                    counters["relationships"] += int(
                        result.get("relationships", 0)
                    )
                    counters["prospective"] += int(result.get("prospective", 0))
                    counters["entities"] += int(result.get("entities", 0))
                    counters["threads"] += int(result.get("threads", 0))
                    counters["shared"] += int(result.get("shared", 0))
                    counters["skipped"] += int(result.get("skipped", 0))
                    counters["users"].update(result.get("users", []))
                    done += 1
                    log_progress()
                if getattr(router, "exceeded", False):
                    stop = True
                    log.info("budget reached; stopping for resume")
                    return

    await asyncio.gather(*(one_group(int(g)) for g in groups), return_exceptions=True)
    log_progress(force=True)
    finished = int(time.time())
    result = {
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
        "failed": counters["failed"],
        "finished_at": finished,
    }
    try:
        await store.meta_set("last_memory_job_at", str(finished))
        await store.meta_set(
            "last_memory_job_date", datetime.now(hm.tz).strftime("%Y-%m-%d")
        )
        await store.meta_set(
            "last_memory_job_result", json.dumps(result, ensure_ascii=False)
        )
    except Exception:  # noqa: BLE001
        log.debug("memory job meta write failed", exc_info=True)
    return result


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="./data/bot.human.db")
    parser.add_argument("--budget", type=float, default=40.0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit-scenes", type=int, default=0)
    parser.add_argument("--groups", default="")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--summaries", action="store_true")
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="rebuild scene-by-scene per group so v2 threads/evidence see history",
    )
    parser.add_argument("--log", default="./data/rebuild_human_memory.log")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        filename=args.log,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    load_control_overrides(settings)
    tz = ZoneInfo(settings.group_timezone)
    store = Store(args.db)
    await store.init()
    spent = int(float(await store.meta_get("human_rebuild_spent") or 0))
    cap = int(args.budget * MICRO)

    if args.reset:
        for table in (
            "memory_links",
            "memory_evidence",
            "memory_review_queue",
            "memory_reviews",
            "thread_events",
            "memory_threads",
            "shared_experiences",
            "bot_commitments",
            "profile_facets",
            "memory_scenes",
            "person_memories",
            "person_relationships",
            "prospective_items",
            "memory_processed",
            "episodes",
            "memory_impressions",
            "followup_offers",
        ):
            await store.db.execute(f"DELETE FROM {table}")
        await store.db.execute(
            "UPDATE profiles SET facts='[]', summary='', last_extracted_ts=0, updated_at=0"
        )
        await store.db.execute(
            "DELETE FROM meta WHERE key LIKE 'human_summary_done:%' OR key IN "
            "('last_memory_job_at','last_memory_job_date','last_memory_job_result')"
        )
        await store.db.commit()
        await store.meta_set("human_rebuild_spent", "0")
        spent = 0
        log.info("reset human memory tables in %s", args.db)

    session = aiohttp.ClientSession()
    inner = LLMRouter(load_providers(settings.providers_file), session)
    router = BudgetRouter(inner, store, cap, spent)
    started = time.time()
    extra: dict = {}
    if args.summaries:
        extra = await summarize_profiles(
            store, router, settings, tz, concurrency=max(1, args.concurrency)
        )
    else:
        groups = [
            int(x) for x in str(args.groups or "").split(",") if x.strip().isdigit()
        ]
        hm = HumanMemory(store=store, router=router, settings=settings, tz=tz)
        if args.sequential:
            target_groups = groups
            if not target_groups:
                rows = await store.db.execute_fetchall(
                    "SELECT DISTINCT group_id FROM messages ORDER BY group_id"
                )
                target_groups = [int(r[0]) for r in rows]
            result = await rebuild_sequential(
                hm,
                target_groups,
                concurrency=max(1, args.concurrency),
                max_scenes=args.limit_scenes or None,
            )
        else:
            result = await hm.run(
                group_ids=groups or None,
                concurrency=max(1, args.concurrency),
                max_scenes=args.limit_scenes or None,
            )
        extra = {"run": result}
        await hm.aclose()
    summary = {
        "elapsed_s": round(time.time() - started, 1),
        "calls": router.calls,
        "prompt_tokens": router.prompt_tokens,
        "completion_tokens": router.completion_tokens,
        "spent_cny": round(router.spent / MICRO, 3),
        "providers": router.providers,
        "exhausted": router.exceeded,
        **extra,
    }
    log.info("DONE %s", json.dumps(summary, ensure_ascii=False))
    print(json.dumps(summary, ensure_ascii=False))
    await session.close()
    await store.close()


if __name__ == "__main__":
    asyncio.run(main())
