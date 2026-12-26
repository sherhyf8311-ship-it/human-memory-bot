#!/usr/bin/env python3
"""Run the strong-model memory review queue on a shadow database.

Used for the v2 rebuild: process only high-priority conflicts/corrections by
default, one small batch at a time, until none remain or attempts are spent.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import time

import aiohttp

from app.config import Settings
from app.control import load_control_overrides
from app.llm.router import LLMRouter, load_providers
from app.memory.db import Store
from app.memory.review import run_reviews

log = logging.getLogger("shadow_review")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="./data/bot.v2rebuild.db")
    parser.add_argument("--max-priority", type=int, default=2)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--log", default="./data/review_shadow.log")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        filename=args.log,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = Settings()
    load_control_overrides(settings)
    store = Store(args.db)
    await store.init()
    session = aiohttp.ClientSession()
    router = LLMRouter(load_providers(settings.providers_file), session)
    started = time.time()
    processed = 0
    failed = 0
    patches = 0
    try:
        while True:
            status = router.status() if hasattr(router, "status") else {}
            if status and all(bool(v.get("circuit_open")) for v in status.values()):
                log.info("all providers circuit-open; sleeping 130s")
                await asyncio.sleep(130)
                continue
            rows = await store.db.execute_fetchall(
                "SELECT COUNT(*) AS c FROM memory_review_queue "
                "WHERE priority<=? AND (status='pending' OR (status='failed' AND attempts<3))",
                (int(args.max_priority),),
            )
            remaining = int(rows[0]["c"] or 0)
            if remaining <= 0:
                break
            if args.max_items and processed >= args.max_items:
                break
            batch = max(1, min(int(args.batch), remaining))
            if args.max_items:
                batch = min(batch, max(1, args.max_items - processed))
            result = await run_reviews(router, settings, store, limit=batch)
            got = int(result.get("processed", 0) or 0)
            bad = int(result.get("failed", 0) or 0)
            patched = int(result.get("patches", 0) or 0)
            processed += got
            failed += bad
            patches += patched
            log.info(
                "batch remaining_before=%s processed=%s failed=%s patches=%s "
                "total_processed=%s total_failed=%s elapsed=%.1fs",
                remaining,
                got,
                bad,
                patched,
                processed,
                failed,
                time.time() - started,
            )
            if got == 0 and bad == 0:
                log.info("no progress; stopping")
                break
            await asyncio.sleep(1)
    finally:
        log.info(
            "DONE processed=%s failed=%s patches=%s elapsed=%.1fs",
            processed,
            failed,
            patches,
            time.time() - started,
        )
        await session.close()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
