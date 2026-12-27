from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, tzinfo
from typing import Any

from .db import Store
from .extractor import MemoryExtractor

log = logging.getLogger(__name__)


class MemoryScheduler:
    """Runs the memory job once per day at the configured local time."""

    def __init__(
        self,
        settings: Any,
        extractor: MemoryExtractor,
        store: Store,
        tz: tzinfo,
    ):
        self.settings = settings
        self.extractor = extractor
        self.store = store
        self.tz = tz

    async def run(self) -> None:
        if not self.settings.memory_enabled:
            log.info("memory job disabled")
            return

        await self._maybe_run_missed()
        while True:
            now = datetime.now(self.tz)
            target = now.replace(
                hour=self.settings.memory_extract_hour,
                minute=self.settings.memory_extract_minute,
                second=0,
                microsecond=0,
            )
            if target <= now:
                target += timedelta(days=1)
            delay = max(1.0, (target - now).total_seconds())
            log.info("next memory job at %s", target.isoformat())
            await asyncio.sleep(delay)
            await self._run_once()

    async def _maybe_run_missed(self) -> None:
        now = datetime.now(self.tz)
        today = now.strftime("%Y-%m-%d")
        last = await self.store.meta_get("last_memory_job_date")
        target_passed = now.hour > self.settings.memory_extract_hour or (
            now.hour == self.settings.memory_extract_hour
            and now.minute >= self.settings.memory_extract_minute
        )
        if last != today and target_passed:
            log.info("memory job was missed today; running in 60s")
            await asyncio.sleep(60)
            await self._run_once()

    async def _run_once(self) -> None:
        diary_enabled = bool(getattr(self.settings, "diary_enabled", False))
        replaces = bool(
            getattr(self.settings, "diary_replace_nightly_extract", False)
        )
        diary_done = False
        if diary_enabled:
            try:
                from ..diary import DiaryService

                yesterday = (datetime.now(self.tz) - timedelta(days=1)).strftime(
                    "%Y-%m-%d"
                )
                diary = DiaryService(
                    store=self.store,
                    router=getattr(self.extractor, "router", None),
                    settings=self.settings,
                    tz=self.tz,
                )
                entry = await diary.generate_day(yesterday)
                diary_done = entry is not None
                log.info(
                    "diary job finished date=%s wrote=%s title=%s",
                    yesterday,
                    diary_done,
                    (entry or {}).get("title", ""),
                )
            except Exception:  # noqa: BLE001 - keep scheduler alive
                log.exception("diary job failed")
        if not (replaces and diary_done):
            try:
                result = await self.extractor.run()
                log.info("memory job finished: %s", result)
            except Exception:  # noqa: BLE001 - keep scheduler alive
                log.exception("memory job failed")
            await self.run_pending_reviews(limit=20)
        try:
            retention_days = max(
                1, int(getattr(self.settings, "memory_raw_retention_days", 90) or 90)
            )
            removed = await self.store.cleanup_before(
                int(time.time()) - retention_days * 86400
            )
            if removed:
                log.info("raw messages pruned: %s", removed)
        except Exception:  # noqa: BLE001 - retention must not kill scheduler
            log.exception("raw message retention failed")
        try:
            from ..social import nightly_feedback_update

            updated = await nightly_feedback_update(self.store)
            if updated:
                log.info("social feedback updated rows=%s", updated)
        except Exception:  # noqa: BLE001 - feedback stats must not kill scheduler
            log.debug("social feedback update failed", exc_info=True)

    async def run_pending_reviews(self, *, limit: int = 8) -> dict[str, Any]:
        """Strong-model review of queued conflicts/corrections/thread events."""
        if not getattr(self.settings, "memory_review_enabled", False):
            return {"enabled": False, "processed": 0, "failed": 0}
        router = getattr(self.extractor, "router", None)
        if router is None:
            return {"enabled": False, "processed": 0, "failed": 0}
        from .review import run_reviews

        try:
            result = await run_reviews(
                router, self.settings, self.store, limit=limit
            )
            if result.get("processed"):
                log.info("memory review finished: %s", result)
            return result
        except Exception:  # noqa: BLE001 - review must never kill scheduler
            log.exception("memory review failed")
            return {"enabled": True, "processed": 0, "failed": 1}

    async def review_loop(self) -> None:
        """Wake periodically and review queued memory claims."""
        if not self.settings.memory_enabled:
            return
        interval = max(
            30, int(getattr(self.settings, "memory_review_interval_seconds", 300) or 300)
        )
        while True:
            await asyncio.sleep(interval)
            if not getattr(self.settings, "memory_review_enabled", False):
                continue
            from .review import pending_review_count

            try:
                if await pending_review_count(self.store) <= 0:
                    continue
            except Exception:  # noqa: BLE001
                continue
            await self.run_pending_reviews(limit=6)
