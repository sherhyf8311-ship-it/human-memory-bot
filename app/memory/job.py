from __future__ import annotations

import asyncio
import logging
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
        try:
            result = await self.extractor.run()
            log.info("memory job finished: %s", result)
        except Exception:  # noqa: BLE001 - keep scheduler alive
            log.exception("memory job failed")
        await self.run_pending_reviews(limit=20)

    async def run_pending_reviews(self, *, limit: int = 8) -> dict[str, Any]:
        """Strong-model review of queued conflicts/corrections/thread events."""
        if not getattr(self.settings, "memory_review_enabled", True):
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
            if not getattr(self.settings, "memory_review_enabled", True):
                continue
            from .review import pending_review_count

            try:
                if await pending_review_count(self.store) <= 0:
                    continue
            except Exception:  # noqa: BLE001
                continue
            await self.run_pending_reviews(limit=6)
