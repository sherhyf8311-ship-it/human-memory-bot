from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import aiohttp
from dotenv import load_dotenv

from .bot import QQBot
from .config import Settings
from .control import load_control_overrides
from .health import HealthServer
from .llm.base import ChatClient
from .llm.mock import MockRouter
from .llm.providers_store import load_effective_providers
from .llm.router import LLMRouter
from .logging_setup import setup_logging
from .memory.db import Store
from .memory.human import HumanMemory
from .memory.job import MemoryScheduler
from .onebot import OneBotClient

log = logging.getLogger("qqbot")


async def async_main() -> None:
    load_dotenv()
    settings = Settings()
    setup_logging(settings.log_level)
    load_control_overrides(settings)

    log.info(
        "starting bot name=%s mock=%s memory=%s db=%s",
        settings.bot_name,
        settings.llm_mock,
        settings.memory_enabled,
        settings.db_path,
    )

    store = Store(settings.db_path)
    await store.init()
    try:
        fixed = await store.enforce_silent_group_visibility(
            getattr(settings, "silent_group_set", set())
        )
        if fixed:
            log.info("silent-group memory visibility reconciled rows=%s", fixed)
    except Exception:  # noqa: BLE001 - startup must not fail over this repair
        log.exception("silent-group visibility reconcile failed")

    session = aiohttp.ClientSession()
    tz = ZoneInfo(settings.group_timezone)
    router: ChatClient
    if settings.llm_mock:
        router = MockRouter()
        log.warning("LLM_MOCK=1: using canned replies, no real model calls")
    else:
        provider_config = load_effective_providers(settings)
        router = LLMRouter(provider_config, session)

        async def _record_group_usage(
            group_id: int,
            prompt_tokens: int,
            completion_tokens: int,
            failed: int,
        ) -> None:
            await store.record_group_llm_usage(
                group_id,
                datetime.now(tz).strftime("%Y-%m-%d"),
                requests=0 if failed else 1,
                failed=1 if failed else 0,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        router.set_usage_recorder(_record_group_usage)
        log.info("LLM chat route: %s", provider_config.chat)

    client = OneBotClient(
        settings.onebot_ws_url,
        settings.onebot_access_token,
        on_event=None,
    )
    client.self_id = settings.bot_qq
    client.self_name = settings.bot_name

    extractor = HumanMemory(store=store, router=router, settings=settings, tz=tz)
    bot = QQBot(
        settings=settings,
        store=store,
        router=router,
        client=client,
        extractor=extractor,
        tz=tz,
    )
    client.on_event = bot.on_event
    if bot.recall is not None:
        bot.recall.start()

    health = HealthServer(
        settings=settings, client=client, router=router, store=store, bot=bot
    )
    await health.start()

    scheduler = MemoryScheduler(settings, extractor, store, tz)
    tasks = [
        asyncio.create_task(client.run(), name="onebot"),
        asyncio.create_task(scheduler.run(), name="memory-scheduler"),
        asyncio.create_task(scheduler.review_loop(), name="memory-review"),
        asyncio.create_task(bot.proactive_loop(), name="proactive"),
        asyncio.create_task(bot.auto_leave_loop(), name="auto-leave"),
    ]

    try:
        await asyncio.Event().wait()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await bot.batcher.close()
        if getattr(bot, "prank", None) is not None:
            await bot.prank.close()
        if getattr(bot, "memory_realtime", None) is not None:
            await bot.memory_realtime.aclose()
        await health.close()
        await client.close()
        await session.close()
        if bot.recall is not None:
            await bot.recall.close()
        await store.close()
        log.info("bot stopped")


def main() -> None:
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.basicConfig(level=logging.INFO)
        logging.getLogger("qqbot").exception("fatal error")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
