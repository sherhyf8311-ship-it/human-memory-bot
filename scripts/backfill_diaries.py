"""Backfill daily diaries for days that have chat messages but no diary yet."""

from __future__ import annotations

import argparse
import asyncio
import logging
from zoneinfo import ZoneInfo

import aiohttp
from dotenv import load_dotenv

from app.config import Settings
from app.diary import DiaryService
from app.llm.providers_store import load_effective_providers
from app.llm.router import LLMRouter
from app.memory.db import Store


async def main(args: argparse.Namespace) -> None:
    load_dotenv()
    settings = Settings()
    store = Store(settings.db_path)
    await store.init()
    session = aiohttp.ClientSession()
    try:
        router = LLMRouter(load_effective_providers(settings), session)
        tz = ZoneInfo(settings.group_timezone)
        service = DiaryService(
            store=store, router=router, settings=settings, tz=tz
        )
        result = await service.backfill(
            start_date=args.start_date,
            end_date=args.end_date,
            force=args.force,
            log_fn=print,
        )
        print("backfill result:", result)
    finally:
        await session.close()
        await store.close()


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--end-date", default=None, help="YYYY-MM-DD")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main(cli()))
