"""Deterministic group prank ('撅人') interactions."""

from __future__ import annotations

import asyncio
import random
from zoneinfo import ZoneInfo

from app.memory.db import Store
from app.onebot import IncomingMessage
from app.prank import PrankSystem
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    text_of,
    wait_sends,
)
from tests.helpers import make_settings

GROUP = 100001
ACTOR = 200
TARGET = 300
BOT = 10001


def make_msg(
    text: str,
    *,
    user_id: int = ACTOR,
    raw_message=None,
    reply_id=None,
) -> IncomingMessage:
    return IncomingMessage(
        db_id=None,
        message_id=1,
        group_id=GROUP,
        user_id=user_id,
        nickname="阿明",
        text=text,
        ts=1797587000,
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={"message": raw_message if raw_message is not None else []},
        reply_id=reply_id,
    )


async def make_store(tmp_path) -> Store:
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    await store.touch_member(GROUP, TARGET, qq_nickname="Vae.", card="Vae.", ts=1)
    await store.touch_member(GROUP, ACTOR, qq_nickname="阿明", card="阿明", ts=1)
    return store


async def test_prank_at_target_records_rank_and_query(tmp_path):
    store = await make_store(tmp_path)
    try:
        settings = make_settings(prank_enabled=True, prank_cooldown_seconds=0.0)
        prank = PrankSystem(store, settings, random.Random(2), ZoneInfo("Asia/Shanghai"))
        raw = [
            {"type": "text", "data": {"text": "撅"}},
            {"type": "at", "data": {"qq": str(TARGET)}},
        ]
        reply = await prank.handle(make_msg("撅@300", raw_message=raw), bot_id=BOT)
        assert reply and "Vae." in reply.text
        reply2 = await prank.handle(make_msg("撅@300", raw_message=raw), bot_id=BOT)
        assert reply2 and "Vae." in reply2.text
        stats = await store.prank_target_stats(
            GROUP, TARGET, prank._day()
        )
        assert stats == {"today": 2, "total": 2}

        rank = await prank.handle(make_msg("撅人排行"), bot_id=BOT)
        assert "Vae." in rank.text and "2 次" in rank.text

        query = await prank.handle(make_msg("撅人查询@300", raw_message=raw), bot_id=BOT)
        assert "今日被撅 2 次" in query.text
        self_query = await prank.handle(make_msg("撅人查询"), bot_id=BOT)
        assert "今日撅人 2 次" in self_query.text
    finally:
        await store.close()


async def test_prank_plain_name_and_bot_counter(tmp_path):
    store = await make_store(tmp_path)
    try:
        settings = make_settings(prank_enabled=True, prank_cooldown_seconds=0.0)
        prank = PrankSystem(store, settings, random.Random(3), ZoneInfo("Asia/Shanghai"))
        reply = await prank.handle(make_msg("撅@Vae."), bot_id=BOT)
        assert reply and "Vae." in reply.text
        counter = await prank.handle(
            make_msg(
                "撅@10001",
                raw_message=[
                    {"type": "text", "data": {"text": "撅"}},
                    {"type": "at", "data": {"qq": str(BOT)}},
                ],
            ),
            bot_id=BOT,
        )
        assert counter and "小助手" in counter.text
        assert await prank.handle(make_msg("撅屁股"), bot_id=BOT) is None
    finally:
        await store.close()


async def test_prank_e2e_no_model_call(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("不该走到模型")
    settings = e2e_settings(
        fake,
        prank_enabled=True,
        prank_cooldown_seconds=0.0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await store.touch_member(GROUP, TARGET, qq_nickname="Vae.", card="Vae.", ts=1)
            await fake.send_event(
                group_event(
                    [
                        {"type": "text", "data": {"text": "撅"}},
                        {"type": "at", "data": {"qq": str(TARGET)}},
                    ],
                    user_id=ACTOR,
                    nickname="阿明",
                    message_id=8801,
                    group_id=GROUP,
                )
            )
            sent = await wait_sends(fake)
            assert sent
            reply = text_of(sent[0])
            assert "Vae." in reply or "小助手" in reply or reply
            assert router.calls == []
    finally:
        await fake.close()


async def test_prank_works_for_members_in_silent_group(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("不该走到模型")
    settings = e2e_settings(
        fake,
        prank_enabled=True,
        prank_cooldown_seconds=0.0,
        silent_group_ids=str(GROUP),
        reply_delay_min=0.0,
        reply_delay_max=0.0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await store.touch_member(GROUP, TARGET, qq_nickname="Vae.", card="Vae.", ts=1)
            await fake.send_event(
                group_event(
                    [
                        {"type": "text", "data": {"text": "撅"}},
                        {"type": "at", "data": {"qq": str(TARGET)}},
                    ],
                    user_id=ACTOR,
                    nickname="阿明",
                    message_id=8803,
                    group_id=GROUP,
                )
            )
            sent = await wait_sends(fake)
            assert sent
            assert "Vae." in text_of(sent[0])
            assert router.calls == []
    finally:
        await fake.close()


async def test_prank_ignored_in_dead_group_even_for_owner(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("不该走到模型")
    settings = e2e_settings(
        fake,
        prank_enabled=True,
        prank_cooldown_seconds=0.0,
        dead_group_ids=str(GROUP),
        owner_qqs=str(ACTOR),
        reply_delay_min=0.0,
        reply_delay_max=0.0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await store.touch_member(GROUP, TARGET, qq_nickname="Vae.", card="Vae.", ts=1)
            await fake.send_event(
                group_event(
                    [
                        {"type": "text", "data": {"text": "撅"}},
                        {"type": "at", "data": {"qq": str(TARGET)}},
                    ],
                    user_id=ACTOR,
                    nickname="阿明",
                    message_id=8802,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.8)
            assert fake.received == []
            assert router.calls == []
    finally:
        await fake.close()


async def test_eat_target_and_non_command(tmp_path):
    store = await make_store(tmp_path)
    try:
        settings = make_settings(prank_enabled=True, prank_cooldown_seconds=0.0)
        prank = PrankSystem(store, settings, random.Random(5), ZoneInfo("Asia/Shanghai"))
        raw = [
            {"type": "text", "data": {"text": "吃"}},
            {"type": "at", "data": {"qq": str(TARGET)}},
        ]
        reply = await prank.handle(make_msg("吃@300", raw_message=raw), bot_id=BOT)
        assert reply and "Vae." in reply.text
        assert await prank.handle(make_msg("吃什么"), bot_id=BOT) is None
        await store.add_message(
            message_id=88,
            group_id=GROUP,
            user_id=TARGET,
            nickname="Vae.",
            content="hello",
            ts=1797586000,
        )
        reply2 = await prank.handle(make_msg("吃", reply_id=88), bot_id=BOT)
        assert reply2 and "Vae." in reply2.text
    finally:
        await store.close()


async def test_prank_uses_reply_target(tmp_path):
    store = await make_store(tmp_path)
    try:
        await store.add_message(
            message_id=77,
            group_id=GROUP,
            user_id=TARGET,
            nickname="Vae.",
            content="hello",
            ts=1797586000,
        )
        settings = make_settings(prank_enabled=True, prank_cooldown_seconds=0.0)
        prank = PrankSystem(store, settings, random.Random(4), ZoneInfo("Asia/Shanghai"))
        reply = await prank.handle(make_msg("撅", reply_id=77), bot_id=BOT)
        assert reply and "Vae." in reply.text
    finally:
        await store.close()
