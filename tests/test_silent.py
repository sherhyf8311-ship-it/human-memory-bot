from __future__ import annotations

import asyncio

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

SILENT = 100009
OPEN = 123456

DECLINE = '{"speak": false, "reason": "安静听"}'
REPLY = '{"speak": true, "reason": "有人叫我"}\n在的。'


def silent_settings(fake, **overrides):
    values = dict(
        silent_group_ids=str(SILENT),
        batch_enabled=True,
        batch_debounce_seconds=0.12,
        batch_direct_debounce_seconds=0.05,
        batch_max_wait_seconds=2.0,
        random_reply_min_gap_seconds=0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
        stub_sticker_trigger_prob=0.0,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


def test_silent_group_set_parsing():
    s = make_settings(silent_group_ids=" 100009 ,100007,x")
    assert s.silent_group_set == {100009, 100007}


def test_silent_mood_and_helpers():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot

    settings = make_settings(
        silent_group_ids=str(SILENT),
        strict_group_ids=str(SILENT),
        free_group_ids=str(SILENT),
    )
    bot = QQBot(
        settings=settings,
        store=None,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    # Silent wins over every other tier.
    assert bot._mood(SILENT) == "silent"
    assert bot._chime_in_prob(SILENT) == 0.0
    assert bot._max_bubbles(SILENT) == settings.strict_max_bubbles
    assert bot._burst_keyword_hit(SILENT, ["月亮真圆"]) is False


async def test_silent_group_ignores_plain_messages(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, silent_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今天月亮好圆啊大家聊聊"}}],
                    group_id=SILENT,
                    message_id=901,
                )
            )
            await asyncio.sleep(0.5)
            # No model call, no reply: pure observation post.
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_silent_group_answers_a_mention(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, silent_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 在吗"}},
                    ],
                    group_id=SILENT,
                    message_id=902,
                )
            )
            sent = await wait_sends(fake)
            assert "在的。" in text_of(sent[0])
    finally:
        await fake.close()


async def test_silent_group_alias_text_is_not_a_call(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, silent_settings(fake), store, router):
            # Her alias in plain text is people talking, not calling.
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "你们觉得小助手怎么样"}}],
                    group_id=SILENT,
                    message_id=903,
                )
            )
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


def silent_poke(uid: int) -> dict:
    return {
        "post_type": "notice",
        "notice_type": "notify",
        "sub_type": "poke",
        "time": 1796900000,
        "self_id": 10001,
        "group_id": SILENT,
        "user_id": uid,
        "target_id": 10001,
    }


async def test_silent_group_ignores_outsider_pokes(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    settings = silent_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
        owner_qqs="100000",
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(silent_poke(10002))
            await asyncio.sleep(0.4)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_silent_group_answers_the_owner_poke(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    settings = silent_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
        owner_qqs="100000",
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(silent_poke(100000))
            sent = await wait_sends(fake)
            assert "嗯？" in text_of(sent[0])
    finally:
        await fake.close()


async def test_other_groups_are_unchanged(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, silent_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "随便聊聊今晚吃什么"}}],
                    group_id=OPEN,
                    message_id=904,
                )
            )
            sent = await wait_sends(fake)
            assert "在的。" in text_of(sent[0])
    finally:
        await fake.close()
