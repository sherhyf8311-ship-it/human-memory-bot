from __future__ import annotations

import asyncio

from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    private_event,
    running_bot,
    text_of,
    wait_sends,
)

GROUP = 123456
OWNER = 100000
OTHER = 10002

DECLINE = '{"speak": false, "reason": "安静"}'
REPLY = '{"speak": true, "reason": "主人叫我"}\n在的。'


def play_dead_settings(fake, **overrides):
    values = dict(
        dead_group_ids=str(GROUP),
        owner_qqs=str(OWNER),
        bot_name="小助手",
        bot_aliases="小助手,助手",
        batch_enabled=True,
        batch_debounce_seconds=0.12,
        batch_direct_debounce_seconds=0.05,
        batch_max_wait_seconds=2.0,
        random_reply_min_gap_seconds=0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


def poke_at(uid: int) -> dict:
    return {
        "post_type": "notice",
        "notice_type": "notify",
        "sub_type": "poke",
        "time": 1796900000,
        "self_id": 10001,
        "group_id": GROUP,
        "user_id": uid,
        "target_id": 10001,
    }


async def test_play_dead_ignores_non_owner_but_still_stores(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今晚吃什么呀大家说说"}}],
                    user_id=OTHER,
                    message_id=1101,
                )
            )
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
            rows = await store.recent_messages(GROUP, 10)
            assert any("今晚吃什么" in row.content for row in rows)
    finally:
        await fake.close()


async def test_play_dead_ignores_non_owner_mention(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 在吗"}},
                    ],
                    user_id=OTHER,
                    message_id=1102,
                )
            )
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_play_dead_answers_when_owner_calls_by_name(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "小助手，在吗"}}],
                    user_id=OWNER,
                    message_id=1103,
                )
            )
            sent = await wait_sends(fake)
            assert "在的。" in text_of(sent[0])
            assert router.calls
    finally:
        await fake.close()


async def test_play_dead_answers_when_owner_mentions(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 醒醒"}},
                    ],
                    user_id=OWNER,
                    message_id=1104,
                )
            )
            sent = await wait_sends(fake)
            assert "在的。" in text_of(sent[0])
    finally:
        await fake.close()


async def test_play_dead_owner_idle_chat_does_not_wake_her(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今天天气不错"}}],
                    user_id=OWNER,
                    message_id=1105,
                )
            )
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_play_dead_pokes_only_owner_wakes_her(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    settings = play_dead_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(poke_at(OTHER))
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
            await fake.send_event(poke_at(OWNER))
            sent = await wait_sends(fake)
            assert "嗯？" in text_of(sent[0])
    finally:
        await fake.close()


async def test_play_dead_does_not_affect_other_groups(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(REPLY)
    try:
        async with running_bot(fake, play_dead_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "其他群随便聊聊今天吃什么"}}],
                    user_id=OTHER,
                    message_id=1106,
                    group_id=999999,
                )
            )
            sent = await wait_sends(fake)
            assert "在的。" in text_of(sent[0])
            assert router.calls
    finally:
        await fake.close()


async def test_play_dead_owner_private_chat_still_works(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在的。")
    settings = play_dead_settings(
        fake,
        private_chat_enabled=True,
        private_reply_cooldown_seconds=0.0,
        private_max_replies_per_hour=60,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(private_event(OWNER, "在吗", nickname="主人"))
            for _ in range(100):
                if fake.private_sent:
                    break
                await asyncio.sleep(0.05)
            assert fake.private_sent
            assert fake.private_sent[0]["user_id"] == OWNER
            assert router.calls
    finally:
        await fake.close()
