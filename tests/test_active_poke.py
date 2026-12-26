from __future__ import annotations

import asyncio

from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    wait_sends,
)
from tests.helpers import make_settings
from app.bot import QQBot
from zoneinfo import ZoneInfo

GROUP = 123456
OWNER = 100000
OTHER = 30001


def poke_settings(fake, **overrides):
    values = dict(
        batch_enabled=True,
        batch_debounce_seconds=0.12,
        batch_direct_debounce_seconds=0.05,
        batch_max_wait_seconds=2.0,
        random_reply_min_gap_seconds=0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
        poke_back_prob=1.0,
        active_poke_prob=0.0,
        active_poke_min_gap_seconds=600,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


def poke_at_bot(uid: int) -> dict:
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


async def wait_pokes(fake: FakeOneBotServer, count: int = 1) -> list[dict]:
    for _ in range(100):
        if len(fake.pokes) >= count:
            break
        await asyncio.sleep(0.05)
    assert len(fake.pokes) >= count, "bot did not poke"
    return fake.pokes


async def test_she_pokes_back(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    try:
        async with running_bot(fake, poke_settings(fake), store, router):
            await fake.send_event(poke_at_bot(OTHER))
            await wait_sends(fake)
            pokes = await wait_pokes(fake)
            assert pokes[0]["user_id"] == OTHER
            assert pokes[0]["group_id"] == GROUP
    finally:
        await fake.close()


async def test_active_poke_has_a_gap_per_person(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    try:
        async with running_bot(fake, poke_settings(fake), store, router):
            for _ in range(2):
                await fake.send_event(poke_at_bot(OTHER))
                await asyncio.sleep(0.4)
            await wait_sends(fake, 2)
            await asyncio.sleep(0.3)
            # Cooldown holds: only one active poke within the gap window.
            assert len(fake.pokes) == 1
    finally:
        await fake.close()


async def test_silent_groups_never_poke(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    settings = poke_settings(fake, silent_group_ids=str(GROUP), owner_qqs=str(OWNER))
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(poke_at_bot(OWNER))
            await wait_sends(fake)
            await asyncio.sleep(0.4)
            assert fake.pokes == []
    finally:
        await fake.close()


async def test_a_reply_may_be_followed_by_a_poke(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true, "reason": "接一句"}\n在呢。')
    settings = poke_settings(fake, active_poke_prob=1.0)
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今晚有人打比赛吗"}}],
                    group_id=GROUP,
                    user_id=OTHER,
                    message_id=801,
                )
            )
            await wait_sends(fake)
            pokes = await wait_pokes(fake)
            assert pokes[0]["user_id"] == OTHER
    finally:
        await fake.close()


def test_active_poke_config_parsing():
    s = make_settings(
        active_poke_enabled=True,
        poke_back_prob=0.4,
        active_poke_prob=0.05,
        active_poke_min_gap_seconds=900,
    )
    assert s.poke_back_prob == 0.4
    assert s.active_poke_prob == 0.05
    assert s.active_poke_min_gap_seconds == 900
    # clamped
    s = make_settings(poke_back_prob=3.0, active_poke_prob=-1.0)
    assert s.poke_back_prob == 1.0
    assert s.active_poke_prob == 0.0
