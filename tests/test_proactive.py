from __future__ import annotations

import asyncio
import time

from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    running_bot,
    text_of,
    wait_sends,
)
from tests.helpers import make_settings

GROUP = 123456

DECLINE = '{"speak": false, "reason": "没什么想说的"}'
OPENER = '{"speak": true, "reason": "开个话头"}\n你们今天都吃了什么呀。'


def proactive_settings(fake, **overrides):
    values = dict(
        proactive_group_ids=str(GROUP),
        proactive_check_seconds=3600,
        proactive_quiet_seconds=600,
        proactive_min_gap_seconds=0,
        proactive_max_per_day=3,
        proactive_chance=1.0,
        proactive_poke_prob=0.0,
        free_group_ids=str(GROUP),
        batch_enabled=True,
        batch_debounce_seconds=0.15,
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


async def seed_quiet(store, age_seconds: float) -> None:
    old = int(time.time() - age_seconds)
    for index in range(4):
        await store.add_message(
            message_id=500 + index,
            group_id=GROUP,
            user_id=300 + index,
            nickname=f"群友{index}",
            content=f"之前聊到的第{index}句",
            ts=old - index * 60,
            is_bot=False,
        )


async def test_proactive_opener_in_a_quiet_group(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(fake, proactive_settings(fake), store, router) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(GROUP)

            sent = await wait_sends(fake)
            assert "你们今天都吃了什么呀。" in text_of(sent[0])
            # A proactive message counts as her own voluntary talking, and the
            # daily counter is booked.
            assert bot._own_sends[GROUP][-1][1] is True
            assert bot._proactive_today[GROUP] == (time.strftime("%Y-%m-%d"), 1)
            assert "安静了一阵" in router.calls[0][1]["content"]
            assert "熟人小群" in router.calls[0][0]["content"]
    finally:
        await fake.close()


async def test_proactive_declines_to_speak(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DECLINE)
    try:
        async with running_bot(fake, proactive_settings(fake), store, router) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(GROUP)
            await asyncio.sleep(0.3)
            assert fake.received == []
            assert GROUP not in bot._proactive_today
    finally:
        await fake.close()


async def test_proactive_skips_an_active_group(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(fake, proactive_settings(fake), store, router) as bot:
            await seed_quiet(store, age_seconds=60)
            await bot._proactive_turn(GROUP)
            await asyncio.sleep(0.2)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_proactive_respects_the_daily_cap(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(
            fake, proactive_settings(fake, proactive_max_per_day=1), store, router
        ) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(GROUP)
            await wait_sends(fake, 1)
            await bot._proactive_turn(GROUP)
            await asyncio.sleep(0.3)
            assert len(router.calls) == 1
            assert len(fake.received) == 1
    finally:
        await fake.close()


async def test_proactive_never_starts_a_topic_in_other_groups(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(fake, proactive_settings(fake), store, router) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(999)
            await asyncio.sleep(0.2)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


def test_proactive_group_set_parsing():
    settings = make_settings(proactive_group_ids=" 100001 ,100003,x")
    assert settings.proactive_group_set == {100001, 100003}


async def test_proactive_opener_may_poke_the_last_speaker(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(
            fake, proactive_settings(fake, proactive_poke_prob=1.0), store, router
        ) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(GROUP)
            await wait_sends(fake)
            for _ in range(100):
                if fake.pokes:
                    break
                await asyncio.sleep(0.05)
            assert fake.pokes, "expected an active poke after the opener"
            assert fake.pokes[0]["group_id"] == GROUP
    finally:
        await fake.close()


async def test_proactive_poke_can_be_disabled(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(OPENER)
    try:
        async with running_bot(fake, proactive_settings(fake), store, router) as bot:
            await seed_quiet(store, age_seconds=1200)
            await bot._proactive_turn(GROUP)
            await wait_sends(fake)
            await asyncio.sleep(0.3)
            assert fake.pokes == []
    finally:
        await fake.close()
