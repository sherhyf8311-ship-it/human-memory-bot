from __future__ import annotations

import asyncio

from app.bot import QQBot
from app.onebot import IncomingMessage
from app.ratelimit import RateLimiter
from app.safety import has_meaningful_text
from tests.fakes import FakeOneBotServer, FakeRouter, group_event, text_of, wait_sends
from tests.helpers import make_settings
from zoneinfo import ZoneInfo

STRICT_GROUP = 100032
OPEN_GROUP = 123456


# ---------- bare mentions ----------


def test_has_meaningful_text_rejects_bare_mentions():
    assert has_meaningful_text("你在吗") is True
    assert has_meaningful_text("查询触发概率") is True
    # Nothing but a placeholder or punctuation is not a request.
    assert has_meaningful_text("") is False
    assert has_meaningful_text("@") is False
    assert has_meaningful_text("@   ") is False
    assert has_meaningful_text("[图片]") is False
    assert has_meaningful_text("[表情包:滑稽]") is False
    assert has_meaningful_text("[表情包] [图片]") is False
    assert has_meaningful_text("[非文本消息]") is False
    assert has_meaningful_text("。。。！？") is False
    # A sticker plus words is still a request.
    assert has_meaningful_text("[表情包:滑稽]这是什么") is True


# ---------- limiter behaviour ----------


def test_strict_limiter_still_lets_mentions_through_cooldowns():
    now = [1000.0]
    limiter = RateLimiter(
        global_cooldown=20,
        per_user_cooldown=120,
        max_per_hour=10,
        max_direct_per_hour=60,
        # Mentions are never cooled down, even in a strict group.
        direct_checks_cooldowns=False,
        clock=lambda: now[0],
    )
    assert limiter.try_reserve(1, direct=True) == (True, "ok")
    # The same person mentioning again right away still gets an answer.
    assert limiter.try_reserve(1, direct=True) == (True, "ok")
    # A different person too, even inside the global gap.
    assert limiter.try_reserve(2, direct=True) == (True, "ok")
    # The cooldowns still apply to non-direct (background) replies.
    assert limiter.try_reserve(3) == (False, "global_cooldown")


def test_default_limiter_still_lets_mentions_bypass_cooldowns(settings):
    limiter = RateLimiter(
        global_cooldown=60,
        per_user_cooldown=600,
        max_per_hour=10,
        max_direct_per_hour=15,
    )
    assert limiter.try_reserve(1, direct=True) == (True, "ok")
    # Unchanged behaviour for every group that is not strict.
    assert limiter.try_reserve(1, direct=True) == (True, "ok")


def test_strict_group_budget_is_separate_from_other_groups():
    bot = QQBot(
        settings=make_settings(
            strict_group_ids=str(STRICT_GROUP),
            strict_max_direct_replies_per_hour=2,
            strict_per_user_cooldown_seconds=0,
            strict_reply_cooldown_seconds=0,
            max_replies_per_hour=100,
            max_direct_replies_per_hour=100,
        ),
        store=None,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    strict = bot._limiter_for(STRICT_GROUP)
    assert bot._limiter_for(STRICT_GROUP) is strict, "one limiter per strict group"

    # Exhaust the strict group's direct budget.
    assert strict.try_reserve(1, direct=True)[0] is True
    assert strict.try_reserve(2, direct=True)[0] is True
    assert strict.try_reserve(3, direct=True) == (False, "direct_hourly_limit")

    # Other groups keep their own limiter and its full budget.
    other = bot._limiter_for(OPEN_GROUP)
    assert other is bot._limiter_for(OPEN_GROUP)
    assert other is not strict
    assert other.max_direct_per_hour == 100
    assert other.try_reserve(9, direct=True)[0] is True


# ---------- end to end ----------


def strict_settings(fake, **overrides):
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
        strict_group_ids=str(STRICT_GROUP),
        strict_per_user_cooldown_seconds=600,
        strict_max_replies_per_hour=100,
        strict_max_direct_replies_per_hour=100,
        strict_reply_cooldown_seconds=0,
    )
    values.update(overrides)
    return make_settings(
        bot_qq=10001,
        onebot_ws_url=f"ws://127.0.0.1:{fake.port}",
        max_message_age_seconds=99999,
        **values,
    )


async def test_bare_mention_is_answered_in_a_strict_group(store):
    """Being @-ed always earns an answer, even with no text attached."""
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n嗯？')
    try:
        from tests.fakes import running_bot

        async with running_bot(fake, strict_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " "}},
                    ],
                    group_id=STRICT_GROUP,
                    message_id=1001,
                )
            )
            sent = await wait_sends(fake)
            assert len(sent) == 1
            assert "嗯？" in text_of(sent[0])
    finally:
        await fake.close()


async def test_bare_mention_can_be_suppressed_by_the_old_switch(store):
    """STRICT_REQUIRE_TEXT_FOR_DIRECT=1 restores the 'empty @ is not a call' rule."""
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": false, "reason": "空@"}')
    try:
        from tests.fakes import running_bot

        async with running_bot(
            fake,
            strict_settings(fake, strict_require_text_for_direct=True),
            store,
            router,
        ):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " "}},
                    ],
                    group_id=STRICT_GROUP,
                    message_id=1003,
                )
            )
            await asyncio.sleep(0.5)
            assert fake.received == []
    finally:
        await fake.close()


async def test_bare_mention_still_answers_in_other_groups(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": false}', "在的。")
    try:
        from tests.fakes import running_bot

        async with running_bot(
            fake,
            strict_settings(
                fake, strict_group_ids="", batch_direct_debounce_seconds=0.05
            ),
            store,
            router,
        ):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " "}},
                    ],
                    group_id=OPEN_GROUP,
                    message_id=1002,
                )
            )
            sent = await wait_sends(fake)
            assert text_of(sent[0]) == "在的。"
    finally:
        await fake.close()


async def test_every_mention_is_answered_in_a_strict_group(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n在呢。\n还有一句。')
    try:
        from tests.fakes import running_bot

        async with running_bot(fake, strict_settings(fake), store, router):
            for index in range(3):
                await fake.send_event(
                    group_event(
                        [
                            {"type": "at", "data": {"qq": "10001"}},
                            {"type": "text", "data": {"text": f" 第{index}次叫你"}},
                        ],
                        group_id=STRICT_GROUP,
                        user_id=555,
                        message_id=1100 + index,
                    )
                )
                await asyncio.sleep(0.3)
            # All three mentions are answered, even from the same person with
            # no cooldown between them.
            assert len(fake.received) == 3
            # But each answer is a single short message, not a burst.
            assert all(len(item["message"]) == 2 for item in fake.received)
    finally:
        await fake.close()


async def test_a_different_person_gets_through_after_the_global_gap(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n在呢。')
    try:
        from tests.fakes import running_bot

        async with running_bot(
            fake,
            strict_settings(fake, strict_reply_cooldown_seconds=0),
            store,
            router,
        ):
            for index, user in enumerate((555, 666, 777)):
                await fake.send_event(
                    group_event(
                        [
                            {"type": "at", "data": {"qq": "10001"}},
                            {
                                "type": "text",
                                "data": {"text": f" 我是{user}，叫你一下"},
                            },
                        ],
                        group_id=STRICT_GROUP,
                        user_id=user,
                        message_id=1200 + index,
                    )
                )
                await asyncio.sleep(0.3)
            # Different people are not blocked by the per-user cooldown.
            assert len(fake.received) == 3
    finally:
        await fake.close()


async def test_strict_group_hourly_cap_does_not_starve_other_groups(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n在呢。')
    try:
        from tests.fakes import running_bot

        async with running_bot(
            fake,
            strict_settings(
                fake,
                strict_reply_cooldown_seconds=0,
                strict_per_user_cooldown_seconds=0,
                # A deliberately tiny flood valve for this test.
                strict_max_direct_replies_per_hour=2,
                max_direct_replies_per_hour=100,
            ),
            store,
            router,
        ):
            for index in range(4):
                await fake.send_event(
                    group_event(
                        [
                            {"type": "at", "data": {"qq": "10001"}},
                            {"type": "text", "data": {"text": f" 第{index}问"}},
                        ],
                        group_id=STRICT_GROUP,
                        user_id=900 + index,
                        message_id=1300 + index,
                    )
                )
                await asyncio.sleep(0.2)
            assert len(fake.received) == 2, "strict group stops at its own cap"

            # The other group still has the full default budget.
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 别的群问一句"}},
                    ],
                    group_id=OPEN_GROUP,
                    user_id=950,
                    message_id=1400,
                )
            )
            sent = await wait_sends(fake, 3)
            assert len(sent) == 3
            assert "在呢。" in text_of(sent[-1])
    finally:
        await fake.close()
