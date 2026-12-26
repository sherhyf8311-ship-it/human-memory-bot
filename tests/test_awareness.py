from __future__ import annotations

import asyncio
import time
from collections import deque
from zoneinfo import ZoneInfo

from app.bot import QQBot
from app.prompts import build_speak_messages
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    wait_sends,
)
from tests.helpers import make_settings

FREE = 100003
NORMAL = 123456
STRICT = 100032


def bot_with(**overrides) -> QQBot:
    values = dict(
        free_group_ids=str(FREE),
        strict_group_ids=str(STRICT),
    )
    values.update(overrides)
    settings = make_settings(**values)
    return QQBot(
        settings=settings,
        store=None,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )


# ---------- group moods ----------


def test_group_moods_are_chosen_per_group():
    bot = bot_with()
    assert bot._mood(FREE) == "free"
    assert bot._mood(STRICT) == "strict"
    assert bot._mood(NORMAL) == "normal"


def test_strict_wins_if_a_group_is_listed_twice():
    bot = bot_with(free_group_ids=f"{FREE},{STRICT}")
    assert bot._mood(STRICT) == "strict"


def test_free_groups_are_wired_loose_and_isolated():
    bot = bot_with()
    free = bot._limiter_for(FREE)
    assert free is not bot._limiter_for(STRICT)
    assert free.max_per_hour == 120
    assert free.max_direct_per_hour == 150
    assert free.direct_checks_cooldowns is False

    # An ordinary group keeps the default numbers, in a limiter of its own.
    normal = bot._limiter_for(NORMAL)
    assert normal is bot._limiter_for(NORMAL)
    assert normal is not free
    assert normal.direct_checks_cooldowns is False

    # Free groups allow a much easier chime-in than normal ones.
    assert bot._chime_in_prob(FREE) > bot._chime_in_prob(NORMAL)
    assert bot._min_bot_gap(FREE) == 0


def test_ordinary_groups_do_not_share_a_budget():
    bot = bot_with(max_direct_replies_per_hour=1)
    # The first group spends its one direct answer; the second still gets its
    # own.
    assert bot._limiter_for(111).try_reserve(1, direct=True)[0] is True
    assert bot._limiter_for(111).try_reserve(2, direct=True)[0] is False
    assert bot._limiter_for(222).try_reserve(3, direct=True)[0] is True


# ---------- self awareness ----------


def test_prompt_carries_mood_and_atmosphere():
    settings = make_settings()
    messages = build_speak_messages(
        persona="你叫小助手。",
        settings=settings,
        group_id=1,
        burst_text="张三: 在吗",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        mood="free",
        atmosphere="（最近 15 分钟群里 20 条消息，其中 9 条是你说的，你说得有点多了。）",
        chime_in_prob=0.0,
    )
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "熟人小群" in system
    assert "熟人小群" not in user
    assert "9 条是你说的" in user


def test_free_mood_prompt_differs_from_strict():
    settings = make_settings()

    def system_for(mood):
        return build_speak_messages(
            persona="你叫小助手。",
            settings=settings,
            group_id=1,
            burst_text="张三: 在吗",
            directed=False,
            profile_facts=[],
            profile_summary="",
            speaker="张三",
            group_notes=[],
            recent=[],
            tz=ZoneInfo("Asia/Shanghai"),
            mood=mood,
            chime_in_prob=0.0,
        )[0]["content"]

    free = system_for("free")
    strict = system_for("strict")
    assert "随口说话" in free
    assert "尽量少说" in strict
    assert free != strict


async def test_atmosphere_notice_when_she_talks_too_much(store):
    bot = QQBot(
        settings=make_settings(
            free_group_ids=str(FREE),
            self_awareness_window_minutes=15,
            self_awareness_bot_share=0.35,
            self_awareness_min_bot_messages=4,
        ),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    now = int(time.time())
    for index in range(8):
        await store.add_message(
            message_id=index + 1,
            group_id=FREE,
            user_id=10001,
            nickname="小助手",
            content=f"我说的第{index}句",
            ts=now - index,
            is_bot=True,
        )
    for index in range(4):
        await store.add_message(
            message_id=100 + index,
            group_id=FREE,
            user_id=20000 + index,
            nickname="群友",
            content=f"群友说的第{index}句",
            ts=now - index,
            is_bot=False,
        )

    note = await bot._atmosphere_note(FREE)
    assert "8 条是你说的" in note
    assert "有点多" in note


async def test_no_atmosphere_notice_when_she_is_quiet(store):
    bot = QQBot(
        settings=make_settings(free_group_ids=str(FREE)),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    now = int(time.time())
    for index in range(10):
        await store.add_message(
            message_id=index + 1,
            group_id=FREE,
            user_id=20000 + index,
            nickname="群友",
            content=f"第{index}句",
            ts=now - index,
            is_bot=False,
        )
    await store.add_message(
        message_id=99,
        group_id=FREE,
        user_id=10001,
        nickname="小助手",
        content="我只说了一句",
        ts=now,
        is_bot=True,
    )
    assert await bot._atmosphere_note(FREE) == ""


async def test_atmosphere_ignores_a_quiet_group(store):
    bot = QQBot(
        settings=make_settings(free_group_ids=str(FREE)),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    # Two messages is too little to judge.
    await store.add_message(
        message_id=1,
        group_id=FREE,
        user_id=1,
        nickname="a",
        content="嗯",
        ts=int(time.time()),
        is_bot=False,
    )
    await store.add_message(
        message_id=2,
        group_id=FREE,
        user_id=10001,
        nickname="小助手",
        content="嗯嗯",
        ts=int(time.time()),
        is_bot=True,
    )
    assert await bot._atmosphere_note(FREE) == ""


async def test_atmosphere_uses_the_configured_window(store):
    bot = QQBot(
        settings=make_settings(
            free_group_ids=str(FREE),
            self_awareness_window_minutes=10,
            self_awareness_min_bot_messages=2,
            self_awareness_bot_share=0.3,
        ),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    now = int(time.time())
    # Old bot messages fall outside the window and must not be counted.
    for index in range(10):
        await store.add_message(
            message_id=index + 1,
            group_id=FREE,
            user_id=10001,
            nickname="小助手",
            content="很久以前说的",
            ts=now - 3600 - index,
            is_bot=True,
        )
    for index in range(3):
        await store.add_message(
            message_id=50 + index,
            group_id=FREE,
            user_id=999,
            nickname="群友",
            content="新消息",
            ts=now - index,
            is_bot=False,
        )
    assert await bot._atmosphere_note(FREE) == ""


# ---------- answers she owed are not "talking too much" ----------


def quiet_bot(store, **overrides) -> QQBot:
    return QQBot(
        settings=make_settings(free_group_ids=str(FREE), **overrides),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )


async def seed(store, humans: int, group_id: int = FREE) -> None:
    now = int(time.time())
    for index in range(humans):
        await store.add_message(
            message_id=100 + index,
            group_id=group_id,
            user_id=20000 + index,
            nickname="群友",
            content=f"群友说的第{index}句",
            ts=now - index,
            is_bot=False,
        )


async def test_poke_answers_are_not_talking_too_much(store):
    bot = quiet_bot(store)
    await seed(store, humans=2)
    # A quiet group: she was poked five times and answered every time.
    for _ in range(5):
        bot._note_own_send(FREE, False)
    assert await bot._atmosphere_note(FREE) == ""


async def test_her_own_remarks_still_count(store):
    bot = quiet_bot(store)
    await seed(store, humans=4)
    for _ in range(4):
        bot._note_own_send(FREE, True)
    note = await bot._atmosphere_note(FREE)
    assert "4 条是你说的" in note
    assert "有点多" in note


async def test_mixed_window_counts_only_her_own_remarks(store):
    bot = quiet_bot(store)
    await seed(store, humans=6)
    for _ in range(5):
        bot._note_own_send(FREE, False)
    for _ in range(1):
        bot._note_own_send(FREE, True)
    # One remark of her own among six by others is not dominating.
    assert await bot._atmosphere_note(FREE) == ""


async def test_old_sends_fall_out_of_the_window(store):
    bot = quiet_bot(store, self_awareness_window_minutes=5)
    await seed(store, humans=4)
    sends = bot._own_sends.setdefault(FREE, deque())
    old = time.time() - 10 * 60
    sends.extend([(old, True)] * 8)
    assert await bot._atmosphere_note(FREE) == ""


DECLINE = '{"speak": false, "reason": "没什么要说的"}'
ONE_BUBBLE = '{"speak": true, "reason": "想搭一句"}\n哈哈真的。'
THREE_BUBBLES = '{"speak": true, "reason": "想接话"}\n诶真的吗。\n我也是。\n太巧了。'


def burst(fake, **overrides):
    values = dict(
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


def poke_at_bot() -> dict:
    return {
        "post_type": "notice",
        "notice_type": "notify",
        "sub_type": "poke",
        "time": int(time.time()),
        "self_id": 10001,
        "group_id": 123456,
        "user_id": 10002,
        "target_id": 10001,
    }


def say(fake, index: int) -> None:
    return fake.send_event(
        group_event(
            [{"type": "text", "data": {"text": f"第{index}句，今天过得怎么样"}}],
            user_id=10002 + index,
            message_id=405 + index,
        )
    )


async def last_prompt(router) -> str:
    return router.calls[-1][1]["content"]


async def test_poke_replies_do_not_trip_the_notice(store):
    fake = FakeOneBotServer()
    await fake.start()
    # Four answers to pokes, then one ordinary burst the model declines.
    router = FakeRouter(*(["戳什么戳。"] * 4 + [DECLINE]))
    try:
        async with running_bot(
            fake,
            burst(
                fake,
                poke_enabled=True,
                poke_bot_prob=1.0,
                poke_cooldown_seconds=0,
                max_direct_replies_per_hour=100,
            ),
            store,
            router,
        ):
            for _ in range(4):
                await fake.send_event(poke_at_bot())
            await wait_sends(fake, 4)
            await say(fake, 0)
            await asyncio.sleep(0.7)

            prompt = await last_prompt(router)
            assert "有点多" not in prompt
            assert "别抢话" not in prompt
    finally:
        await fake.close()


async def test_her_own_bubbles_do_trip_the_notice(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(THREE_BUBBLES, ONE_BUBBLE, DECLINE)
    try:
        async with running_bot(fake, burst(fake), store, router):
            await say(fake, 0)
            await wait_sends(fake, 3)
            await asyncio.sleep(0.3)
            await say(fake, 1)
            await wait_sends(fake, 4)
            await asyncio.sleep(0.3)
            await say(fake, 2)
            await asyncio.sleep(0.7)

            # Four remarks of her own in a quiet group: now she is told.
            prompt = await last_prompt(router)
            assert "4 条是你说的" in prompt
            assert "有点多" in prompt
    finally:
        await fake.close()


# ---------- per-group keyword overrides ----------


def test_group_keyword_map_parsing():
    settings = make_settings(group_keyword_overrides="999:|111:月亮,鸽子|bad:x")
    assert settings.group_keyword_map == {999: [], 111: ["月亮", "鸽子"]}


def test_keyword_hit_uses_the_group_override():
    bot = bot_with(
        strict_group_ids=str(STRICT),
        group_keyword_overrides=f"{STRICT}:",
        reply_keywords="测试词,月亮",
    )
    # In the override group even a lore keyword is not a hit.
    assert bot._burst_keyword_hit(STRICT, ["测试词资讯：新版本来了"]) is False
    # Elsewhere the global list still applies.
    assert bot._burst_keyword_hit(NORMAL, ["测试词资讯：新版本来了"]) is True
    # An override group with its own list keeps those words only.
    bot = bot_with(
        strict_group_ids=str(STRICT),
        group_keyword_overrides=f"{STRICT}:小助手",
        reply_keywords="测试词,月亮",
    )
    assert bot._burst_keyword_hit(STRICT, ["月亮真圆"]) is False
    assert bot._burst_keyword_hit(STRICT, ["小助手可爱"]) is True


def test_strict_groups_get_the_lowest_chime_in():
    bot = bot_with(
        strict_group_ids=str(STRICT),
        strict_chime_in_hint_prob=0.1,
        chime_in_hint_prob=0.35,
    )
    assert bot._chime_in_prob(STRICT) == 0.1
    assert bot._chime_in_prob(NORMAL) == 0.35
    assert bot._chime_in_prob(STRICT) < bot._chime_in_prob(NORMAL)


def test_strict_mood_tells_her_to_drop_the_persona_flavor():
    settings = make_settings()
    messages = build_speak_messages(
        persona="你叫小助手。",
        settings=settings,
        group_id=STRICT,
        burst_text="张三: 一股味",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        mood="strict",
        chime_in_prob=0.0,
    )
    system = messages[0]["content"]
    # The Tongji-group complaint: persona flavor ("一股味") and self-centered
    # misreads ("是在说我吗"). The strict mood must push both back.
    assert "不端着人设腔" in system
    assert "好好回答" in system


def test_decision_rules_ban_self_referential_misreads():
    from app.prompts import DECISION_RULES

    assert "不要追问别人没说完的话" in DECISION_RULES
    assert "是在说我吗" in DECISION_RULES
