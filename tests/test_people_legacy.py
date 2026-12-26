"""Old dossiers must still make her recognize people, without leaking rooms."""
from __future__ import annotations

import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.bot import QQBot
from app.memory.people import people_context
from tests.fakes import FakeRouter
from tests.helpers import make_settings

GROUP = 100001
XMM = 300
COVER = 301


async def make_bot(store):
    settings = make_settings(
        bot_qq=10001,
        owner_qqs="999",
        group_whitelist=str(GROUP),
        memory_associative=True,
        memory_encoder_dir="",
    )
    bot = QQBot(
        settings=settings,
        store=store,
        client=SimpleNamespace(self_id=10001),
        router=FakeRouter("好"),
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    await bot.recall.refresh()
    return bot


async def seed(store):
    now = int(time.time())
    for uid, nick, card in ((XMM, "小明(?)", "小明(?)"), (COVER, ".", ".")):
        await store.touch_member(GROUP, uid, qq_nickname=nick, card=card, ts=now)
        await store.add_message(
            message_id=uid,
            group_id=GROUP,
            user_id=uid,
            nickname=card or nick,
            content="在群里说过一句话",
            ts=now - 50,
        )
    await store.upsert_profile(
        user_id=XMM,
        group_id=GROUP,
        nickname="小明(?)",
        facts=[
            {"key": "身份", "value": "学生", "confidence": 0.9},
            {"key": "所在地", "value": "哈尔滨", "confidence": 0.9},
            {"key": "近期状态", "value": "发烧", "confidence": 0.9},
        ],
        summary="",
        last_extracted_ts=now,
        aliases=["小明(?)"],
    )
    await store.upsert_profile(
        user_id=COVER,
        group_id=GROUP,
        nickname=".",
        facts=[{"key": "身份", "value": "学生", "confidence": 0.9}],
        summary="",
        last_extracted_ts=now,
        aliases=["小蓝"],
    )


async def ask(bot, text):
    msg = SimpleNamespace(
        group_id=GROUP,
        user_id=999,
        text=text,
        raw={},
        is_reply_to_bot=False,
        reply_id=None,
        message_id=1,
        ts=int(time.time()),
        role="member",
    )
    return await people_context(
        bot, msg, [text], None, [], int(time.time()), managing=False
    )


async def test_old_profile_facts_are_still_how_she_knows_people(store):
    await seed(store)
    bot = await make_bot(store)
    try:
        _facts, _summary, others, note = await ask(bot, "小明是谁")
        text = str(others)
        assert "学生" in text
        assert "哈尔滨" in text
        assert "记得" not in text
        # A transient state is not dug up for an identity question.
        assert "发烧" not in text
        assert "没有可确认" not in note
    finally:
        await bot.recall.close()


async def test_a_card_full_stop_still_answers_to_the_known_alias(store):
    await seed(store)
    bot = await make_bot(store)
    try:
        _facts, _summary, others, note = await ask(bot, "小蓝是谁")
        assert "学生" in str(others) and "记得" not in str(others)
        assert "没有可确认" not in note
    finally:
        await bot.recall.close()


async def test_identity_question_uses_a_sourced_episode_as_normal_memory(store):
    from types import SimpleNamespace

    from app.memory.episodes import write_episodes

    now = int(time.time())
    await store.touch_member(GROUP, COVER, qq_nickname=".", card=".", ts=now)
    await store.upsert_profile(
        user_id=COVER,
        group_id=GROUP,
        nickname=".",
        facts=[],
        summary="",
        last_extracted_ts=now,
        aliases=["小蓝"],
    )
    mid, _ = await store.add_message(
        message_id=99,
        group_id=GROUP,
        user_id=COVER,
        nickname=".",
        content="下午考个试再美美打舞萌",
        ts=now - 10,
    )
    row = SimpleNamespace(
        id=mid,
        ts=now - 10,
        content="下午考个试再美美打舞萌",
        user_id=COVER,
        nickname=".",
        group_id=GROUP,
        is_bot=False,
        message_id=99,
    )
    await write_episodes(
        store,
        GROUP,
        COVER,
        {1: row},
        [{"line": 1, "kind": "event", "text": "下午考个试再美美打舞萌"}],
        blocked_keywords=[],
    )
    bot = await make_bot(store)
    try:
        _facts, _summary, others, _note = await ask(bot, "小蓝是谁")
        text = str(others)
        assert "下午考个试再美美打舞萌" in text
        assert "记得" not in text
    finally:
        await bot.recall.close()
