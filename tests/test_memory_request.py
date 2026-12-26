"""Model-requested memory: raw evidence, one continuation, no generation."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

from app.batch import Burst
from app.bot import QQBot
from app.memory.episodes import write_episodes
from app.memory.recall import Hit, Recall, Result
from app.memory.request import execute_requests, parse_requests
from app.onebot import IncomingMessage
from app.prompts import parse_speak_answer
from tests.fakes import FakeRouter, text_of
from tests.helpers import make_settings

GROUP = 1
UID = 301
BOT = 10001


def msg(uid, mid, text, *, at=False):
    return IncomingMessage(
        None,
        mid,
        GROUP,
        uid,
        f"person-{uid}",
        text,
        int(time.time()),
        at,
        False,
        False,
        {},
    )


def setup(store, *answers, **kwargs):
    client = AsyncMock()
    client.self_id = BOT
    client.self_name = "bot"
    client.send_group_segments.return_value = 901
    client.group_poke.return_value = True
    settings = make_settings(
        batch_enabled=True,
        random_reply_min_gap_seconds=0,
        group_whitelist=str(GROUP),
        **kwargs,
    )
    return QQBot(
        settings=settings,
        store=store,
        client=client,
        router=FakeRouter(*answers),
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )


async def seed_person(store):
    now = int(time.time())
    await store.touch_member(
        GROUP, UID, qq_nickname="小蓝", card=".", ts=now
    )
    mid, _ = await store.add_message(
        message_id=99,
        group_id=GROUP,
        user_id=UID,
        nickname=".",
        content="下午考个试再美美打舞萌",
        ts=now - 10,
    )
    await store.upsert_profile(
        user_id=UID,
        group_id=GROUP,
        nickname=".",
        facts=[{"key": "身份", "value": "学生", "confidence": 0.9}],
        summary="",
        last_extracted_ts=now,
        aliases=["小蓝"],
    )
    row = SimpleNamespace(
        id=mid,
        ts=now - 10,
        content="下午考个试再美美打舞萌",
        user_id=UID,
        nickname=".",
        group_id=GROUP,
        is_bot=False,
        message_id=99,
    )
    await write_episodes(
        store,
        GROUP,
        UID,
        {1: row},
        [{"line": 1, "kind": "event", "text": "下午考个试再美美打舞萌"}],
        blocked_keywords=[],
    )
    return now


def test_parse_recall_accepts_list_and_bare_object():
    one = parse_speak_answer(
        '{"speak": false, "recall": [{"op": "search", "query": "小黄 六级"}]}',
        bot_name="小助手",
        max_chars=80,
    )
    assert not one.speak and not one.bodies
    assert one.recall == [{"op": "search", "query": "小黄 六级"}]
    bare = parse_speak_answer(
        '{"speak": false, "recall": {"op": "person", "name": "小蓝"}}',
        bot_name="小助手",
        max_chars=80,
    )
    assert bare.recall == [{"op": "person", "name": "小蓝"}]
    none = parse_speak_answer(
        '{"speak": true, "reason": "接个话"}', bot_name="小助手", max_chars=80
    )
    assert none.recall == []


def test_parse_requests_caps_and_drops_junk():
    requests = parse_requests(
        [
            {"op": "search", "query": "a" * 80},
            {"op": "person", "name": "小蓝"},
            {"op": "event", "query": "禁言 他"},
            {"op": "search", "query": "小黄"},
            {"op": "unknown", "query": "x"},
        ],
        max_queries=3,
    )
    assert [item["op"] for item in requests] == ["person", "event", "search"]


async def test_event_recall_reads_mute_edges(store):
    now = int(time.time())
    await store.touch_member(GROUP, 501, qq_nickname="管理员甲", card="管理员甲", ts=now)
    await store.touch_member(GROUP, UID, qq_nickname="被禁言者", card="被禁言者", ts=now)
    await store.add_edge_events(
        [
            (GROUP, 501, UID, "mute", now - 20, None),
            (GROUP, 501, BOT, "mute", now - 10, None),
        ]
    )
    settings = make_settings(
        group_whitelist=str(GROUP),
        group_names="1:组甲",
        bot_qq=BOT,
    )
    bot = SimpleNamespace(
        settings=settings,
        store=store,
        recall=SimpleNamespace(bot_id=BOT),
        tz=ZoneInfo("Asia/Shanghai"),
    )
    text, hits = await execute_requests(
        bot,
        GROUP,
        UID,
        now,
        [{"op": "event", "query": "禁言"}],
        sources={GROUP: 0},
    )
    assert hits == 2
    assert "管理员甲 禁言了 被禁言者" in text
    assert "管理员甲 禁言了 你" in text
    assert str(UID) not in text and str(BOT) not in text


async def test_search_recall_adds_related_graph_leads(store):
    now = int(time.time())
    settings = make_settings(
        group_whitelist=str(GROUP),
        group_names="1:组甲",
        memory_associative=True,
    )
    engine = SimpleNamespace(
        async_search=None,
    )

    async def search(*args, **kwargs):
        return Result(
            "evidence",
            [Hit(1, 50, GROUP, now - 10, "小黄今天考六级", "人1")],
        )

    engine.search = search
    bot = SimpleNamespace(
        settings=settings,
        store=store,
        recall=engine,
        tz=ZoneInfo("Asia/Shanghai"),
        _activation_note=AsyncMock(return_value="· 人物「相关人」（相关度 1.0）"),
    )
    text, hits = await execute_requests(
        bot,
        GROUP,
        0,
        now,
        [{"op": "search", "query": "小黄 六级"}],
        sources={GROUP: 0},
    )
    assert hits == 1
    assert "小黄今天考六级" in text
    assert "关联线索" in text and "相关人" in text


async def test_person_recall_returns_dated_facts_and_sources(store):
    now = await seed_person(store)
    settings = make_settings(group_whitelist=str(GROUP))
    bot = SimpleNamespace(
        settings=settings,
        store=store,
        recall=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    text, hits = await execute_requests(
        bot,
        GROUP,
        UID,
        now,
        [{"op": "person", "name": "小蓝"}],
        sources={GROUP: 0},
    )
    assert hits >= 2
    assert "称呼：小蓝" in text
    assert "学生" in text
    assert "下午考个试再美美打舞萌" in text
    assert str(UID) not in text


async def test_search_recall_is_cross_room_and_filters_private(store):
    now = int(time.time())
    for message_id, group, text in (
        (1, 1, "小黄今天考六级"),
        (2, 2, "小黄六级又没过"),
        (3, 3, "小黄六级在未授权群"),
        (4, 1, "小黄六级@123456789"),
        (5, 1, "我的手机号是13800138000"),
    ):
        await store.add_message(
            message_id=message_id,
            group_id=group,
            user_id=50 + message_id,
            nickname=f"人{message_id}",
            content=text,
            ts=now - 100 + message_id,
        )
    settings = make_settings(
        group_names="1:组甲|2:组乙|3:组丙",
        group_whitelist="1,2",
        memory_associative=True,
    )
    engine = Recall(store, settings, 10)
    await engine.refresh()
    try:
        bot = SimpleNamespace(
            settings=settings,
            store=store,
            recall=engine,
            tz=ZoneInfo("Asia/Shanghai"),
        )
        text, hits = await execute_requests(
            bot,
            1,
            0,
            now,
            [{"op": "search", "query": "小黄 六级"}],
            sources={1: 0, 2: 0},
        )
        assert hits >= 2
        assert "组甲" in text and "组乙" in text
        assert "组丙" not in text
        assert "123456789" not in text and "13800138000" not in text
        assert "某人" in text
    finally:
        await engine.close()


async def test_person_recall_uses_a_manually_bound_alias(store):
    now = int(time.time())
    uid = 100026
    await store.touch_member(
        GROUP, uid, qq_nickname="小红", card="菜菜园子群主", ts=now
    )
    await store.add_message(
        message_id=77,
        group_id=GROUP,
        user_id=uid,
        nickname="菜菜园子群主",
        content="今天也在催更",
        ts=now - 5,
    )
    await store.upsert_profile(
        user_id=uid,
        group_id=GROUP,
        nickname="菜菜园子群主",
        facts=[],
        summary="",
        last_extracted_ts=now,
        aliases=["小红"],
    )
    settings = make_settings(group_whitelist=str(GROUP))
    bot = SimpleNamespace(
        settings=settings,
        store=store,
        recall=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    text, hits = await execute_requests(
        bot,
        GROUP,
        UID,
        now,
        [{"op": "person", "name": "小红"}],
        sources={GROUP: 0},
    )
    assert hits == 1
    assert "小红" in text


async def test_second_recall_round_runs_when_the_first_found_nothing(store):
    await seed_person(store)
    first = '{"speak": false, "recall": [{"op": "person", "name": "不存在的人"}]}'
    second = '{"speak": false, "recall": [{"op": "search", "query": "小黄 六级"}]}'
    third = '{"speak": true}\n我查了下，还是没找到。'
    bot = setup(store, first, second, third)
    try:
        await bot._handle_burst(
            GROUP, Burst([msg(UID, 42, "你还记得那个人吗", at=True)], True)
        )
        assert len(bot.router.calls) == 3
        tail = bot.router.calls[2][-1]["content"]
        assert tail.count("【你查到的记忆】") == 2
        assert "不认识这个称呼" in tail
        assert "没有找到可确认的记录" in tail
        assert "没找到" in text_of(
            {"message": bot.client.send_group_segments.await_args.args[1]}
        )
        assert bot._recall_count == 2
    finally:
        bot.recall and await bot.recall.close()


async def test_a_third_recall_request_is_ignored(store):
    await seed_person(store)
    first = '{"speak": false, "recall": [{"op": "person", "name": "不存在"}]}'
    second = '{"speak": false, "recall": [{"op": "search", "query": "也没有"}]}'
    third = '{"speak": true, "recall": [{"op": "search", "query": "还想查"}]}\n就这样吧。'
    bot = setup(store, first, second, third)
    try:
        await bot._handle_burst(
            GROUP, Burst([msg(UID, 43, "还记得吗", at=True)], True)
        )
        assert len(bot.router.calls) == 3
        assert "还想查" not in bot.router.calls[-1][-1]["content"]
        assert bot._recall_count == 2
    finally:
        bot.recall and await bot.recall.close()


async def test_burst_uses_one_continuation_and_keeps_focus(store):
    now = await seed_person(store)
    first = '{"speak": false, "recall": [{"op": "person", "name": "小蓝"}]}'
    second = '{"speak": true}\n我记得她下午要去考试。'
    bot = setup(store, first, second)
    try:
        await bot._handle_burst(
            GROUP, Burst([msg(UID, 42, "小蓝是谁", at=True)], True)
        )
        assert len(bot.router.calls) == 2
        assert "【想不起具体的事时】" in bot.router.calls[0][0]["content"]
        second_prompt = bot.router.calls[1][-1]["content"]
        assert "【你查到的记忆】" in second_prompt
        assert "下午考个试再美美打舞萌" in second_prompt
        assert "学生" in second_prompt
        assert "考试" in text_of(
            {"message": bot.client.send_group_segments.await_args.args[1]}
        )
        assert "下午考个试" in bot._focus_text(GROUP)
        assert bot._recall_count == 1
    finally:
        bot.recall and await bot.recall.close()


async def test_recall_is_off_when_scope_excludes_the_speaker(store):
    await seed_person(store)
    first = '{"speak": false, "recall": [{"op": "person", "name": "小蓝"}]}'
    second = "我记得一点。"
    bot = setup(store, first, second, memory_recall_scope="owner")
    try:
        await bot._handle_burst(
            GROUP, Burst([msg(UID, 42, "小蓝是谁", at=True)], True)
        )
        assert all(
            "【你查到的记忆】" not in str(call) for call in bot.router.calls
        )
        assert "【想不起具体的事时】" not in bot.router.calls[0][0]["content"]
        assert bot._recall_count == 0
    finally:
        bot.recall and await bot.recall.close()


async def test_focus_expires_and_recall_has_no_daily_cap(store):
    await seed_person(store)
    bot = setup(store, "好")
    try:
        bot._set_focus(GROUP, "刚查到的记录")
        assert bot._focus_text(GROUP) == "刚查到的记录"
        bot._memory_focus[GROUP] = (time.time() - 1, "过期")
        assert bot._focus_text(GROUP) == ""
        last = SimpleNamespace(user_id=UID)
        assert bot._recall_allowed(GROUP, last, True, False)
        # A busy day must not silently switch her memory off.
        bot._recall_count = 999
        assert bot._recall_allowed(GROUP, last, True, False)
        bot._recall_count = 0
        bot.settings.memory_recall_scope = "owner"
        assert not bot._recall_allowed(GROUP, last, True, False)
    finally:
        bot.recall and await bot.recall.close()
