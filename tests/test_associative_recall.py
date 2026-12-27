"""Offline invariants. No chat fixtures are inserted in the graph or used as benchmarks."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.memory.recall import Recall, Hit, Result, permitted, tokens
from tests.helpers import make_settings


def make_engine(store):
    return Recall(
        store,
        make_settings(
            group_names="1:组甲|2:组乙|3:组丙",
            group_whitelist="1,2",
            memory_group_aliases="2:旧乙",
            memory_associative=True,
        ),
        10,
    )


@pytest.mark.parametrize(
    "text,context,expected",
    [
        ("组乙", [], 2),
        ("旧乙", [], 2),
        ("另一个群", ["组乙"], 2),
        ("另一个群", [], None),
        ("组甲 组乙", [], None),
        ("组丙", [], None),
        ("本群", [], 1),
    ],
)
def test_scope(store, text, context, expected):
    assert make_engine(store).scope(1, text, context) == expected


async def test_no_future_alias_or_wrong_room(store):
    engine = make_engine(store)
    engine.aliases[11][(1, "昵称甲")] = (100, 12)
    engine.updated = time.monotonic()
    assert not (await engine.search(1, 0, "昵称甲是谁", now=99)).hits
    assert (await engine.search(1, 0, "昵称甲是谁", now=101)).hits[0].uid == 11
    assert (
        await engine.brief(2, 0, "组乙的昵称甲是谁", [], before=101)
    ).decision == "clarify"
    engine.aliases[12][(1, "昵称甲")] = (100, 13)
    assert (await engine.search(1, 0, "昵称甲是谁", now=101)).decision == "clarify"


async def test_followup_never_for_wrong_author_or_room_or_future(store):
    engine = make_engine(store)
    engine.records[1] = Hit(1, 12, 1, 100, "计划", "昵称甲", "plan", False, 86400)
    engine.speakers[12] = [1]
    for gid, uid, now in [
        (2, 12, 30000),
        (1, 13, 30000),
        (1, 12, 50),
        (1, 12, 1000),
        (1, 12, 90000),
    ]:
        assert not (await engine.search(gid, uid, "", now=now, follow=True)).hits
    assert (await engine.search(1, 12, "", now=30000, follow=True)).decision == "follow"
    await store.db.execute("INSERT INTO followup_offers VALUES(1,1,12,29000)")
    assert not (await engine.search(1, 12, "", now=30000, follow=True)).hits


@pytest.mark.parametrize(
    "term",
    ["血压", "马甲", "个人电话", "密码", "123456789", "住址", "恋爱", "不要告诉别人"],
)
def test_no_private_topics(term):
    assert not permitted(term)


async def test_deleted_evidence_does_not_reach_prompt(store):
    engine = make_engine(store)
    engine.updated = time.monotonic()
    engine.search = AsyncMock(
        return_value=Result("identity", [Hit(12, 9, 1, 100, "称呼", "昵称甲")])
    )
    result = await engine.brief(1, 0, "", [])
    assert not result.hits and "昵称甲" not in result.note


async def test_optout_clears_derivatives_and_rejects_stale_portrait(store):
    engine = make_engine(store)
    await store.db.execute(
        "INSERT INTO memory_impressions(user_id,impression) VALUES(12,'旧印象')"
    )
    await store.db.execute("INSERT INTO followup_offers VALUES(1,1,12,300)")
    profile = SimpleNamespace(group_ids=[1], facts=[])
    assert (await engine.portrait(12, profile, "", 1))[1] == "旧印象"
    await store.delete_user_data(1, 12)
    assert (await engine.portrait(12, profile, "", 2)) == ([], "")
    for table in ("memory_impressions", "followup_offers"):
        assert not await store.db.execute_fetchall(f"SELECT 1 FROM {table}")
    await engine.refresh()
    assert not engine.docs
    await engine.close()


def test_normalize_query():
    assert tokens("ＫＴＶ") == tokens("ktv") == {"ktv"}


def test_version_tokens_keep_the_version():
    assert {"gpt-6.3", "gpt63"} <= tokens("GPT-6.3")
    assert "6.3" in tokens("6.3 什么时候发布")
    assert "i5-6300u" in tokens("还在用 i5-6300u")
    assert "gpt-6.3" in tokens("ＧＰＴ－６.３")


async def test_specific_version_is_found_and_names_other_rooms(store):
    now = int(time.time())
    await store.add_message(
        message_id=1,
        group_id=1,
        user_id=51,
        nickname="甲",
        content="我用 gpt-6.3 写了个网页",
        ts=now - 1000,
    )
    await store.add_message(
        message_id=2,
        group_id=2,
        user_id=52,
        nickname="乙",
        content="恶魔妹妹天天催 GPT-6.3 发布",
        ts=now - 900,
    )
    await store.add_message(
        message_id=3,
        group_id=3,
        user_id=53,
        nickname="丙",
        content="今天天气不错",
        ts=now - 800,
    )
    settings = make_settings(
        group_names="1:组甲|2:组乙|3:组丙",
        group_whitelist="1,2,3",
        memory_associative=True,
    )
    engine = Recall(store, settings, 10)
    await engine.refresh()
    try:
        local = await engine.brief(1, 0, "gpt-6.3 出了吗", [], before=now)
        assert local.hits and "gpt-6.3" in local.hits[0].text
        other = await engine.brief(3, 0, "6.3 什么时候发布", [], before=now)
        assert other.decision == "insufficient"
        assert "组甲" in other.note and "组乙" in other.note
        assert "恶魔妹妹" not in other.note and "网页" not in other.note
        generic = await engine.brief(3, 0, "？！", [], before=now)
        assert generic.hits == []
    finally:
        await engine.close()


async def test_who_talks_about_a_version_in_a_named_room(store):
    now = int(time.time())
    await store.add_message(
        message_id=11,
        group_id=2,
        user_id=61,
        nickname="乙",
        content="6.3 什么时候发布啊",
        ts=now - 300,
    )
    await store.add_message(
        message_id=12,
        group_id=2,
        user_id=61,
        nickname="乙",
        content="6.3 真的会降智吗",
        ts=now - 200,
    )
    await store.add_message(
        message_id=13,
        group_id=2,
        user_id=62,
        nickname="丙",
        content="6.3 还没用上",
        ts=now - 100,
    )
    settings = make_settings(
        group_names="1:组甲|2:组乙", group_whitelist="1,2", memory_associative=True
    )
    engine = Recall(store, settings, 10)
    await engine.refresh()
    try:
        out = await engine.brief(1, 0, "组乙谁在等6.3？", [], before=now)
        assert out.decision == "evidence"
        assert "乙" in out.note and "2次" in out.note
        assert "不代表在等" in out.note
        assert "什么时候发布" not in out.note  # a count, not a quote
    finally:
        await engine.close()
