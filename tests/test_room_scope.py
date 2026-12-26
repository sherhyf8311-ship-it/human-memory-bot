"""Isolated visibility and routing tests. No network or production data."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.memory.people import people_context
from app.memory.recall import Recall
from app.memory.rooms import RoomScope
from tests.helpers import make_settings

NOW = 2000000


def roster(size):
    return [
        {"group_id": 1, "member_count": 2},
        {"group_id": 2, "member_count": size},
        {"group_id": 3, "member_count": 600},
        {"group_id": 4, "member_count": 100},
    ]


def make_bot(store, size=6):
    client = SimpleNamespace(self_id=99, call=AsyncMock(return_value=roster(size)))
    settings = make_settings(
        group_whitelist="1,2,3",
        group_names="1:小组|2:来源群|3:本群",
        owner_qqs="11",
        memory_associative=True,
    )
    return SimpleNamespace(
        settings=settings,
        client=client,
        store=store,
        rooms=RoomScope(client, store, settings),
        recall=Recall(store, settings, 99),
        rng=SimpleNamespace(random=lambda: 1),
    )


async def put(store, uid, text, t=NOW - 50, room=2, name="成员甲"):
    sid, _ = await store.add_message(
        group_id=room,
        user_id=uid,
        message_id=None,
        nickname=name,
        content=text,
        ts=t,
        is_bot=False,
    )
    return sid


async def query(bot, text, room=3):
    msg = SimpleNamespace(group_id=room, user_id=22, raw={})
    result = await people_context(bot, msg, [text], None, [], NOW, managing=True)
    return str(result)


async def test_every_whitelisted_room_shares(store):
    """Size isolation was removed at the user's request (12-13)."""
    bot = make_bot(store, 2)
    await put(store, 11, "我喜欢甲项目")
    await put(store, 11, "我喜欢乙项目", room=1)
    await put(store, 11, "我喜欢丙项目", room=4)
    await bot.recall.refresh()
    inside = await query(bot, "你的主人喜欢什么", 2)
    outside = await query(bot, "你的主人喜欢什么")
    small = await query(bot, "你的主人喜欢什么", 1)
    assert "甲项目" in inside and "乙项目" in small and "甲项目" in small
    assert "甲项目" in outside and "乙项目" in outside
    # A room outside the whitelist is still invisible everywhere.
    assert "丙项目" not in outside + small + inside


async def test_sources_and_view_are_shared(store):
    bot = make_bot(store)
    await put(store, 11, "我喜欢海边放风筝", room=1, name="仅小组称呼")
    await bot.recall.refresh()
    sources = await bot.rooms.sources(1)
    assert sources == {1: 0, 2: 0, 3: 0}
    view = bot.rooms.view(bot.recall, sources)
    assert view is bot.recall
    text = await query(bot, "谁在小组提过放风筝")
    assert "在小组" in text and "仅小组称呼" in text
    # Unknown / disallowed rooms still have no shared memory at all.
    assert await bot.rooms.sources(4) == {}


@pytest.mark.parametrize("label", ["成员甲", "你的主人"])
async def test_adjacent_short_answer_is_bound_to_the_right_person(store, label):
    bot = make_bot(store)
    await put(store, 11, "甲校")
    await put(store, 12, "成员甲考哪", NOW - 40, name="成员乙")
    await put(store, 11, "乙校", NOW - 35)
    await bot.recall.refresh()
    reply = await query(bot, label + "考研报了哪里")
    assert "乙校" in reply and "甲校" not in reply and "短答" in reply
    assert "乙校" not in await query(bot, label + "报了哪个专业")
    assert "乙校" in await query(bot, label + "考研报了哪里")


@pytest.mark.parametrize(
    "case", ["interrupted", "mismatch", "expired", "private", "duplicate", "forgotten"]
)
async def test_short_answer_rejects_ambiguity(store, case):
    bot = make_bot(store)
    await put(store, 11, "记录", NOW - 150)
    if case == "duplicate":
        await put(store, 13, "同名", NOW - 100)
    await put(
        store,
        12,
        "成员乙考哪" if case == "mismatch" else "成员甲考哪",
        NOW - 40,
        name="成员乙",
    )
    if case == "interrupted":
        await put(store, 12, "换话题", NOW - 38, name="成员乙")
    if case == "forgotten":
        await store.meta_set("forgotten_before:12", str(NOW - 39))
    await put(
        store,
        11,
        "甲校别告诉别人" if case == "private" else "甲校",
        NOW - (10 if case == "expired" else 35),
    )
    await bot.recall.refresh()
    assert "甲校" not in await query(bot, "你的主人考研报了哪里")


async def test_cross_room_explicit_secrecy_and_optout(store):
    bot = make_bot(store)
    await put(store, 11, "我喜欢甲项目，别告诉别人")
    await put(store, 11, "我喜欢乙项目")
    await bot.recall.refresh()
    text = await query(bot, "你的主人喜欢什么")
    assert "甲项目" not in text and "乙项目" in text
    await store.set_optout(2, 11)
    assert "乙项目" not in await query(bot, "你的主人喜欢什么")
