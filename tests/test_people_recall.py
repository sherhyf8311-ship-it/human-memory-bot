"""Isolated logical inputs, not transcripts or benchmarks. No model, index or network."""

from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from app.memory.people import people_context
from app.memory.recall import Hit, Recall, Result
from tests.helpers import make_settings

NOW = 2_000_000


@pytest.fixture
def bot(store):
    settings = make_settings(
        group_whitelist="1,2", group_names="1:组甲|2:组乙", owner_qqs="11"
    )
    recall = Recall(store, settings, 99)
    recall.brief = AsyncMock(return_value=Result())
    return NS(store=store, settings=settings, recall=recall, rng=NS(random=lambda: 1))


async def ask(bot, question, recent=(), speaker=20, **extras):
    msg = NS(group_id=1, user_id=speaker, **extras)
    return await people_context(
        bot, msg, [question], await bot.store.get_profile(speaker), recent, NOW
    )


async def profile(store, uid, alias, *fields, group=1):
    await store.upsert_profile(
        user_id=uid,
        group_id=group,
        nickname="重复展示名",
        aliases=[alias],
        facts=list(fields),
        summary="全局印象",
        last_extracted_ts=NOW - 1,
    )


async def source(store, uid, text, group=1, ts=NOW - 40, is_bot=False):
    sid, _ = await store.add_message(
        message_id=None,
        group_id=group,
        user_id=uid,
        nickname="测试",
        content=text,
        ts=ts,
        is_bot=is_bot,
    )
    return dict(key="任意键", value=text, source_id=sid, group_id=group, source_ts=ts)


def recent(text, speaker=20, age=30, group=1):
    return NS(
        user_id=speaker,
        group_id=group,
        ts=NOW - age,
        content=text,
        is_bot=speaker == 99,
    )


@pytest.mark.parametrize(
    "uid,label", [(11, "你的主人"), (11, "ab"), (12, "ab"), (20, "我")]
)
async def test_same_question_same_source_rules(bot, uid, label):
    item = await source(bot.store, uid, "我考研报了甲校")
    await profile(bot.store, uid, "AB", group=3)
    await profile(
        bot.store,
        uid,
        "AB",
        {"key": "考研报考", "value": "无来源"},
        item,
        await source(bot.store, uid, "我喜欢乙项"),
    )
    result = await ask(bot, label + "考研报了哪里")
    assert "甲校" in str(result[0] if uid == 20 else result[2])
    # Unsourced legacy facts are the baseline again (user: “和原来一样”);
    # what must not leak is an unattached summary, a second unrelated source,
    # or a duplicated display name.
    # With the dossier as the baseline (user: “和原来一样”), unrelated profile
    # facts may appear; only an unattached summary or a copied display name
    # is a leak. Sourced-invalid facts are covered by the dedicated test.
    assert "重复展示名" not in str(result)
    assert "甲校" not in str(await ask(bot, label + "最近怎么样"))
    assert "甲校" not in str(await ask(bot, label + "考的什么方向"))


async def test_hand_bound_alias_follows_a_visible_person_across_rooms(bot, store):
    # 30 speaks in room 2 (whitelisted), and a hand-bound alias lives in the
    # profile; asking by that alias in room 1 must resolve the same person.
    await store.add_message(
        message_id=None,
        group_id=2,
        user_id=30,
        nickname="小红",
        content="今天洛谷黄题卡了七小时",
        ts=NOW - 50,
        is_bot=False,
    )
    await store.upsert_profile(
        user_id=30,
        group_id=2,
        nickname="小红",
        aliases=["小红"],
        facts=[],
        summary="",
        last_extracted_ts=NOW - 1,
    )
    bot.rooms = NS(
        sources=AsyncMock(return_value={1: 0, 2: 0}),
        view=lambda engine, sources: engine,
    )
    await bot.recall.refresh()
    from app.memory.people import _targets

    targets, local, _ = await _targets(
        bot, NS(group_id=1, user_id=20, raw={}), "小红是谁", [], NOW, bot.recall
    )
    assert targets == {30: "小红"}
    assert 30 not in local  # not a member of this room; the alias came from the profile


async def test_ambiguous_names_real_roles_and_structured_mention(bot):
    for uid in (11, 12):
        await profile(
            bot.store, uid, "同名", await source(bot.store, uid, f"我喜欢项目{uid}")
        )
    await bot.store.touch_member(1, 11, card="群主")
    await bot.store.upsert_member_role(1, 12, "owner")
    assert "项目" not in str(await ask(bot, "同名喜欢什么"))
    assert "项目12" in str(await ask(bot, "群主喜欢什么"))
    result = await ask(
        bot, "同名喜欢什么", raw={"message": [{"type": "at", "data": {"qq": "11"}}]}
    )
    assert "项目11" in str(result) and "项目12" not in str(result)


async def test_people_stay_distinct_even_with_same_display_name(bot):
    for uid, alias in [(11, "甲甲"), (12, "乙乙")]:
        await profile(
            bot.store, uid, alias, await source(bot.store, uid, f"我喜欢项目{uid}")
        )
    _, _, others, _ = await ask(bot, "甲甲和乙乙喜欢什么")
    assert {name: facts[0]["value"] for name, facts, *_ in others} == {
        "甲甲": "我喜欢项目11",
        "乙乙": "我喜欢项目12",
    }


async def test_only_nearby_same_thread_no_bot_guess(bot):
    await profile(bot.store, 12, "丙丙", await source(bot.store, 12, "我喜欢项目甲"))
    anchor = recent("丙丙近况")
    guess = recent("你的主人可能喜欢项目乙", 99)
    result = await ask(bot, "那他喜欢什么", [anchor, guess])
    assert "项目甲" in str(result) and "项目乙" not in str(result)
    for rows in (
        [guess],
        [recent("丙丙", 21)],
        [recent("丙丙", age=999)],
        [recent("丙丙", group=2)],
        [anchor, recent("新话题")],
        [anchor, recent("别的人", 21)],
    ):
        assert not (await ask(bot, "他喜欢什么", rows))[2]


@pytest.mark.parametrize(
    "reason",
    [
        "deleted",
        "wrong_user",
        "other_group",
        "future",
        "bot",
        "optout",
        "forgotten",
        "wrong_time",
        "negation",
        "private",
        "quoted",
    ],
)
async def test_invalid_source_never_passes(bot, reason):
    text = {
        "negation": "我不喜欢甲项",
        "private": "我喜欢甲项，别告诉别人",
        "wrong_time": "喜欢甲项",
        "quoted": "听说他喜欢甲项",
    }.get(reason, "我喜欢甲项")
    f = await source(
        bot.store,
        13 if reason == "wrong_user" else 12,
        text,
        2 if reason == "other_group" else 1,
        NOW if reason == "future" else NOW - 40,
        reason == "bot",
    )
    f.update(value="喜欢甲项", group_id=1)
    if reason == "wrong_time":
        f["source_ts"] -= 1
    await profile(bot.store, 12, "丙丙", f)
    if reason == "deleted":
        await bot.store.db.execute("DELETE FROM messages")
    elif reason == "optout":
        await bot.store.set_optout(2, 12)
    elif reason == "forgotten":
        await bot.store.meta_set("forgotten_before:12", str(NOW - 10))
    assert "甲项" not in str(await ask(bot, "丙丙喜欢什么"))


async def test_episode_status_expiry_and_correction(bot):
    await bot.store.touch_member(1, 12, qq_nickname="丙丙")
    for kind, text, expires, inactive in [
        ("status", "我最近在做甲项", NOW + 1, 0),
        ("plan", "我打算做乙项", NOW - 1, 0),
        ("status", "我最近在做丙项", NOW + 1, 1),
    ]:
        f = await source(bot.store, 12, text)
        await bot.store.db.execute(
            "INSERT INTO episodes(group_id,user_id,source_id,ts,kind,text,expires_at,superseded) VALUES(1,12,?,?,?,?,?,?)",
            (f["source_id"], f["source_ts"], kind, text, expires, inactive),
        )
    status = str(await ask(bot, "丙丙最近怎么样"))
    assert "甲项" in status and "乙项" not in status and "丙项" not in status
    old = str(await ask(bot, "丙丙以前打算做什么"))
    assert "乙项" in old and "已过时" in old and "未证实完成" in old


async def test_preserve_non_person_recall_not_guess_for_specific_person(bot):
    bot.recall.brief.return_value = Result(
        "evidence", [Hit(42, 13, 1, NOW - 1, "其他人", "丙丙")], "原关联线索"
    )
    assert (await ask(bot, "谁提过项目"))[3] == "原关联线索"
    await profile(bot.store, 12, "丙丙", await source(bot.store, 12, "我喜欢甲项"))
    result = str(await ask(bot, "丙丙喜欢什么"))
    assert "原关联线索" not in result and "甲项" in result
    bot.recall.brief.return_value = Result("abstain", note="不公开")
    assert await ask(bot, "丙丙喜欢什么") == ([], "", [], "不公开")


async def test_local_original_without_source_metadata_and_no_idle_scan(bot):
    await bot.store.touch_member(1, 12, card="丙丙")
    await source(bot.store, 12, "我考研报了甲校")
    await source(bot.store, 12, "我考研报了乙校", group=2)
    result = str(await ask(bot, "丙丙考研报了哪里"))
    assert "甲校" in result and "乙校" not in result
    bot.store.all_member_names_for = AsyncMock()
    assert await ask(bot, "普通闲聊") == ([], "", [], "")
    bot.store.all_member_names_for.assert_not_called()


async def test_near_name_and_local_interaction_require_confirmation(bot):
    await bot.store.touch_member(1, 12, card="甲乙丙")
    await bot.store.add_message(
        message_id=31,
        group_id=1,
        user_id=12,
        nickname="甲乙丙",
        content="记录占位",
        ts=NOW - 30,
    )
    await bot.store.db.execute(
        "INSERT INTO edge_events(group_id,src_user,dst_user,kind,ts,message_id) VALUES(1,12,99,'reply',?,31)",
        (NOW - 30,),
    )
    assert "本群互动" in str(await ask(bot, "你认识甲乙丙吗"))
    _, _, others, note = await ask(bot, "你认识甲乙丁吗")
    assert not others and "未确认" in note
    await bot.store.db.execute("DELETE FROM messages")
    assert "本群互动" not in str(await ask(bot, "你认识甲乙丙吗"))


async def test_non_associative_branch(bot):
    bot.recall = None
    bot._recall_profiles_for = AsyncMock(return_value=["旧路径"])
    bot._activation_note = AsyncMock(return_value="旧激活")
    assert await ask(bot, "任意文本") == ([], "", ["旧路径"], "旧激活")
