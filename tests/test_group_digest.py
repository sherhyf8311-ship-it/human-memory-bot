"""Isolated group-name and group-dynamics tests; no network or model calls."""

from types import SimpleNamespace

from app.memory.group_digest import asks_about_group, group_fact, match_group
from app.memory.people import people_context
from app.memory.recall import Recall
from tests.helpers import make_settings

NOW = 2000000
NAMES = "10002:测试群B|10001:测试群A|10004:测试群C|10003:学习交流群"
ALIASES = "10002:示例联盟|10004:示例站点|10003:学业交流"


def make(store):
    settings = make_settings(
        group_whitelist="10002,10001,10004,10003,1,2",
        group_names=NAMES,
        memory_group_aliases=ALIASES,
        owner_qqs="11",
        memory_associative=True,
    )
    client = SimpleNamespace(self_id=99)
    recall = Recall(store, settings, 99)
    rooms = SimpleNamespace(
        sources=lambda here: _sources(here),
        view=lambda engine, sources: engine,
        sizes={10002: 22, 10001: 110},
    )
    return SimpleNamespace(
        settings=settings,
        store=store,
        recall=recall,
        rooms=rooms,
        client=client,
        rng=SimpleNamespace(random=lambda: 1),
    )


async def _sources(here):
    return (
        {10002: 0, here: 0}
        if here != 10001
        else {10002: 0, 10001: 0}
    )


async def put(store, uid, text, t=NOW - 60, room=10002, name="成员甲"):
    await store.add_message(
        group_id=room,
        user_id=uid,
        message_id=None,
        nickname=name,
        content=text,
        ts=t,
        is_bot=False,
    )


async def ask(bot, text, room=1):
    msg = SimpleNamespace(group_id=room, user_id=22, raw={})
    return await people_context(bot, msg, [text], None, [], NOW, managing=True)


def test_short_names_and_aliases():
    s = make_settings(group_names=NAMES, memory_group_aliases=ALIASES)
    assert match_group(s, "测试群B最近在说什么") == 10002
    assert match_group(s, "示例联盟的分数线出来了") is None
    assert match_group(s, "示例联盟考研群") == 10002
    assert match_group(s, "示例站点群里的那个") == 10004
    assert match_group(s, "学习交流群在聊什么") == 10003
    assert match_group(s, "今天吃什么") is None


def test_activity_vs_person_questions():
    assert asks_about_group("测试群B最近在说什么")
    assert asks_about_group("测试群B怎么样了")
    assert asks_about_group("示例联盟考研群")
    assert not asks_about_group("示例站点群里的那个是谁")
    assert not asks_about_group("示例站点群里的那个")


async def test_group_digest_answers_with_real_lines(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    await put(store, 32, "我单词又背串了", name="小红")
    fact = await group_fact(bot, 10002, NOW)
    assert fact["key"] == "群动态"
    assert "你也在「测试群B」" in fact["value"] and "22 人" in fact["value"]
    assert "明天资格赛好紧张" in fact["value"] and "单词又背串了" in fact["value"]
    assert fact["value"].index("资格赛") < fact["value"].index(
        "单词"
    )  # chronological, newest last


async def test_group_question_in_a_shared_room(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    _, _, others, note = await ask(bot, "测试群B最近在说什么")
    assert others and others[0][0] == "测试群B"
    assert "明天资格赛好紧张" in str(others[0][1])
    assert note == ""


async def test_private_or_unknown_group_is_not_opened(store):
    bot = make(store)
    await put(store, 31, "私事不该外传", room=10001, name="小明")
    await put(store, 32, "示例联盟这边在讨论报名", room=10002, name="小红")
    _, _, others, note = await ask(bot, "测试群A在聊什么", room=1)
    assert not others and "私下场合" in note
    _, _, others, note = await ask(bot, "测试群B在说什么", room=10001)
    assert others and "示例联盟这边在讨论报名" in str(others)
    assert "私事不该外传" not in str(others)


async def test_secret_and_blocked_lines_are_dropped(store):
    bot = make(store)
    await put(store, 31, "这件事别告诉别人哦", name="小明")
    await put(store, 32, "正常的一句群聊", name="小红")
    fact = await group_fact(bot, 10002, NOW)
    assert fact and "别告诉别人" not in fact["value"]
    assert "正常的一句群聊" in fact["value"]


async def test_ordinary_questions_do_not_hit_group_digest(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    _, _, others, note = await ask(bot, "今天天气怎么样")
    assert not others and note == ""
