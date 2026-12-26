"""Isolated group-name and group-dynamics tests; no network or model calls."""

from types import SimpleNamespace

from app.memory.group_digest import asks_about_group, group_fact, match_group
from app.memory.people import people_context
from app.memory.recall import Recall
from tests.helpers import make_settings

NOW = 2000000
NAMES = "100006:示例群A|100001:示例群|100007:示例群B|100008:示例群C"
ALIASES = "100006:示例A|100007:示例B|100008:示例C"


def make(store):
    settings = make_settings(
        group_whitelist="100006,100001,100007,100008,1,2",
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
        sizes={100006: 22, 100001: 110},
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
        {100006: 0, here: 0}
        if here != 100001
        else {100006: 0, 100001: 0}
    )


async def put(store, uid, text, t=NOW - 60, room=100006, name="成员甲"):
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
    assert match_group(s, "示例A群最近在说什么") == 100006
    assert match_group(s, "示例A的分数线出来了") is None
    assert match_group(s, "示例群A") == 100006
    assert match_group(s, "示例B群里的那个") == 100007
    assert match_group(s, "示例群C在聊什么") == 100008
    assert match_group(s, "今天吃什么") is None


def test_activity_vs_person_questions():
    assert asks_about_group("示例A群最近在说什么")
    assert asks_about_group("示例A群怎么样了")
    assert asks_about_group("示例群A")
    assert not asks_about_group("示例B群里的那个是谁")
    assert not asks_about_group("示例B群里的那个")


async def test_group_digest_answers_with_real_lines(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    await put(store, 32, "我单词又背串了", name="小红")
    fact = await group_fact(bot, 100006, NOW)
    assert fact["key"] == "群动态"
    assert "你也在「示例群A」" in fact["value"] and "22 人" in fact["value"]
    assert "明天资格赛好紧张" in fact["value"] and "单词又背串了" in fact["value"]
    assert fact["value"].index("资格赛") < fact["value"].index(
        "单词"
    )  # chronological, newest last


async def test_group_question_in_a_shared_room(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    _, _, others, note = await ask(bot, "示例A群最近在说什么")
    assert others and others[0][0] == "示例群A"
    assert "明天资格赛好紧张" in str(others[0][1])
    assert note == ""


async def test_private_or_unknown_group_is_not_opened(store):
    bot = make(store)
    await put(store, 31, "私事不该外传", room=100001, name="小明")
    await put(store, 32, "示例A这边在讨论报名", room=100006, name="小红")
    _, _, others, note = await ask(bot, "示例群在聊什么", room=1)
    assert not others and "私下场合" in note
    _, _, others, note = await ask(bot, "示例A群在说什么", room=100001)
    assert others and "示例A这边在讨论报名" in str(others)
    assert "私事不该外传" not in str(others)


async def test_secret_and_blocked_lines_are_dropped(store):
    bot = make(store)
    await put(store, 31, "这件事别告诉别人哦", name="小明")
    await put(store, 32, "正常的一句群聊", name="小红")
    fact = await group_fact(bot, 100006, NOW)
    assert fact and "别告诉别人" not in fact["value"]
    assert "正常的一句群聊" in fact["value"]


async def test_ordinary_questions_do_not_hit_group_digest(store):
    bot = make(store)
    await put(store, 31, "明天资格赛好紧张", name="小明")
    _, _, others, note = await ask(bot, "今天天气怎么样")
    assert not others and note == ""
