from __future__ import annotations

import asyncio
import time

import pytest

from app.memory.db import ProfileRow
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    wait_sends,
)


# ---------- storage ----------


async def test_member_roles_roundtrip(store):
    await store.upsert_member_role(100011, 100016, "owner", 100)
    await store.upsert_member_role(100011, 100012, "admin", 100)
    await store.upsert_member_role(100011, 100021, "member", 100)
    assert await store.role_of(100011, 100016) == "owner"
    assert await store.role_of(100011, 100012) == "admin"
    assert await store.role_of(100011, 999) == ""
    roles = await store.member_roles_for(100011)
    assert roles[100016] == "owner"
    assert roles[100012] == "admin"


async def test_edges_accumulate_weight(store):
    await store.add_edge(1, 100, 200, "at", 100)
    await store.add_edge(1, 100, 200, "at", 200)
    await store.add_edge(1, 100, 200, "reply", 300)
    assert (await store.edge_of(1, 100, 200, "at"))["weight"] == 2
    assert (await store.edge_of(1, 100, 200, "reply"))["weight"] == 1
    assert await store.edge_of(2, 100, 200, "at") is None


async def test_message_owner_resolves_reply_target(store):
    await store.add_message(
        message_id=555,
        group_id=1,
        user_id=777,
        nickname="a",
        content="hi",
        ts=100,
    )
    assert await store.message_owner(1, 555) == 777
    assert await store.message_owner(1, 556) is None


# ---------- e2e: role + edges from real events ----------


def graph_settings(fake, **overrides):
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
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


async def test_message_role_is_recorded(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": false, "reason": "无感"}')
    try:
        async with running_bot(fake, graph_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "我是群主"}}],
                    user_id=100016,
                    nickname="小甜",
                    message_id=901,
                    role="owner",
                )
            )
            await asyncio.sleep(0.4)
            assert await store.role_of(123456, 100016) == "owner"
    finally:
        await fake.close()


async def test_reply_creates_an_edge(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": false, "reason": "无感"}')
    try:
        async with running_bot(fake, graph_settings(fake), store, router):
            # user 300 speaks; its message_id is 555
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今晚打比赛吗"}}],
                    user_id=300,
                    nickname="A",
                    message_id=555,
                )
            )
            await asyncio.sleep(0.3)
            # user 301 replies to it
            await fake.send_event(
                group_event(
                    [
                        {"type": "reply", "data": {"id": "555"}},
                        {"type": "text", "data": {"text": "打"}},
                    ],
                    user_id=301,
                    nickname="B",
                    message_id=556,
                )
            )
            await asyncio.sleep(0.4)
            assert (await store.edge_of(123456, 301, 300, "reply"))["weight"] == 1
    finally:
        await fake.close()


# ---------- recall: role facts and 群主是谁 ----------


def test_owner_question_answers_from_the_role_graph():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100016,
                    nickname="小甜",
                    facts=[],
                    summary="群主本人",
                    last_extracted_ts=1,
                    group_ids=[100011],
                    aliases=["小甜"],
                )
            ]

        async def member_roles_for(self, group_id):
            return {100016: "owner", 999: "admin"}

        async def member_names_for(self, group_id, user_id):
            return ("小甜", "", [])

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(
        bot._recall_profiles_for(["群主是谁"], exclude_user_id=0, group_id=100011)
    )
    assert others, "the owner question must recall someone now"
    nick, facts, summary, note = others[0]
    assert nick == "小甜"
    assert any(f.get("key") == "群身份" and f.get("value") == "群主" for f in facts)


def test_speaker_facts_mark_the_owner():
    from app.bot import QQBot
    from app.onebot import IncomingMessage

    msg = IncomingMessage(
        db_id=None,
        message_id=1,
        group_id=1,
        user_id=2,
        nickname="x",
        text="hi",
        ts=1,
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
        card="",
        qq_nickname="",
        role="owner",
    )
    facts = QQBot._speaker_facts(msg, None, "owner")
    assert any(f.get("key") == "群身份" and f.get("value") == "群主" for f in facts)
    facts = QQBot._speaker_facts(msg, None, "")
    assert not any(f.get("key") == "群身份" for f in facts)


# ---------- phase 2: LLM relation edges ----------


def test_parse_extract_result_keeps_valid_relations():
    from app.memory.parse import parse_extract_result

    parsed = parse_extract_result(
        '{"facts":[{"key":"爱好","value":"猫"}],'
        '"relations":[{"from":"阿甲","rel":"同学","to":"阿乙","confidence":0.9},'
        '{"from":"阿甲","rel":"管理","to":"阿乙","confidence":0.9},'
        '{"from":"阿甲","rel":"朋友","to":"阿甲","confidence":0.9}],'
        '"summary":"s"}'
    )
    facts, summary, relations, entities = parsed
    assert summary == "s"
    labels = [(r["from"], r["rel"], r["to"]) for r in relations]
    assert labels == [("阿甲", "同学", "阿乙")]


async def test_extractor_writes_relation_edges(store):
    from zoneinfo import ZoneInfo
    from tests.helpers import make_settings

    await store.touch_member(1, 300, qq_nickname="阿甲", card="", ts=50)
    await store.touch_member(1, 301, qq_nickname="阿乙", card="", ts=50)
    for i, text in enumerate(("我", "和", "阿乙", "是", "同学")):
        await store.add_message(
            message_id=800 + i,
            group_id=1,
            user_id=300,
            nickname="阿甲",
            content=f"{text} {i}",
            ts=100 + i,
        )

    class RelationRouter:
        async def chat(self, messages, **kwargs):
            class Reply:
                text = (
                    '{"facts":[],"summary":"",'
                    '"relations":[{"from":"阿甲","rel":"同学","to":"阿乙","confidence":0.9}]}'
                )
                provider = "fake"
                prompt_tokens = 1
                completion_tokens = 1

            return Reply()

    from app.memory.extractor import MemoryExtractor

    extractor = MemoryExtractor(
        store, RelationRouter(), make_settings(), ZoneInfo("Asia/Shanghai")
    )
    got = await extractor.extract_user(1, 300, min_messages=1)
    assert got is True
    assert (await store.edge_of(1, 300, 301, "rel:同学"))["weight"] == 1


def test_recalled_person_carries_relation_facts():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=300,
                    nickname="阿甲",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["阿甲"],
                )
            ]

        async def relations_for(self, group_id, user_id, limit=5):
            return [{"other": 301, "label": "同学", "weight": 3}]

        async def member_names_for(self, group_id, user_id):
            return ("阿乙", "", [])

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(bot._recall_profiles_for(["阿甲在吗"], 0, 1))
    assert others
    facts = others[0][1]
    assert any(f.get("key") == "关系" and "阿乙" in f["value"] for f in facts)


def test_relation_labels_are_normalized():
    from app.memory.parse import parse_extract_result

    parsed = parse_extract_result(
        '{"facts":[],"summary":"",'
        '"relations":[{"from":"甲","rel":"高中同学","to":"乙","confidence":0.9},'
        '{"from":"甲","rel":"好兄弟","to":"丙","confidence":0.9},'
        '{"from":"甲","rel":"同事","to":"丁","confidence":0.9}]}'
    )
    _facts, _summary, relations, _entities = parsed
    labels = {(r["to"], r["rel"]) for r in relations}
    assert labels == {("乙", "同学"), ("丙", "亲属"), ("丁", "同事")}


async def test_top_partners_counts_at_and_reply(store):
    await store.add_edge(1, 300, 301, "at", 100)
    await store.add_edge(1, 301, 300, "reply", 200)
    await store.add_edge(1, 300, 301, "rel:同学", 300)  # relations don't count
    await store.add_edge(1, 300, 302, "at", 400)
    tops = await store.top_partners(1, 300, 2)
    assert tops[0]["other"] == 301 and tops[0]["count"] == 2
    assert tops[1]["other"] == 302 and tops[1]["count"] == 1


def test_recalled_person_carries_interaction_facts():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=300,
                    nickname="阿甲",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["阿甲"],
                )
            ]

        async def relations_for(self, group_id, user_id, limit=5):
            return []

        async def top_partners(self, group_id, user_id, limit=2):
            return [{"other": 301, "count": 7}]

        async def member_names_for(self, group_id, user_id):
            return ("阿乙", "", [])

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(bot._recall_profiles_for(["阿甲在吗"], 0, 1))
    facts = others[0][1]
    assert any(f.get("key") == "互动" and "阿乙" in f["value"] for f in facts)


async def test_notice_events_make_edges(store):
    from app.onebot import IncomingMessage  # noqa: F401
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeClient:
        self_id = 10001

    bot = QQBot(
        settings=make_settings(),
        store=store,
        router=None,
        client=FakeClient(),
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    await bot._handle_notice(
        {
            "post_type": "notice",
            "notice_type": "group_ban",
            "sub_type": "ban",
            "group_id": 1,
            "operator_id": 900,
            "user_id": 301,
        }
    )
    await bot._handle_notice(
        {
            "post_type": "notice",
            "notice_type": "group_ban",
            "sub_type": "lift_ban",
            "group_id": 1,
            "operator_id": 900,
            "user_id": 301,
        }
    )
    await bot._handle_notice(
        {
            "post_type": "notice",
            "notice_type": "group_decrease",
            "sub_type": "kick",
            "group_id": 1,
            "operator_id": 900,
            "user_id": 302,
        }
    )
    await bot._handle_notice(
        {
            "post_type": "notice",
            "notice_type": "group_recall",
            "group_id": 1,
            "operator_id": 900,
            "user_id": 303,
        }
    )
    assert (await store.edge_of(1, 900, 301, "mute"))["weight"] == 1
    assert (await store.edge_of(1, 900, 301, "unmute"))["weight"] == 1
    assert (await store.edge_of(1, 900, 302, "kick"))["weight"] == 1
    assert (await store.edge_of(1, 900, 303, "recall"))["weight"] == 1


async def test_pokes_between_members_make_edges(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯？")
    settings = e2e_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=0.0,
        poke_other_prob=0.0,
        poke_cooldown_seconds=0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "notify",
                    "sub_type": "poke",
                    "time": 1796900000,
                    "self_id": 10001,
                    "group_id": 123456,
                    "user_id": 301,
                    "target_id": 302,
                }
            )
            await asyncio.sleep(0.4)
            assert (await store.edge_of(123456, 301, 302, "poke"))["weight"] == 1
    finally:
        await fake.close()


def test_parse_entities_filters_noise():
    from app.memory.parse import parse_extract_result

    parsed = parse_extract_result(
        '{"facts":[],"summary":"",'
        '"entities":[{"name":"南昌区域赛","kind":"事件"},'
        '{"name":"比赛","kind":"事件"},'  # too generic? kept (len>=2) but kind ok
        '{"name":"K","kind":"地点"}],'  # too short -> dropped
        '"relations":[]}'
    )
    facts, summary, relations, entities = parsed
    names = [e["name"] for e in entities]
    assert "南昌区域赛" in names and "K" not in names


async def test_extractor_writes_person_entity_edges(store):
    from zoneinfo import ZoneInfo
    from tests.helpers import make_settings

    await store.touch_member(1, 300, qq_nickname="阿甲", card="", ts=50)
    for i in range(3):
        await store.add_message(
            message_id=900 + i,
            group_id=1,
            user_id=300,
            nickname="阿甲",
            content=f"我要去南昌区域赛 {i}",
            ts=200 + i,
        )

    class EntityRouter:
        async def chat(self, messages, **kwargs):
            class Reply:
                text = (
                    '{"facts":[],"summary":"",'
                    '"relations":[],'
                    '"entities":[{"name":"南昌区域赛","kind":"事件"}]}'
                )
                provider = "fake"
                prompt_tokens = 1
                completion_tokens = 1

            return Reply()

    from app.memory.extractor import MemoryExtractor

    extractor = MemoryExtractor(
        store, EntityRouter(), make_settings(), ZoneInfo("Asia/Shanghai")
    )
    assert await extractor.extract_user(1, 300, min_messages=1) is True
    topics = await store.entities_for(1, 300)
    assert topics and topics[0]["name"] == "南昌区域赛"


def test_recalled_person_carries_topic_facts_and_entity_question_works():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=300,
                    nickname="阿甲",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[1],
                    aliases=["阿甲"],
                )
            ]

        async def relations_for(self, group_id, user_id, limit=5):
            return []

        async def top_partners(self, group_id, user_id, limit=2):
            return []

        async def entities_for(self, group_id, user_id, limit=3):
            return [{"name": "南昌区域赛", "kind": "事件", "weight": 2}]

        async def group_entities(self, group_id, limit=300):
            return [{"id": 7, "name": "南昌区域赛", "kind": "事件"}]

        async def entity_people(self, group_id, entity_id, limit=3):
            return [{"user_id": 300, "weight": 2}]

        async def member_names_for(self, group_id, user_id):
            return ("阿甲", "", [])

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(bot._recall_profiles_for(["阿甲在吗"], 0, 1))
    facts = others[0][1]
    assert any(f.get("key") == "关注" and "南昌区域赛" in f["value"] for f in facts)

    others = asyncio.run(bot._recall_profiles_for(["南昌区域赛是谁去的"], 0, 1))
    assert others and others[0][0] == "阿甲"
    assert any(f.get("key") == "关联" for f in others[0][1])


def test_group_topic_and_group_list_questions():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=300,
                    nickname="阿甲",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[1, 2],
                    aliases=["阿甲"],
                )
            ]

        async def relations_for(self, group_id, user_id, limit=5):
            return []

        async def top_partners(self, group_id, user_id, limit=2):
            return []

        async def entities_for(self, group_id, user_id, limit=3):
            return []

        async def group_entities(self, group_id, limit=300):
            return []

        async def entity_people(self, group_id, entity_id, limit=3):
            return []

        async def group_topic_entities(self, group_id, limit=5):
            return [{"name": "南昌区域赛", "count": 4}]

        async def member_names_for(self, group_id, user_id):
            return ("阿甲", "", [])

    settings = make_settings(group_names="1:测试群|2:二群")
    bot = QQBot(
        settings=settings,
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(bot._recall_profiles_for(["阿甲在哪些群"], 0, 1))
    facts = others[0][1]
    assert any(f.get("key") == "群" and "测试群" in f["value"] for f in facts)

    others = asyncio.run(bot._recall_profiles_for(["群里都在聊什么"], 0, 1))
    assert others and any(f.get("key") == "群话题" for f in others[0][1])


async def test_voice_message_gets_a_text_reply(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true, "reason": "接一句"}\n语音听不到，打字说吧。')
    voice_calls = {"n": 0}
    try:
        async with running_bot(fake, graph_settings(fake), store, router) as bot:

            async def spy_voice(*args, **kwargs):
                voice_calls["n"] += 1
                return None

            bot._try_send_voice = spy_voice
            await fake.send_event(
                group_event(
                    [{"type": "record", "data": {"file": "x.amr"}}],
                    user_id=300,
                    nickname="小明",
                    message_id=951,
                )
            )
            await wait_sends(fake)
            assert voice_calls["n"] == 0
    finally:
        await fake.close()


async def test_activate_nearby_spreads_one_hop(store):
    a = await store.upsert_entity("南昌区域赛", "事件", 100)
    b = await store.upsert_entity("KTV", "地点", 100)
    await store.add_user_entity(1, 300, a, 100)
    await store.add_user_entity(1, 300, a, 200)  # weight 2
    await store.add_user_entity(1, 300, b, 100)  # second-hop via person 300
    await store.add_user_entity(1, 301, a, 100)  # person 301, weight 1
    nodes = await store.activate_nearby(1, ["南昌区域赛"], 10)
    by = {(n["kind"], n["name"]): n["score"] for n in nodes}
    assert by[("person", "300")] == 2.0
    assert by[("person", "301")] == 1.0
    assert by[("entity", "KTV")] == 0.5


def test_activation_note_lists_nodes():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def group_entities(self, group_id, limit=300):
            return [{"id": 7, "name": "南昌区域赛", "kind": "事件"}]

        async def activate_nearby(self, group_id, seeds, limit=10):
            assert seeds == ["南昌区域赛"]
            return [
                {
                    "kind": "person",
                    "id": 300,
                    "name": "阿甲",
                    "score": 4.0,
                    "via": "南昌区域赛",
                },
                {"kind": "entity", "id": 8, "name": "KTV", "score": 1.5},
            ]

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    note = asyncio.run(bot._activation_note(1, "今天南昌区域赛怎么样"))
    assert "人物「阿甲」" in note and "事物「KTV」" in note


def test_prompt_renders_activation_section():
    from zoneinfo import ZoneInfo
    from datetime import datetime
    from app.prompts import build_speak_messages
    from tests.helpers import make_settings

    messages = build_speak_messages(
        persona="测试人设",
        settings=make_settings(),
        group_id=1,
        burst_text="南昌区域赛怎么样",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        activation="· 人物「阿甲」（相关度 4.0，和南昌区域赛有关）",
    )
    user = messages[1]["content"]
    assert "【关联线索】" in user
    assert "阿甲" in user


def test_near_name_suggestion_for_unknown_nickname():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100026,
                    nickname="阿红吹着笛子来",
                    facts=[{"key": "爱好", "value": "算法竞赛"}],
                    summary="算法竞赛爱好者",
                    last_extracted_ts=1,
                    group_ids=[100028],
                    aliases=["阿红吹着笛子来"],
                )
            ]

    bot = QQBot(
        settings=make_settings(),
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(bot._recall_profiles_for(["阿红姐姐是谁"], 0, 100001))
    assert others, "a near-name suggestion must come back"
    nick, facts, summary, note = others[0]
    assert nick == "阿红吹着笛子来"
    assert any(f.get("key") == "提示" and "阿红姐姐" in f["value"] for f in facts)

    # unrelated chatter must not produce suggestions
    others = asyncio.run(bot._recall_profiles_for(["今天吃什么"], 0, 100001))
    assert others == []


async def test_roles_of_user_orders_owner_first(store):
    await store.upsert_member_role(1, 300, "member", 100)
    await store.upsert_member_role(2, 300, "admin", 100)
    await store.upsert_member_role(3, 300, "owner", 100)
    roles = await store.roles_of_user(300)
    assert roles[0] == (3, "owner")
    assert (2, "admin") in roles


def test_recall_lists_group_roles_across_groups():
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    class FakeStore:
        async def all_profiles(self):
            return [
                ProfileRow(
                    user_id=100026,
                    nickname="阿红吹着笛子来",
                    facts=[],
                    summary="x",
                    last_extracted_ts=1,
                    group_ids=[100028],
                    aliases=["阿红吹着笛子来"],
                )
            ]

        async def roles_of_user(self, user_id):
            return [(100028, "owner"), (100031, "admin")]

        async def roles_for(self, group_id):
            return {}

        async def relations_for(self, group_id, user_id, limit=5):
            return []

        async def top_partners(self, group_id, user_id, limit=2):
            return []

        async def entities_for(self, group_id, user_id, limit=3):
            return []

        async def group_entities(self, group_id, limit=300):
            return []

        async def entity_people(self, group_id, entity_id, limit=3):
            return []

        async def member_names_for(self, group_id, user_id):
            return ("阿红吹着笛子来", "", [])

    settings = make_settings(group_names="100028:菜菜园子|100031:少儿编程群")
    bot = QQBot(
        settings=settings,
        store=FakeStore(),
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    others = asyncio.run(
        bot._recall_profiles_for(["阿红吹着笛子来是谁"], 0, 100001)
    )
    facts = others[0][1]
    role_fact = next((f for f in facts if f.get("key") == "群身份"), None)
    assert role_fact is not None
    assert "菜菜园子（群主）" in role_fact["value"]
    assert "少儿编程群（管理员）" in role_fact["value"]


# ---------- time layers (edge_events / entity_mentions / freshness) ----------


async def test_backfill_writes_timed_events(store):
    """@-mentions and entity mentions land in the per-occurrence tables with
    the REAL message time; user_entities/entities get real time spans."""
    from app.memory import timelines

    now = int(time.time())
    old = now - 60 * 86400
    eid = await store.upsert_entity("南昌区域赛", "事件", now)
    await store.add_message(
        message_id=1,
        group_id=1,
        user_id=100,
        nickname="a",
        content="@123456789 我们去南昌区域赛吧",
        ts=old,
    )
    await store.add_message(
        message_id=2,
        group_id=1,
        user_id=101,
        nickname="b",
        content="南昌区域赛 见",
        ts=now,
    )
    events, mentions, links = await timelines.backfill_from_messages(store)
    assert events >= 1 and mentions == 2 and links >= 1
    cur = await store.db.execute("select ts from edge_events")
    tss = [r[0] for r in await cur.fetchall()]
    assert tss == [old]
    cur = await store.db.execute(
        "select min(first_seen), max(last_seen) from user_entities where entity_id=?",
        (eid,),
    )
    lo, hi = await cur.fetchone()
    assert lo == old and hi == now
    cur = await store.db.execute(
        "select first_seen, last_seen from entities where id=?", (eid,)
    )
    lo, hi = await cur.fetchone()
    assert lo <= old and hi >= now


async def test_backfill_is_idempotent(store):
    from app.memory import timelines

    now = int(time.time())
    await store.upsert_entity("月之暗面", "组织", now)
    await store.add_message(
        message_id=9,
        group_id=1,
        user_id=100,
        nickname="a",
        content="月之暗面 好玩",
        ts=now,
    )
    await timelines.backfill_from_messages(store)
    first = await store.db.execute("select count(*) from entity_mentions")
    n1 = (await first.fetchone())[0]
    await timelines.backfill_from_messages(store)
    second = await store.db.execute("select count(*) from entity_mentions")
    n2 = (await second.fetchone())[0]
    assert n1 == n2 == 1


async def test_top_partners_and_entities_carry_time(store):
    now = int(time.time())
    day = 86400
    await store.add_edge(1, 100, 200, "at", now - day)
    await store.add_edge(1, 100, 200, "at", now)
    eid = await store.upsert_entity("上海", "地点", now - 10 * day)
    await store.add_user_entity(1, 100, eid, now - 10 * day)
    tops = await store.top_partners(1, 100, 2)
    assert tops[0]["last_ts"] == now
    topics = await store.entities_for(1, 100, 3)
    assert topics[0]["last_seen"] == now - 10 * day


def test_fresh_date_labels():
    import time as _t

    from app.bot import _fresh_date

    now = int(_t.time())
    assert _fresh_date(now) == time.strftime("%m月%d日", time.gmtime(now + 8 * 3600))
    assert _fresh_date(now - 10 * 86400).endswith("日")
    assert _fresh_date(now - 90 * 86400).endswith("月")
    assert _fresh_date(0) == ""
    assert _fresh_date(now + 999999) == ""


# ---------- muted groups stop burning tokens ----------


async def test_muted_group_skips_reply(store):
    """A learned mute (notice or send retcode 1200) stops reply generation:
    replies there cannot send and would only burn tokens."""
    import time as _time

    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true, "text": ["嗯"]}')
    try:
        async with running_bot(fake, graph_settings(fake), store, router) as bot:
            bot._muted_until[123456] = _time.time() + 300
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "@10001 在吗"}}],
                    user_id=300,
                    nickname="A",
                    message_id=700,
                )
            )
            await asyncio.sleep(0.5)
            assert fake.received == []
            assert not router.calls
    finally:
        await fake.close()
