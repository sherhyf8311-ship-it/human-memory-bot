from __future__ import annotations

import json
import time

from app.memory.db import merge_group_profiles


def test_merge_group_profiles_unifies_one_user():
    rows = [
        {
            "user_id": 42,
            "group_id": 1,
            "nickname": "旧昵称",
            "facts": json.dumps([{"key": "职业", "value": "学生", "confidence": 0.9}]),
            "summary": "学生",
            "last_extracted_ts": 100,
            "updated_at": 100,
        },
        {
            "user_id": 42,
            "group_id": 2,
            "nickname": "新昵称",
            "facts": json.dumps(
                [
                    {"key": "职业", "value": "研究生", "confidence": 0.9},
                    {"key": "爱好", "value": "跑步", "confidence": 0.8},
                ]
            ),
            "summary": "研究生",
            "last_extracted_ts": 200,
            "updated_at": 200,
        },
    ]
    merged = merge_group_profiles(rows)
    assert len(merged) == 1
    item = merged[0]
    assert item["user_id"] == 42
    assert item["nickname"] == "新昵称"
    assert item["summary"] == "研究生"
    assert item["last_extracted_ts"] == 200
    assert item["group_ids"] == [1, 2]
    values = {f["key"]: f["value"] for f in item["facts"]}
    assert values == {"职业": "研究生", "爱好": "跑步"}


async def test_messages_profiles_and_notes(store):
    now = int(time.time())
    for i in range(3):
        db_id, inserted = await store.add_message(
            message_id=100 + i,
            group_id=1,
            user_id=42,
            nickname="张三",
            content=f"消息{i}",
            ts=now - 300 + i * 100,
        )
        assert inserted is True
        assert db_id is not None

    duplicate_id, inserted = await store.add_message(
        message_id=100,
        group_id=1,
        user_id=42,
        nickname="张三",
        content="重复",
        ts=now,
    )
    assert inserted is False
    assert duplicate_id is not None

    recent = await store.recent_messages(1, 10)
    assert [row.content for row in recent] == ["消息0", "消息1", "消息2"]

    user_messages = await store.messages_for_user(1, 42, now - 1000, 10)
    assert len(user_messages) == 3
    assert user_messages[0].content == "消息0"

    activities = await store.users_to_extract(1, now - 1000, 3)
    assert len(activities) == 1
    assert activities[0].user_id == 42
    assert activities[0].count == 3

    await store.upsert_profile(
        group_id=1,
        user_id=42,
        nickname="张三",
        facts=[{"key": "职业", "value": "大学生", "confidence": 0.9}],
        summary="一名大学生",
        last_extracted_ts=now,
    )
    profile = await store.get_profile(42)
    assert profile is not None
    assert profile.facts[0]["value"] == "大学生"
    assert profile.summary == "一名大学生"
    assert profile.group_ids == [1]

    # One brain: the same person, learned in another group, keeps one
    # global profile and records where knowledge came from.
    await store.upsert_profile(
        group_id=2,
        user_id=42,
        nickname="张三",
        facts=[{"key": "爱好", "value": "跑步", "confidence": 0.8}],
        summary="",
        last_extracted_ts=now,
    )
    profile = await store.get_profile(42)
    assert profile.group_ids == [1, 2]

    await store.upsert_group_note(1, "2026-12-08", "大家在聊考试")
    notes = await store.group_notes(1, 2)
    assert notes == [("2026-12-08", "大家在聊考试")]

    stats = await store.stats()
    assert stats["messages"] == 3
    assert stats["profiles"] == 1
    assert stats["group_notes"] == 1


async def test_opt_out_deletes_data(store):
    now = int(time.time())
    await store.add_message(
        message_id=1,
        group_id=1,
        user_id=42,
        nickname="张三",
        content="你好",
        ts=now,
    )
    await store.upsert_profile(
        group_id=1,
        user_id=42,
        nickname="张三",
        facts=[],
        summary="",
        last_extracted_ts=now,
    )
    # A forget-me clears the global profile, not just one group's copy.
    await store.upsert_profile(
        group_id=2,
        user_id=42,
        nickname="张三",
        facts=[],
        summary="",
        last_extracted_ts=now,
    )
    await store.delete_user_data(1, 42)

    assert await store.is_optout(1, 42) is True
    assert await store.get_profile(42) is None
    assert await store.messages_for_user(1, 42, 0, 10) == []

    await store.clear_optout(1, 42)
    assert await store.is_optout(1, 42) is False


async def test_cleanup_removes_old_messages(store):
    now = int(time.time())
    await store.add_message(
        message_id=1,
        group_id=1,
        user_id=42,
        nickname="张三",
        content="旧消息",
        ts=now - 100000,
    )
    await store.add_message(
        message_id=2,
        group_id=1,
        user_id=42,
        nickname="张三",
        content="新消息",
        ts=now,
    )
    deleted = await store.cleanup_before(now - 50000)
    assert deleted == 1
    recent = await store.recent_messages(1, 10)
    assert [row.content for row in recent] == ["新消息"]


async def test_all_profiles_parses_aliases_and_watermarks(store):
    """Regression: all_profiles once referenced `watermarks` without parsing
    it — every burst then raised NameError and she went silent."""
    now = int(time.time())
    await store.upsert_profile(
        group_id=1,
        user_id=42,
        nickname="张三",
        facts=[{"key": "职业", "value": "大学生", "confidence": 0.9}],
        summary="一名大学生",
        last_extracted_ts=now,
        aliases=["张三", "小蓝"],
        watermarks={1: now, 2: now - 50},
    )
    profiles = await store.all_profiles()
    profile = next(p for p in profiles if p.user_id == 42)
    assert profile.aliases == ["张三", "小蓝"]
    assert profile.watermarks == {1: now, 2: now - 50}
    assert profile.facts[0]["value"] == "大学生"


def test_identity_facts_are_kept_but_dossiers_are_dropped():
    from app.memory.parse import sanitize_facts

    facts = [
        {"key": "真名", "value": "张三", "confidence": 0.9},
        {"key": "学校", "value": "南邮", "confidence": 0.9},
        {"key": "专业", "value": "计算机", "confidence": 0.8},
        {"key": "单位", "value": "TDK", "confidence": 0.8},
        {"key": "生日", "value": "3 月 8 日", "confidence": 0.7},
        {"key": "身份证", "value": "320102199901011234", "confidence": 0.9},
        {"key": "电话", "value": "13812345678", "confidence": 0.9},
        {"key": "住址", "value": "xx 小区 3 栋", "confidence": 0.9},
    ]
    kept = sanitize_facts(facts, enabled=True)
    keys = [f["key"] for f in kept]
    # A normal member remembers who people are…
    assert (
        "真名" in keys
        and "学校" in keys
        and "专业" in keys
        and "单位" in keys
        and "生日" in keys
    )
    # …but not someone's ID-card dossier.
    assert "身份证" not in keys and "电话" not in keys and "住址" not in keys


async def test_member_names_map_both_names_to_the_qq(store):
    await store.touch_member(1, 42, qq_nickname="阿三", card="三号选手", ts=1000)
    await store.touch_member(1, 42, qq_nickname="阿三", card="三号选手", ts=1001)
    # A rename keeps the old name in the history.
    await store.touch_member(1, 42, qq_nickname="阿三", card="四号选手", ts=1002)
    qq, card, names = await store.member_names_for(1, 42)
    assert qq == "阿三"
    assert card == "四号选手"
    assert "三号选手" in names and "四号选手" in names

    # Same QQ in another group with another card: one person, two entries.
    await store.touch_member(2, 42, qq_nickname="阿三", card="群B的昵称", ts=1003)
    collected = await store.user_nicknames(42)
    assert "阿三" in collected
    assert "三号选手" in collected
    assert "四号选手" in collected
    assert "群B的昵称" in collected


def test_speaker_facts_explain_the_name_mapping():
    from types import SimpleNamespace
    from app.bot import QQBot
    from app.onebot import IncomingMessage

    msg = IncomingMessage(
        db_id=None,
        message_id=None,
        group_id=1,
        user_id=42,
        nickname="四号选手",
        text="hi",
        ts=1,
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
        card="四号选手",
        qq_nickname="阿三",
    )
    profile = SimpleNamespace(aliases=["三号选手"], facts=[])
    facts = QQBot._speaker_facts(msg, profile)
    assert facts and facts[0]["key"] == "称呼"
    value = facts[0]["value"]
    assert "四号选手" in value and "阿三" in value and "三号选手" in value


def test_usable_name_rejects_joke_cards():
    from app.memory.parse import usable_name

    # Joke cards imitating QQ notices are not names.
    assert usable_name("憨憨的群主撤回了一条消息，因为有错别") is False
    assert usable_name("[有人@你] 憨憨的群主回复了你的消息") is False
    assert usable_name("小男娘最近和你有互动，加好友了解更多") is False
    assert usable_name("⭕⭕⭕") is False
    assert usable_name("") is False
    # Real names pass.
    assert usable_name("小甜") is True
    assert usable_name("昵称甲") is True
    assert usable_name("Potato") is True


async def test_person_name_fact_links_all_names_of_one_qq(store):
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    await store.add_message(
        message_id=1,
        group_id=100011,
        user_id=100012,
        nickname="群名片甲",
        content="hi",
        ts=1000,
        is_bot=False,
    )
    await store.touch_member(
        100011, 100012, qq_nickname="昵称甲", card="群名片甲", ts=1000
    )
    await store.upsert_profile(
        user_id=100012,
        group_id=100011,
        nickname="昵称甲",
        facts=[{"key": "身份", "value": "大学生"}],
        summary="在校生",
        last_extracted_ts=1000,
        aliases=["昵称甲", "群名片甲"],
    )
    bot = QQBot(
        settings=make_settings(),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    profile = await store.get_profile(100012)
    fact = await bot._person_name_fact(profile, 100011)
    assert fact is not None and fact["key"] == "称呼"
    value = fact["value"]
    # 群名片 and 网名 are both linked to the same person, explicitly.
    assert "群名片甲" in value and "昵称甲" in value
    assert "同一个人" in value


async def test_display_name_skips_joke_cards():
    from types import SimpleNamespace
    from app.bot import _display_name

    profile = SimpleNamespace(
        nickname="憨憨的群主撤回了一条消息，因为有错别",
        aliases=["昵称甲", "群名片甲"],
    )
    assert _display_name(profile) == "昵称甲"


def test_usable_name_rejects_member_status_names():
    from app.memory.parse import usable_name

    assert usable_name("ⓘ憨憨的群友乙：[闪照]") is False


async def test_name_fact_never_lists_qq_numbers(store):
    from zoneinfo import ZoneInfo
    from app.bot import QQBot
    from tests.helpers import make_settings

    await store.touch_member(
        100001, 100019, qq_nickname="Alice", card="", ts=1000
    )
    await store.upsert_profile(
        user_id=100019,
        group_id=100001,
        nickname="Alice",
        facts=[{"key": "马甲", "value": "内部：几个账号是同一个人"}],
        summary="",
        last_extracted_ts=1000,
        aliases=["Alice", "100019", "别名甲"],
    )
    bot = QQBot(
        settings=make_settings(),
        store=store,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    profile = await store.get_profile(100019)
    fact = await bot._person_name_fact(profile, 100001)
    value = fact["value"]
    assert "100019" not in value, "QQ numbers must not be read out as names"
    assert "Alice" in value


def test_rules_keep_multi_account_knowledge_private():
    from app.prompts import RULES

    assert "小号" in RULES
    assert "不要报出任何人的 QQ 号" in RULES


async def test_touch_member_commits_immediately(store, tmp_path):
    """A separate reader must see the mapping right away — no pending
    transaction that a batch importer would roll back on close."""
    import sqlite3

    await store.touch_member(
        100033, 100013, qq_nickname="示例用户", card="", ts=1000
    )
    con = sqlite3.connect(f"file:{tmp_path / 'bot.db'}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT qq_nickname FROM member_names WHERE group_id=? AND user_id=?",
            (100033, 100013),
        ).fetchone()
    finally:
        con.close()
    assert row is not None and row[0] == "示例用户"
