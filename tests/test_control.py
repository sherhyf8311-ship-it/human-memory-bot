"""Control plane: persisted toggles, group tiers and status snapshot."""

from __future__ import annotations

import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app.control import (
    apply_setting,
    collect_memory_overview,
    collect_status,
    load_control_overrides,
    overrides_path,
    run_private_action,
    set_toggle,
    update_group,
)
from app.memory.db import Store
from tests.helpers import make_settings


def test_toggle_persists_and_loads(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(db_path=db)
    assert set_toggle(settings, "voice_enabled", False) is False
    assert settings.voice_enabled is False
    path = overrides_path(settings)
    assert path == tmp_path / "control_overrides.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {"voice_enabled": False}

    fresh = make_settings(db_path=db)
    assert fresh.voice_enabled is True
    applied = load_control_overrides(fresh)
    assert applied == {"voice_enabled": False}
    assert fresh.voice_enabled is False


def test_toggle_validation_and_coercion():
    settings = make_settings()
    assert apply_setting(settings, "voice_reply_prob", "0.35") == 0.35
    assert settings.voice_reply_prob == 0.35
    assert apply_setting(settings, "sticker_enabled", 0) is False
    with pytest.raises(ValueError):
        apply_setting(settings, "voice_reply_prob", 2)
    with pytest.raises(ValueError):
        apply_setting(settings, "unknown_key", True)
    with pytest.raises(ValueError):
        apply_setting(settings, "silent_group_ids", "123,abc")
    assert apply_setting(settings, "manage_join_recent_days", "5") == 5
    assert apply_setting(settings, "manage_join_recent_max_groups", 3) == 3
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_recent_days", True)
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_recent_days", 366)
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_recent_max_groups", -1)
    assert apply_setting(settings, "auto_leave_unlisted", False) is False
    assert settings.auto_leave_unlisted is False
    assert apply_setting(settings, "dead_group_ids", [200, 100, 200]) == "100,200"
    assert settings.dead_group_set == {100, 200}
    assert apply_setting(settings, "group_whitelist", [200, 100, 200]) == "100,200"
    assert settings.group_whitelist_set == {100, 200}


def test_whitelist_and_auto_leave_toggles_persist(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(db_path=db)
    assert set_toggle(settings, "group_whitelist", [300, 100]) == "100,300"
    assert set_toggle(settings, "auto_leave_unlisted", False) is False

    fresh = make_settings(db_path=db)
    load_control_overrides(fresh)
    assert fresh.group_whitelist_set == {100, 300}
    assert fresh.auto_leave_unlisted is False


def test_special_whitelist_setting_persists_and_normalizes(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(db_path=db)
    assert (
        apply_setting(
            settings, "manage_join_special_whitelist", " 111\n222，333 "
        )
        == "111,222,333"
    )
    assert settings.join_special_whitelist_set == {111, 222, 333}
    assert set_toggle(settings, "manage_join_special_whitelist", "222\n111") == "111,222"
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_special_whitelist", "123,abc")
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_special_whitelist", "0")

    fresh = make_settings(db_path=db)
    load_control_overrides(fresh)
    assert fresh.join_special_whitelist_set == {111, 222}


def test_update_group_tier_whitelist_and_proactive(tmp_path):
    settings = make_settings(
        db_path=str(tmp_path / "bot.db"),
        group_whitelist="100,200",
        strict_group_ids="200",
        silent_group_ids="300",
        proactive_group_ids="100",
    )
    updates = update_group(settings, 200, tier="silent", proactive=False)
    assert settings.strict_group_set == set()
    assert settings.silent_group_set == {200, 300}
    assert settings.proactive_group_set == {100}
    assert updates["silent_group_ids"] == "200,300"

    update_group(settings, 400, tier="strict", whitelisted=True, proactive=True)
    assert settings.strict_group_set == {400}
    assert 400 in settings.group_whitelist_set
    assert settings.proactive_group_set == {100, 400}

    update_group(settings, 200, tier="dead")
    assert settings.dead_group_set == {200}
    assert 200 not in settings.silent_group_set
    assert update_group(settings, 200, tier="silent")["dead_group_ids"] == ""
    assert settings.dead_group_set == set()

    update_group(settings, 100, whitelisted=False, proactive=False)
    assert 100 not in settings.group_whitelist_set
    assert settings.proactive_group_set == {400}

    update_group(settings, 200, tier="normal")
    assert 200 not in settings.silent_group_set


def test_update_group_risk_rule_persists_and_validates(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(
        db_path=db,
        manage_join_risk_rules="200:100::2",
    )
    updates = update_group(
        settings,
        200,
        risk_rule={
            "whitelist": [100, 300],
            "blacklist": [400],
            "threshold": "2",
            "min_qq_level": 15,
        },
    )
    assert updates["manage_join_risk_rules"] == "200:100,300:400:2:15"
    assert settings.join_risk_rule_map == {200: ({100, 300}, {400}, 2, 15)}

    update_group(
        settings,
        555,
        risk_rule={"whitelist": [100], "blacklist": [], "threshold": 1},
    )
    assert settings.join_risk_rule_map == {
        200: ({100, 300}, {400}, 2, 15),
        555: ({100}, set(), 1, 0),
    }

    fresh = make_settings(db_path=db)
    applied = load_control_overrides(fresh)
    assert "manage_join_risk_rules" in applied
    assert fresh.join_risk_rule_map == settings.join_risk_rule_map

    update_group(settings, 200, risk_rule=None)
    assert set(settings.join_risk_rule_map) == {555}

    with pytest.raises(ValueError):
        update_group(
            settings,
            200,
            risk_rule={"whitelist": [], "blacklist": [], "threshold": 2},
        )
    with pytest.raises(ValueError):
        update_group(
            settings,
            200,
            risk_rule={"whitelist": [100], "blacklist": [], "threshold": 1000},
        )
    with pytest.raises(ValueError):
        update_group(
            settings,
            200,
            risk_rule={
                "whitelist": [100],
                "blacklist": [],
                "threshold": 2,
                "min_qq_level": 1000,
            },
        )
    with pytest.raises(ValueError):
        update_group(
            settings,
            200,
            risk_rule={"whitelist": ["abc"], "blacklist": [], "threshold": 2},
        )
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_risk_rules", "200:100::abc")
    with pytest.raises(ValueError):
        apply_setting(settings, "manage_join_risk_rules", "200:100::2:abc")
    assert apply_setting(settings, "manage_join_risk_rules", "200:100::2") == "200:100::2:0"
    assert (
        apply_setting(settings, "manage_join_risk_rules", "200:100::2:15")
        == "200:100::2:15"
    )


async def test_collect_status_includes_groups_and_toggles(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(
        db_path=db,
        group_whitelist="100",
        strict_group_ids="100",
        dead_group_ids="500",
        group_names="100:示例群",
        manage_join_risk_rules="100:200,300:400:2:15",
        manage_join_special_whitelist="555,666",
        manage_join_recent_days=5,
        manage_join_recent_max_groups=3,
    )
    store = Store(db)
    await store.init()
    await store.add_message(
        message_id=1,
        group_id=100,
        user_id=300,
        nickname="A",
        content="hi",
        ts=int(time.time()),
    )
    today = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
    await store.record_group_llm_usage(
        100, today, requests=2, failed=1, prompt_tokens=1200, completion_tokens=300
    )
    await store.record_group_llm_usage(
        100, "2000-01-01", requests=1, prompt_tokens=100, completion_tokens=20
    )

    class FakeClient:
        connected = False
        self_id = 10001
        self_name = "小助手"
        idle_seconds = 0.0

    class FakeRouter:
        def status(self):
            return {"fake": {"available": True}}

        def stats(self):
            return {"requests": 1}

    try:
        status = await collect_status(
            bot=None,
            settings=settings,
            client=FakeClient(),
            router=FakeRouter(),
            store=store,
            started_at=time.time() - 5,
        )
    finally:
        await store.close()
    assert status["ok"] is True
    assert status["bot"]["self_id"] == 10001
    assert status["toggles"]["voice_enabled"] is True
    assert status["toggles"]["auto_leave_unlisted"] is True
    assert "play_dead_enabled" not in status["toggles"]
    assert status["group_whitelist"] == [100]
    assert status["join_special_whitelist"] == [555, 666]
    assert status["join_protection"] == {
        "recent_days": 5,
        "recent_max_groups": 3,
    }
    groups = {g["group_id"]: g for g in status["groups"]}
    assert groups[100]["name"] == "示例群"
    assert groups[100]["joined"] is False
    assert groups[100]["tier"] == "strict"
    assert groups[100]["messages"] == 1
    assert groups[100]["llm_calls_today"] == 2
    assert groups[100]["llm_failed_today"] == 1
    assert groups[100]["llm_prompt_tokens_today"] == 1200
    assert groups[100]["llm_completion_tokens_today"] == 300
    assert groups[100]["llm_tokens_today"] == 1500
    assert groups[100]["llm_calls_total"] == 3
    assert groups[100]["llm_tokens_total"] == 1620
    assert status["llm_today"] == {
        "requests": 2,
        "failed": 1,
        "prompt_tokens": 1200,
        "completion_tokens": 300,
        "tokens": 1500,
    }
    assert groups[100]["risk_rule"] == {
        "whitelist": [200, 300],
        "blacklist": [400],
        "threshold": 2,
        "min_qq_level": 15,
    }
    assert groups[500]["tier"] == "dead"
    assert {200, 300, 400}.issubset(groups)


async def test_messages_monitor_and_private_admin(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await store.add_message(
            message_id=11,
            group_id=100,
            user_id=300,
            nickname="A",
            content="群里消息",
            ts=100,
        )
        await store.add_private_message(5151, False, "在吗", 100)
        await store.add_private_message(5151, True, "在的", 101)
        messages = await store.group_messages(100, 10)
        assert [m["content"] for m in messages] == ["群里消息"]
        assert (await store.group_messages(None, 10))[0]["content"] == "群里消息"
        history = await store.private_conversation_messages(5151, 10)
        assert [m["content"] for m in history] == ["在吗", "在的"]

        chats = await store.private_conversations()
        assert chats[0]["user_id"] == 5151
        assert chats[0]["allowed"] is False and chats[0]["blocked"] is False
        assert chats[0]["messages"] == 2
        assert chats[0]["last_content"] == "在的"

        await run_private_action(store, "allow", 5151, remark="App 允许")
        assert await store.is_private_allowed(5151)
        await run_private_action(store, "mode", 5151, mode="silent")
        assert await store.private_mode(5151) == "silent"
        chats = {c["user_id"]: c for c in await store.private_conversations()}
        assert chats[5151]["mode"] == "silent"
        await run_private_action(store, "block", 5151, reason="测试拉黑")
        assert await store.is_private_blocked(5151)
        assert not await store.is_private_allowed(5151)
        chats = {c["user_id"]: c for c in await store.private_conversations()}
        assert chats[5151]["blocked"] is True
        await run_private_action(store, "unblock", 5151)
        assert not await store.is_private_blocked(5151)
        await run_private_action(store, "mode", 5151, mode="normal")
        assert await store.private_mode(5151) == "normal"
        with pytest.raises(ValueError):
            await run_private_action(store, "nope", 5151)
        with pytest.raises(ValueError):
            await run_private_action(store, "mode", 5151, mode="bad")
    finally:
        await store.close()


async def test_memory_archive_overview_and_display(tmp_path):
    settings = make_settings(
        db_path=str(tmp_path / "bot.db"),
        group_names="100:示例群",
        group_whitelist="100",
    )
    store = Store(settings.db_path)
    await store.init()
    try:
        await store.add_message(
            message_id=1,
            group_id=100,
            user_id=300,
            nickname="阿甲",
            content="第一句",
            ts=100,
        )
        await store.add_message(
            message_id=2,
            group_id=100,
            user_id=300,
            nickname="阿甲",
            content="第二句",
            ts=200,
        )
        await store.upsert_profile(
            user_id=300,
            group_id=100,
            nickname="阿甲",
            facts=[{"key": "爱好", "value": "猫"}],
            summary="阿甲喜欢猫",
            last_extracted_ts=100,
            aliases=["甲"],
            watermarks={100: 100},
        )
        await store.upsert_group_note(100, "2026-12-15", "今天聊猫")
        await store.db.execute(
            "INSERT INTO episodes(group_id,user_id,source_id,ts,kind,text,"
            "expires_at,superseded,followed_at,topic) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (100, 300, 1, 150, "event", "阿甲去了猫咖", 0, 0, 0, "猫"),
        )
        await store.db.commit()

        overview = await collect_memory_overview(
            settings=settings, store=store, bot=None
        )
        assert overview["ok"] is True
        assert overview["totals"] == {
            "messages": 2,
            "processed": 1,
            "pending": 1,
            "percent": 50.0,
        }
        assert overview["counts"]["profiles"] == 1
        assert overview["counts"]["facts"] == 1
        assert overview["counts"]["group_notes"] == 1
        assert overview["groups"][0]["name"] == "示例群"
        assert overview["groups"][0]["pending"] == 1

        profiles = await store.memory_profile_list("猫")
        assert [p["user_id"] for p in profiles] == [300]
        assert profiles[0]["facts_count"] == 1
        detail = await store.memory_profile_detail(300)
        assert detail is not None
        assert detail["summary"] == "阿甲喜欢猫"
        assert detail["facts"][0]["key"] == "爱好"

        notes = await store.memory_notes()
        assert notes[0]["summary"] == "今天聊猫"
        episodes = await store.memory_episodes()
        assert episodes[0]["text"] == "阿甲去猫咖" or episodes[0]["text"] == "阿甲去了猫咖"
        assert episodes[0]["nickname"] == "阿甲"
    finally:
        await store.close()


def test_memory_toggles_are_allowed():
    settings = make_settings()
    assert set_toggle(settings, "memory_enabled", False) is False
    assert set_toggle(settings, "memory_live_enabled", False) is False
    assert settings.memory_enabled is False
    assert settings.memory_live_enabled is False
