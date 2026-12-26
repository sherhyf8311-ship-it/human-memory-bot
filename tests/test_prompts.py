from __future__ import annotations

import time
from zoneinfo import ZoneInfo

from app.memory.db import MessageRow
from app.onebot import IncomingMessage
from app.prompts import build_chat_messages, build_private_messages, build_speak_messages
from tests.helpers import make_settings


def test_private_prompt_uses_local_timezone_and_current_time():
    tz = ZoneInfo("Asia/Shanghai")
    ts = 1797327619  # 2026-12-15 17:40:19 CST (09:40 UTC)
    messages = build_private_messages(
        persona="你是群友。",
        settings=make_settings(),
        history=[
            {"is_bot": False, "content": "现在几点", "ts": ts},
            {"is_bot": True, "content": "我看看", "ts": ts + 5},
        ],
        text="现在几点？",
        name="王道布丁",
        is_owner=False,
        tz=tz,
    )
    user = messages[1]["content"]
    assert "【当前时间】" in user
    assert "星期" in user
    assert "12-15 17:40" in user
    assert "12-15 09:40" not in user


def test_group_prompt_current_time_has_weekday_and_zone():
    tz = ZoneInfo("Asia/Shanghai")
    msg = IncomingMessage(
        db_id=None,
        message_id=1,
        group_id=1,
        user_id=2,
        nickname="张三",
        text="几点了",
        ts=int(time.time()),
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    messages = build_speak_messages(
        persona="你是群友。",
        settings=make_settings(),
        group_id=1,
        burst_text="张三: 几点了",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=tz,
    )
    user = messages[1]["content"]
    assert "【当前时间】" in user
    assert "星期" in user and "Asia/Shanghai" in user


def test_prompt_includes_profile_context_and_notes():
    now = int(time.time())
    settings = make_settings(max_reply_chars=100)
    msg = IncomingMessage(
        db_id=5,
        message_id=5,
        group_id=1,
        user_id=2,
        nickname="张三",
        text="今天考试好难",
        ts=now,
        is_at_bot=True,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    recent = [
        MessageRow(1, 1, 1, 3, "李四", "有人在吗", now - 60, False),
        MessageRow(5, 5, 1, 2, "张三", "今天考试好难", now, False),
    ]
    messages = build_chat_messages(
        persona="你叫小助手，是群友。",
        settings=settings,
        msg=msg,
        profile_facts=[{"key": "职业", "value": "大学生", "confidence": 0.9}],
        profile_summary="最近在准备考试",
        group_notes=[("2026-12-07", "大家在聊考试")],
        recent=recent,
        tz=ZoneInfo("Asia/Shanghai"),
    )

    system = messages[0]["content"]
    user = messages[1]["content"]
    assert messages[0]["role"] == "system"
    assert "小助手" in system
    assert "职业：大学生" in user
    assert "最近在准备考试" in user
    assert "大家在聊考试" in user
    assert "今天考试好难" in user
    assert "这条消息@了你" in user
    assert "有人在吗" in user
    assert "没收到图别装看见" in system and "看不清别猜" not in user
    assert "没查到不代表对方没说过" in system and "自己先前的猜测" in system
    # The current message must not appear twice from the context block.
    assert user.count("今天考试好难") == 1


def test_prompt_attaches_image_content():
    settings = make_settings()
    msg = IncomingMessage(
        db_id=None,
        message_id=6,
        group_id=1,
        user_id=2,
        nickname="张三",
        text="[图片]",
        ts=0,
        is_at_bot=True,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    messages = build_chat_messages(
        persona="你叫小助手。",
        settings=settings,
        msg=msg,
        profile_facts=[],
        profile_summary="",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        image_urls=["data:image/png;base64,AAAA"],
    )
    content = messages[1]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png")
    text = content[0]["text"]
    assert "读字" in text and "辨认" in text and "看不清别猜" in text
    assert "可以不提图" in text and "不用先描述" in text
    for old in ("先用一句话说出", "有点模糊"):
        assert old not in messages[0]["content"] + text


def test_only_associative_facts_request_numbered_sources():
    from app.prompts import build_extract_prompt

    common = dict(nickname="甲", existing_facts="")
    legacy = build_extract_prompt(**common, conversation="★甲: 我是大学生")
    assert "source_id" not in legacy and "episodes" not in legacy
    prompt = build_extract_prompt(
        **common, associative=True, conversation="[1] ★甲: 我是大学生"
    )
    assert '"source_id":1' in prompt and "episodes.line" in prompt
    assert "[编号] ★" in prompt and "不是数据库 id" in prompt
    assert "连续原话" in prompt and "无法核验就省略 source_id" in prompt
    assert "更正沿用同一个 key" in prompt


def test_extract_prompt_warns_about_lookalike_names():
    from app.prompts import build_extract_prompt

    prompt = build_extract_prompt(
        nickname="tea_star",
        existing_facts="",
        conversation="[12-11 10:00] ★tea_star: 在\n[12-11 10:01]  示例用户: 周六考六级",
        target_names=["tea_star", "我完了"],
    )
    assert "昵称相似不等于同一个人" in prompt
    assert "已退役" in prompt  # the example covers the real incident shape
    assert "判定归属只看行首有没有 ★" in prompt
