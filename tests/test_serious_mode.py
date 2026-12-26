"""Serious Q&A mode: admin @s the bot with 认真的 → straight answers for a
window; stickers/memes off, longer replies allowed."""

from __future__ import annotations

import time
from zoneinfo import ZoneInfo

from app.onebot import IncomingMessage
from app.prompts import build_chat_messages, build_speak_messages
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    text_of,
    wait_sends,
)
from tests.helpers import make_settings

ACK = "嗯……那接下来认真说话。"


def _chat_msg(**overrides) -> IncomingMessage:
    values = dict(
        db_id=None,
        message_id=1,
        group_id=123456,
        user_id=10002,
        nickname="张三",
        text="1+1等于几？",
        ts=0,
        is_at_bot=True,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    values.update(overrides)
    return IncomingMessage(**values)


def test_speak_prompt_injects_serious_block(settings) -> None:
    messages = build_speak_messages(
        persona="你是她。",
        settings=settings,
        group_id=123456,
        burst_text="张三: 1+1等于几？",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        serious_end="22:35",
    )
    system = messages[0]["content"]
    assert "【认真答疑模式" in system
    assert "持续到 22:35" in system
    assert "150 个汉字" in system
    assert "6 条" in system
    # The random chime-in hint must not appear in serious mode.
    user_content = messages[1]["content"]
    assert "认真答疑模式进行中" in user_content
    assert "可以自己决定插一句" not in user_content


def test_speak_prompt_without_serious_is_untouched(settings) -> None:
    messages = build_speak_messages(
        persona="你是她。",
        settings=settings,
        group_id=123456,
        burst_text="张三: 哈哈哈",
        directed=False,
        profile_facts=[],
        profile_summary="",
        speaker="张三",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
    )
    system = messages[0]["content"]
    assert "认真答疑模式" not in system
    assert "80 个汉字" in system  # normal bubble cap
    assert "6 条" not in system


def test_chat_prompt_uses_serious_cap(settings) -> None:
    settings = make_settings(max_reply_chars=180)
    messages = build_chat_messages(
        persona="你是她。",
        settings=settings,
        msg=_chat_msg(),
        profile_facts=[],
        profile_summary="",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        serious_end="22:35",
    )
    system = messages[0]["content"]
    assert "【认真答疑模式" in system
    assert "600 个汉字" in system  # serious single-reply cap


async def test_admin_trigger_activates_serious_mode(store) -> None:
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(
        fake,
        admin_qqs="999",
        serious_trigger_qqs="999",
        serious_mode_seconds=300,
    )
    router = FakeRouter("嗯，1+1 等于 2。")
    try:
        async with running_bot(fake, settings, store, router) as bot:
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": " 认真的"}},
                    ],
                    user_id=999,
                    nickname="群主",
                )
            )
            sends = await wait_sends(fake, 1)
            assert text_of(sends[0]) == ACK
            assert bot._serious_end_text(123456) != ""

            # Expiry is checked lazily.
            bot._serious_until[123456] = time.time() - 1
            assert bot._serious_end_text(123456) == ""

            # Re-activate for the question round.
            bot._serious_until[123456] = time.time() + 300

            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": " 1+1等于几？"}},
                    ],
                    user_id=10002,
                )
            )
            sends = await wait_sends(fake, 2)
            system = router.calls[-1][0]["content"]
            assert "【认真答疑模式" in system
            assert "150 个汉字" in system
            assert text_of(sends[-1]) == "嗯，1+1 等于 2。"
    finally:
        await fake.close()


async def test_non_admin_cannot_trigger(store) -> None:
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake, admin_qqs="999", serious_trigger_qqs="999")
    router = FakeRouter("哈哈，好玩。")
    try:
        async with running_bot(fake, settings, store, router) as bot:
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": " 认真的"}},
                    ],
                    user_id=10002,
                )
            )
            await wait_sends(fake, 1)
            # The mention is answered as ordinary chat, not as a mode switch.
            assert bot._serious_end_text(123456) == ""
            assert text_of(fake.received[0]) != ACK
    finally:
        await fake.close()


async def test_trigger_requires_at_or_reply(store) -> None:
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake, admin_qqs="999", serious_trigger_qqs="999")
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router) as bot:
            await fake.send_event(group_event("认真的", user_id=999))
            await _settle()
            assert bot._serious_end_text(123456) == ""
            assert fake.received == []
    finally:
        await fake.close()


async def test_trigger_tolerates_punctuation(store) -> None:
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake, admin_qqs="999", serious_trigger_qqs="999")
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router) as bot:
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": "认真的。"}},
                    ],
                    user_id=999,
                    nickname="群主",
                )
            )
            sends = await wait_sends(fake, 1)
            assert text_of(sends[0]) == ACK
            assert bot._serious_end_text(123456) != ""
    finally:
        await fake.close()


async def test_only_configured_qq_triggers(store) -> None:
    """Even an admin cannot trigger; only the configured QQ can."""
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake, admin_qqs="999", serious_trigger_qqs="100000")
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router) as bot:
            # 999 (admin) is answered as ordinary chat...
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": " 认真的"}},
                    ],
                    user_id=999,
                    nickname="管理员",
                )
            )
            ordinary = await wait_sends(fake, 1)
            assert text_of(ordinary[0]) != ACK
            assert bot._serious_end_text(123456) == ""

            # ...while 100000 flips the mode.
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": 10001}},
                        {"type": "text", "data": {"text": " 认真的"}},
                    ],
                    user_id=100000,
                    nickname="触发者",
                )
            )
            sends = await wait_sends(fake, 2)
            assert text_of(sends[-1]) == ACK
            assert bot._serious_end_text(123456) != ""
    finally:
        await fake.close()


async def _settle() -> None:
    import asyncio

    await asyncio.sleep(0.3)
