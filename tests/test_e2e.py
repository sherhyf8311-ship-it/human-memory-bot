from __future__ import annotations

import asyncio
import logging
import time

from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    text_of,
    wait_sends,
)


async def test_bot_replies_to_group_mention(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake)
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 你好"}},
                    ],
                    raw_message="@小助手 你好",
                    message_id=10001,
                )
            )
            sent = await wait_sends(fake)

            assert "你好呀" in text_of(sent[0])
            assert router.calls, "LLM was not called"
    finally:
        await fake.close()


async def test_bot_uses_quoted_image(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(fake)
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router) as bot:

            async def fake_fetch(url: str) -> str:
                return "data:image/png;base64,AAAA"

            bot._fetch_image = fake_fetch

            await fake.send_event(
                group_event(
                    [
                        {"type": "reply", "data": {"id": "999"}},
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 这是什么"}},
                    ],
                    raw_message="[CQ:reply,id=999]@小助手 这是什么",
                    message_id=10002,
                )
            )
            await wait_sends(fake)

            assert fake.get_msg_calls, "bot did not fetch the quoted message"
            content = router.calls[-1][1]["content"]
            assert isinstance(content, list)
            assert any(part.get("type") == "image_url" for part in content), (
                "quoted image was not attached to the prompt"
            )
    finally:
        await fake.close()


async def test_bot_replies_to_poke(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
        max_direct_replies_per_hour=100,
    )
    router = FakeRouter()
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "notify",
                    "sub_type": "poke",
                    "time": int(time.time()),
                    "self_id": 10001,
                    "group_id": 123456,
                    "user_id": 10002,
                    "target_id": 10001,
                }
            )
            sent = await wait_sends(fake)

            assert "你好呀" in text_of(sent[0])
            assert router.calls, "LLM was not called for poke"
    finally:
        await fake.close()


async def test_muting_the_bot_is_logged_with_the_operator(store, caplog):
    fake = FakeOneBotServer()
    await fake.start()
    try:
        async with running_bot(fake, e2e_settings(fake), store, FakeRouter()):
            caplog.set_level(logging.INFO, logger="app.bot")
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_ban",
                    "sub_type": "ban",
                    "time": int(time.time()),
                    "self_id": 10001,
                    "group_id": 123456,
                    "operator_id": 987654,
                    "user_id": 10001,
                    "duration": 2505600,
                }
            )
            # Someone else being muted is not her business.
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_ban",
                    "sub_type": "ban",
                    "time": int(time.time()),
                    "self_id": 10001,
                    "group_id": 123456,
                    "operator_id": 987654,
                    "user_id": 10002,
                    "duration": 600,
                }
            )
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_ban",
                    "sub_type": "lift_ban",
                    "time": int(time.time()),
                    "self_id": 10001,
                    "group_id": 123456,
                    "operator_id": 987654,
                    "user_id": 10001,
                    "duration": 0,
                }
            )
            await asyncio.sleep(0.2)
            lines = [
                record.getMessage()
                for record in caplog.records
                if record.name == "app.bot" and "muted" in record.getMessage()
            ]
            assert lines == [
                "bot muted group=123456 operator=987654 duration=2505600s",
                "bot unmuted group=123456 operator=987654",
            ]
            # A mute is worth a warning: it is why she stops answering.
            levels = [
                record.levelno
                for record in caplog.records
                if record.name == "app.bot" and "bot muted" in record.getMessage()
            ]
            assert levels == [logging.WARNING]
    finally:
        await fake.close()


# ---------- poke replies vary and carry the daily count ----------


async def test_repeated_pokes_get_varying_prompts(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter()
    settings = e2e_settings(
        fake,
        poke_enabled=True,
        poke_bot_prob=1.0,
        poke_cooldown_seconds=0,
        max_direct_replies_per_hour=100,
    )
    try:
        async with running_bot(fake, settings, store, router):
            for index, user in enumerate((200, 201, 202)):
                await fake.send_event(
                    {
                        "post_type": "notice",
                        "notice_type": "notify",
                        "sub_type": "poke",
                        "time": int(time.time()),
                        "self_id": 10001,
                        "group_id": 123456,
                        "user_id": user,
                        "target_id": 10001,
                    }
                )
                await asyncio.sleep(0.15)
            sent = await wait_sends(fake, 3)

            # Each poke was answered, and the prompt told her it was the
            # Nth poke of the day, so the replies do not all match.
            assert len(router.calls) == 3
            first = router.calls[0][1]["content"]
            third = router.calls[2][1]["content"]
            # The count is internal: the first poke never mentions one, and
            # later prompts use it for tone only, with an explicit gag rule.
            assert "次有人拍你" not in first
            assert "拍过你 3 次" in third
            assert "绝不要把次数说出口" in third
            assert "张三" in third or "200" in third or "201" in third or "202" in third
            # The anti-tic rules ride along in the system prompt.
            assert "口头禅" in router.calls[0][0]["content"]
    finally:
        await fake.close()
