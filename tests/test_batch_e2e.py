from __future__ import annotations

import asyncio
import base64
import json
import time

from tests.fakes import (
    PNG_BYTES,
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    image_segments,
    running_bot,
    text_of,
    types_of,
    wait_sends,
)

DECLINE = '{"speak": false, "reason": "别人在聊私事"}'
SINGLE = '{"speak": true, "reason": "想插一句"}\n嗯……这个我也想知道。'
THREE = (
    '{"speak": true, "reason": "想接话"}\n'
    "诶，真的吗。\n"
    "那月亮今晚应该很亮。\n"
    "你们别聊太晚。"
)


def burst_settings(fake, **overrides):
    values = dict(
        batch_enabled=True,
        batch_debounce_seconds=0.15,
        batch_direct_debounce_seconds=0.05,
        batch_max_wait_seconds=2.0,
        batch_max_messages=12,
        random_reply_min_gap_seconds=0,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


async def test_several_messages_become_one_turn(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(SINGLE)
    try:
        async with running_bot(fake, burst_settings(fake), store, router):
            for index in range(3):
                await fake.send_event(
                    group_event(
                        [{"type": "text", "data": {"text": f"消息{index}随便聊聊"}}],
                        user_id=10002 + index,
                        message_id=301 + index,
                    )
                )
                await asyncio.sleep(0.02)
            sent = await wait_sends(fake)

            # Three messages, one model call, one reply.
            assert len(router.calls) == 1
            assert len(sent) == 1
            prompt = router.calls[0][1]["content"]
            assert "消息0随便聊聊" in prompt
            assert "消息2随便聊聊" in prompt
            assert "嗯……这个我也想知道。" in text_of(sent[0])
    finally:
        await fake.close()


async def test_the_bot_can_stay_silent(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DECLINE)
    try:
        async with running_bot(fake, burst_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "他们两个人聊自己的事"}}],
                    message_id=311,
                )
            )
            await asyncio.sleep(0.6)
            assert router.calls, "the model should still have been asked"
            assert fake.received == [], "declining means no message at all"
    finally:
        await fake.close()


async def test_one_turn_can_be_three_bubbles(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(THREE)
    try:
        async with running_bot(fake, burst_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "你们今晚看月亮了吗"}}],
                    message_id=321,
                )
            )
            sent = await wait_sends(fake, 3)

            assert [text_of(item) for item in sent] == [
                "诶，真的吗。",
                "那月亮今晚应该很亮。",
                "你们别聊太晚。",
            ]
            # Nothing was aimed at the bot, so no bubble quotes a message.
            assert [types_of(item) for item in sent] == [["text"], ["text"], ["text"]]
    finally:
        await fake.close()


async def test_bubbles_are_capped_one_message_per_at(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": false}\n好吧\n不过\n还有\n第四句')
    try:
        async with running_bot(
            fake, burst_settings(fake, reply_max_bubbles=2), store, router
        ):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 在吗"}},
                    ],
                    message_id=331,
                )
            )
            sent = await wait_sends(fake, 2)
            assert [text_of(item) for item in sent] == ["好吧", "不过"]
    finally:
        await fake.close()


async def test_mention_always_gets_an_answer(store):
    fake = FakeOneBotServer()
    await fake.start()
    # Even when the model declines, a direct mention must be answered.
    router = FakeRouter('{"speak": false, "reason": "沉默"}', "在的。")
    try:
        async with running_bot(fake, burst_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 你在吗"}},
                    ],
                    message_id=341,
                )
            )
            sent = await wait_sends(fake)

            assert text_of(sent[0]) == "在的。"
            assert types_of(sent[0])[0] == "reply"
    finally:
        await fake.close()


async def test_configured_keyword_still_forces_a_reply(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DECLINE, "这个确实不错。")
    try:
        async with running_bot(
            fake, burst_settings(fake, reply_keywords="测试词"), store, router
        ):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "今天测试词真不错"}}],
                    message_id=351,
                )
            )
            sent = await wait_sends(fake)

            assert text_of(sent[0]) == "这个确实不错。"
    finally:
        await fake.close()


async def test_own_message_gap_silences_the_burst(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(SINGLE)
    try:
        async with running_bot(
            fake, burst_settings(fake, random_reply_min_gap_seconds=3600), store, router
        ):
            # Pretend the bot just spoke in this group.
            await store.add_message(
                message_id=1,
                group_id=123456,
                user_id=10001,
                nickname="小助手",
                content="刚才说过一句",
                ts=int(__import__("time").time()),
                is_bot=True,
            )
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "接着大家聊别的话题"}}],
                    message_id=361,
                )
            )
            await asyncio.sleep(0.5)
            assert router.calls == []
            assert fake.received == []
    finally:
        await fake.close()


async def test_sticker_marker_inside_a_bubble(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"speak": true}\n好耶[表情包:1]\n那我也去。')
    try:
        (tmp_path / "stickers").mkdir()
        (tmp_path / "stickers" / "1.png").write_bytes(PNG_BYTES)
        await store.add_sticker(
            sticker_id=1,
            filename="1.png",
            name="笑到打滚的鸽子",
            tags=["开心"],
            triggers=[],
            content_type="image/png",
            size=len(PNG_BYTES),
            source_user=999,
        )
        async with running_bot(
            fake,
            burst_settings(
                fake,
                sticker_enabled=True,
                sticker_offer_prob=1.0,
                sticker_dir=str(tmp_path / "stickers"),
            ),
            store,
            router,
        ):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 今天好开心"}},
                    ],
                    message_id=371,
                )
            )
            sent = await wait_sends(fake, 2)

            # The sticker rides along with the last bubble of the turn.
            assert text_of(sent[0]) == "好耶"
            assert types_of(sent[0]) == ["reply", "text"]
            assert types_of(sent[1]) == ["text", "image"]
            image = image_segments(sent[1])[0]["data"]
            assert image["subType"] == 1
            assert base64.b64decode(image["file"][len("base64://") :]) == PNG_BYTES
    finally:
        await fake.close()


# ---------- only a sent message spends a slot ----------


async def test_staying_silent_does_not_spend_the_hourly_budget(store):
    fake = FakeOneBotServer()
    await fake.start()
    # The model declines nine times and then wants to say something.
    router = FakeRouter(*([DECLINE] * 9 + [SINGLE]))
    try:
        async with running_bot(
            fake, burst_settings(fake, max_replies_per_hour=1), store, router
        ):
            for index in range(10):
                await fake.send_event(
                    group_event(
                        [
                            {
                                "type": "text",
                                "data": {"text": f"第{index}句闲聊，大家随便说说"},
                            }
                        ],
                        user_id=10002 + index,
                        message_id=380 + index,
                    )
                )
                await asyncio.sleep(0.35)

            # Every burst was still read, and the one thing she wanted to say
            # was not blocked by nine decisions to say nothing.
            assert len(router.calls) == 10
            assert len(fake.received) == 1
    finally:
        await fake.close()


async def test_a_silent_turn_does_not_start_a_cooldown(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DECLINE, SINGLE)
    try:
        async with running_bot(
            fake,
            burst_settings(
                fake, reply_cooldown_seconds=3600, per_user_cooldown_seconds=3600
            ),
            store,
            router,
        ):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "他们在聊自己的事"}}],
                    message_id=390,
                )
            )
            await asyncio.sleep(0.5)
            assert len(router.calls) == 1
            assert fake.received == []

            # The same person talks again a moment later and is still heard.
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "不过这个我也想聊聊"}}],
                    message_id=391,
                )
            )
            sent = await wait_sends(fake)
            assert "嗯……这个我也想知道。" in text_of(sent[0])
    finally:
        await fake.close()


async def test_a_sent_message_still_spends_the_hourly_budget(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(SINGLE)
    try:
        async with running_bot(
            fake, burst_settings(fake, max_replies_per_hour=1), store, router
        ):
            for index in range(2):
                await fake.send_event(
                    group_event(
                        [
                            {
                                "type": "text",
                                "data": {"text": f"第{index}轮大家随便聊聊"},
                            }
                        ],
                        user_id=10002 + index,
                        message_id=395 + index,
                    )
                )
                await asyncio.sleep(0.5)

            # The cap holds: with nothing left to spend, the second burst is
            # not even read.
            assert len(fake.received) == 1
            assert len(router.calls) == 1
    finally:
        await fake.close()


async def test_news_feed_keywords_do_not_force_a_reply_in_the_override_group(store):
    fake = FakeOneBotServer()
    await fake.start()
    # The model declines; in the override group that means silence even for a
    # lore keyword, while another group still gets the keyword fallback.
    router = FakeRouter(DECLINE, "月亮确实很亮。")
    try:
        async with running_bot(
            fake,
            burst_settings(
                fake,
                reply_keywords="测试词,月亮",
                group_keyword_overrides="999:",
            ),
            store,
            router,
        ):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "【测试词】4.0版本资讯汇总"}}],
                    group_id=999,
                    message_id=411,
                )
            )
            await asyncio.sleep(0.6)
            # No keyword force-reply in the override group.
            assert len(router.calls) == 1
            assert fake.received == []

            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "【测试词】4.0版本资讯汇总"}}],
                    group_id=888,
                    message_id=412,
                )
            )
            sent = await wait_sends(fake)
            assert "月亮确实很亮。" in text_of(sent[0])
    finally:
        await fake.close()


async def test_a_reply_to_her_last_message_gets_answered_without_at(store):
    fake = FakeOneBotServer()
    await fake.start()
    # She spoke earlier in this group; the model first declines the new line
    # but flags it as a response to her, so the fallback answers anyway.
    router = FakeRouter(
        '{"speak": false, "reply_to_me": true, "reason": "在回应我"}',
        "当然是真的，我什么时候骗过你。",
    )
    try:
        async with running_bot(fake, burst_settings(fake), store, router) as bot:
            await store.add_message(
                message_id=420,
                group_id=123456,
                user_id=10001,
                nickname="小助手",
                content="月亮今晚特别亮。",
                ts=int(time.time()) - 120,
                is_bot=True,
            )
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "真的假的？"}}],
                    message_id=421,
                )
            )
            sent = await wait_sends(fake)

            assert "当然是真的" in text_of(sent[0])
            # No @ anywhere: the followup flag is what kept it alive.
            assert types_of(sent[0]) == ["text"]
            # The JSON contract with reply_to_me rides in the system prompt.
            assert "reply_to_me" in router.calls[0][0]["content"]
    finally:
        await fake.close()


async def test_a_plain_decline_without_the_flag_stays_silent(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DECLINE)
    try:
        async with running_bot(fake, burst_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "真的假的？"}}],
                    message_id=431,
                )
            )
            await asyncio.sleep(0.6)
            assert len(router.calls) == 1
            assert fake.received == []
    finally:
        await fake.close()
