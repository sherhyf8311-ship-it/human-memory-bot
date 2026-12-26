"""Isolated routing and delivery tests, never a source of bot memory."""

import asyncio
import time
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from app.batch import Burst
from app.bot import QQBot
from app.onebot import IncomingMessage, OneBotError
from app.turn import Turn, asks_about_image, voice_intent
from tests.fakes import FakeRouter
from tests.helpers import make_settings


def msg(uid, mid, text, *, at=False, images=(), group=1):
    return IncomingMessage(
        None,
        mid,
        group,
        uid,
        f"person-{uid}",
        text,
        int(time.time()),
        at,
        False,
        False,
        {},
        images=list(images),
    )


def setup(store, *answers, **kwargs):
    client = AsyncMock()
    client.self_id = 10001
    client.self_name = "bot"
    client.send_group_segments.return_value = 901
    client.group_poke.return_value = True
    s = make_settings(
        batch_enabled=True, random_reply_min_gap_seconds=0, active_poke_prob=1, **kwargs
    )
    return QQBot(
        settings=s,
        store=store,
        client=client,
        router=FakeRouter(*answers),
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )


async def test_mention_wins_over_later_unrelated_media_and_voice(store):
    bot = setup(store, '{"speak":true}\n收到', voice_enabled=True)
    bot._fetch_image = AsyncMock()
    bot._try_send_voice = AsyncMock()
    first = msg(7, 41, "文字就好", at=True)
    bystander = msg(8, 42, "发条语音[表情包]", images=["other"])
    await bot._handle_burst(1, Burst([first, bystander], directed=True))
    bot._fetch_image.assert_not_awaited()
    bot._try_send_voice.assert_not_awaited()
    assert bot.client.send_group_segments.await_args.kwargs["reply_to"] == 41
    bot.client.group_poke.assert_awaited_once_with(1, 7)
    prompt = bot.router.calls[0][1]["content"]
    assert "主要回应第1条" in prompt and "person-8" in prompt


async def test_silent_direct_call_survives_interruption_and_fallback(store):
    bot = setup(store, '{"speak":false}', "收到", silent_group_ids="1")
    await bot._handle_burst(
        1, Burst([msg(7, 42, "提问", at=True), msg(8, 43, "旁白")], True)
    )
    assert len(bot.router.calls) == 2
    assert "提问" in bot.router.calls[1][-1]["content"]
    assert "旁白" not in bot.router.calls[1][-1]["content"]
    assert bot.client.send_group_segments.await_args.kwargs["reply_to"] == 42
    bot.client.group_poke.assert_not_awaited()


def test_sticker_then_text_still_attaches_the_sticker():
    sticker = msg(7, 41, "[表情包]", images=["gif-url"])
    follow = msg(7, 42, "哈哈哈")
    turn = Turn(focus=follow, thread=(sticker, follow), position=2, calls=())
    assert turn.picture_source() is sticker
    assert asks_about_image("这个gif什么意思")


async def test_sticker_after_text_is_fetched_for_vision(store):
    bot = setup(store, '{"speak":true}\n看到了')
    bot._fetch_image = AsyncMock(return_value="data:image/gif;base64,AA==")
    sticker = msg(7, 41, "[表情包]", images=["gif-url"])
    follow = msg(7, 42, "哈哈哈")
    await bot._handle_burst(1, Burst([sticker, follow]))
    bot._fetch_image.assert_awaited_once_with("gif-url")


async def test_media_priority_and_direct_image_ownership(store):
    bot = setup(store, '{"speak":false}')
    focus = msg(7, 42, "这是什么", at=True, images=["own1", "own2", "own3"])
    focus.reply_id = 33
    bot.client.get_msg.return_value = {
        "group_id": 1,
        "message": [{"type": "image", "data": {"url": "https://example.invalid/q"}}],
    }
    bot._fetch_image = AsyncMock(side_effect=lambda url: "data:" + url)
    before = msg(8, 41, "[图片]", images=["other1", "other2", "other3"])
    await bot._handle_burst(1, Burst([before, focus], True))
    assert [c.args[0] for c in bot._fetch_image.await_args_list[:3]] == [
        "https://example.invalid/q",
        "own1",
        "own2",
    ]
    assert all("other" not in c.args[0] for c in bot._fetch_image.await_args_list)


async def test_no_implicit_cross_sender_lookup(store):
    bot = setup(store)
    await store.add_message(
        group_id=1,
        message_id=41,
        user_id=8,
        nickname="B",
        content="[表情包]",
        ts=int(time.time()) - 2,
    )
    await bot._enrich_quoted_images(msg(7, 42, "这是什么"))
    bot.client.get_msg.assert_not_awaited()


@pytest.mark.parametrize(
    "text, expected",
    [
        ("语音包不错", "auto"),
        ("给我来段语音", "voice"),
        ("别发语音了", "text"),
        ("语音听不了", "text"),
        # Real-world-style requests that used to slip through (anonymized).
        ("快点发杂口杂口的语音", "voice"),
        ("发杂口杂口的语音", "voice"),
        ("可以发“杂口，杂口”的语音吗？求你了。", "voice"),
        ("能不能发语音说“咋口，咋口”", "voice"),
        ("能不能发个语音", "voice"),
        ("可不可以发个语音", "voice"),
        ("要不要发个语音", "voice"),
        # Negations still win, including the A-not-A forms.
        ("能不能不发语音", "text"),
        ("不要发杂口杂口的语音", "text"),
        ("不要发很长很长的语音", "text"),
    ],
)
def test_intent(text, expected):
    assert voice_intent([text]) == expected


async def test_opt_out_of_random_voice(store):
    bot = setup(store, '{"speak":true}\n收到')
    bot._voice_wanted = lambda *a, **kw: True
    bot._try_send_voice = AsyncMock()
    await bot._handle_burst(1, Burst([msg(7, 41, "别发语音了", at=True)], True))
    bot._try_send_voice.assert_not_awaited()
    bot.client.send_group_segments.assert_awaited_once()


@pytest.mark.parametrize("outcome", [None, TimeoutError(), OneBotError("refused")])
async def test_voice_unknown_is_not_repeated(store, outcome):
    bot = setup(store)
    bot.voice.synthesize = AsyncMock(return_value=b"audio")
    bot._voice_wanted = lambda *a, **kw: True
    bot.client.send_group_segments.side_effect = [outcome, 900, 901]
    result = await bot._send_bubbles(
        1, ["一", "二"], sticker=None, directed=True, reply_to=41
    )
    if isinstance(outcome, OneBotError):
        assert bot.client.send_group_segments.await_count == 3 and result == 901
    else:
        assert bot.client.send_group_segments.await_count == 1 and result is None
    bot.voice.synthesize.assert_awaited_once_with("一，二")


async def test_stop_after_first_failed_bubble(store):
    bot = setup(store)
    bot.client.send_group_segments.side_effect = [
        OneBotError("retcode 1200: 拒绝"),
        900,
    ]
    await bot._send_bubbles(1, ["一", "二"], sticker=None, directed=True, reply_to=41)
    bot.client.send_group_segments.assert_awaited_once()
    assert not bot._is_muted(1)


async def test_room_queue_keeps_order_without_blocking_other_rooms(store):
    bot = setup(store)
    seen = []

    async def check(gid):
        async with bot._turn_slot(gid):
            seen.append(gid)

    async with bot._turn_slot(1):
        waiting = asyncio.create_task(check(1))
        await asyncio.wait_for(check(2), 1)
        assert seen == [2]
    await waiting
    assert seen == [2, 1]


async def test_proactive_rechecks_quiet_after_generation(store):
    bot = setup(store, proactive_group_ids="1", proactive_chance=1)

    async def plan(_):
        bot._latest_human[1] = 10
        return ["开场"], "quiet"

    bot._plan_proactive = plan
    await bot._proactive_turn(1)
    bot.client.send_group_segments.assert_not_awaited()
    bot.client.group_poke.assert_not_awaited()


async def test_partial_action_feedback_suppresses_false_success_and_poke(store):
    bot = setup(
        store,
        '{"speak":true,"management":"act","manage":[{"do":"mute","qq":300,"target_name":"刷屏怪","minutes":5,"intent":"requested","source":1},'
        '{"do":"kick","qq":301,"target_name":"路人","intent":"autonomous","source":0}]}\n准备处理',
        manage_group_ids="1",
        owner_qqs="7",
    )
    bot.client.group_member_list.return_value = [
        {"user_id": 10001, "role": "owner"},
        {"user_id": 300, "nickname": "刷屏怪"},
        {"user_id": 301, "nickname": "路人"},
    ]
    bot.client.group_manage.return_value = None
    await bot._handle_burst(1, Burst([msg(7, 41, "把刷屏怪禁言五分钟", at=True)], True))
    bot.client.group_manage.assert_awaited_once()
    sent = bot.client.send_group_segments.await_args.args[1]
    assert "都处理好了" not in str(sent) and "只确认了1项" in str(sent)
    bot.client.group_poke.assert_not_awaited()


async def test_no_speech_on_management_only_turn_without_actions(store):
    bot = setup(store, '{"speak":true,"management":"chat"}\n插嘴', manage_group_ids="1")
    bot.settings.random_reply_min_gap_seconds = 600
    await store.add_message(
        group_id=1,
        message_id=41,
        user_id=10001,
        nickname="B",
        content="存在",
        ts=int(time.time()) - 2,
        is_bot=True,
    )
    bot.client.group_member_list.return_value = [{"user_id": 10001, "role": "owner"}]
    await bot._handle_burst(1, Burst([msg(7, 42, "输入")]))
    assert len(bot.router.calls) == 1
    bot.client.send_group_segments.assert_not_awaited()


def test_persona_trial_is_room_scoped(tmp_path):
    bot = setup(
        None,
        trial_persona_group_ids="1",
        trial_persona_file=str(tmp_path / "trial.md"),
        persona_file=str(tmp_path / "original.md"),
    )
    (tmp_path / "trial.md").write_text("trial", encoding="utf8")
    (tmp_path / "original.md").write_text("old", encoding="utf8")
    assert bot._persona(1) == "trial" and bot._persona(2) == "old"
