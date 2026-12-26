from __future__ import annotations

import base64
import json
import time
from zoneinfo import ZoneInfo

import pytest

from app.memory.db import StickerRow
from app.onebot import IncomingMessage, parse_group_message
from app.prompts import build_chat_messages
from app.stickers import (
    StickerError,
    StickerManager,
    WindowLimiter,
    fallback_meta,
    normalize_image,
    parse_sticker_command,
    parse_sticker_marker,
    parse_sticker_meta,
    sniff_image,
)
from app.trigger import TriggerDecision, decide
from tests.fakes import PNG_BYTES, FakeRouter
from tests.helpers import make_settings

DESCRIPTION = json.dumps(
    {
        "name": "一脸困惑的少女",
        "tags": ["困惑", "问号"],
        "triggers": ["为什么", "什么情况"],
    },
    ensure_ascii=False,
)


def sticker(**overrides) -> StickerRow:
    values = dict(
        id=1,
        filename="1.png",
        name="笑到打滚的鸽子",
        tags=["开心"],
        triggers=["好耶"],
        content_type="image/png",
        size=len(PNG_BYTES),
        source_user=999,
        use_count=0,
        created_at=0,
        last_used_ts=0,
    )
    values.update(overrides)
    return StickerRow(**values)


def manager(store, tmp_path, *replies: str, **settings_overrides) -> StickerManager:
    settings = make_settings(
        sticker_enabled=True,
        sticker_dir=str(tmp_path / "stickers"),
        **settings_overrides,
    )
    return StickerManager(store=store, router=FakeRouter(*replies), settings=settings)


# ---------- marker parsing ----------


@pytest.mark.parametrize(
    "raw, expected_text, expected_id, first",
    [
        ("好呀[表情包:3]", "好呀", 3, False),
        ("[表情包:3]好呀", "好呀", 3, True),
        ("[表情包:3]", "", 3, True),
        ("【表情：12】晚安", "晚安", 12, True),
        ("晚安[表情包:#7]", "晚安", 7, False),
        ("[表情包:3]晚安[表情包:9]", "晚安", 3, True),
        ("没有标记的普通回复", "没有标记的普通回复", None, False),
        ("（[表情包:3]）好呀", "好呀", 3, True),
    ],
)
def test_parse_sticker_marker(raw, expected_text, expected_id, first):
    marked = parse_sticker_marker(raw)
    assert marked.text == expected_text
    assert marked.sticker_id == expected_id
    assert marked.sticker_first is first


def test_strict_parsing_drops_markers_without_a_number():
    marked = parse_sticker_marker("[表情包]哈哈[表情包:名字]", strict=True)
    assert marked.text == "哈哈"
    assert marked.sticker_id is None


def test_lenient_parsing_keeps_face_placeholder():
    # "[表情]" is how a QQ face appears in chat context; it is not ours to drop.
    marked = parse_sticker_marker("你发的[表情]好眼熟")
    assert marked.text == "你发的[表情]好眼熟"


# ---------- images and descriptions ----------


def test_sniff_image():
    assert sniff_image(PNG_BYTES) == "image/png"
    assert sniff_image(b"\xff\xd8\xff\xe1rest") == "image/jpeg"
    assert sniff_image(b"GIF89a\x01") == "image/gif"
    assert sniff_image(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_image(b"<html>not an image</html>") is None
    assert sniff_image(b"") is None


def test_parse_sticker_meta_tolerates_code_fence():
    meta = parse_sticker_meta(f"```json\n{DESCRIPTION}\n```")
    assert meta.name == "一脸困惑的少女"
    assert meta.tags == ["困惑", "问号"]
    assert meta.triggers == ["为什么", "什么情况"]


def test_parse_sticker_meta_rejects_single_character_triggers():
    meta = parse_sticker_meta('{"name":"x","tags":["哈"],"triggers":["好","哈哈"]}')
    assert meta.tags == ["哈"]
    assert meta.triggers == ["哈哈"]


def test_parse_sticker_meta_garbage_is_none():
    assert parse_sticker_meta("收到～这张图") is None
    assert parse_sticker_meta('{"facts":[]}') is None


def test_fallback_meta_uses_hint():
    meta = fallback_meta("晚安、睡觉")
    assert meta.name == "晚安、睡觉"
    assert meta.triggers == ["晚安", "睡觉"]
    assert fallback_meta("").triggers == []


# ---------- admin commands ----------


@pytest.mark.parametrize(
    "text, action, arg",
    [
        ("存表情", "add", ""),
        ("存表情包", "add", ""),
        ("存一下这张表情", "add", ""),
        ("保存表情：晚安", "add", "晚安"),
        ("添加表情 被夸的时候用", "add", "被夸的时候用"),
        ("批量存表情", "add_batch", ""),
        ("删表情 3", "delete", "3"),
        ("删除表情包 12", "delete", "12"),
        ("删掉所有表情", "delete", "all"),
        ("表情列表", "list", ""),
        ("你有哪些表情包", "list", ""),
        ("结束", "end", ""),
        ("好了", "end", ""),
    ],
)
def test_parse_sticker_command(text, action, arg):
    command = parse_sticker_command(text)
    assert command is not None
    assert (command.action, command.arg) == (action, arg)


@pytest.mark.parametrize(
    "text",
    [
        "这个表情包好搞笑",
        "我想学表情包制作，有人会吗",
        "存表情太麻烦了，能不能自动一点",
        "存表情这个功能你是什么时候学会的呀快说说看",
        "晚安",
    ],
)
def test_parse_sticker_command_ignores_chat(text):
    assert parse_sticker_command(text) is None


# ---------- limiter ----------


def test_window_limiter_gap_and_hourly_cap():
    now = [1000.0]
    limiter = WindowLimiter(min_gap=60, max_per_hour=2, clock=lambda: now[0])
    assert limiter.try_reserve() == (True, "ok")
    assert limiter.blocked_reason() == "gap"
    now[0] += 60
    assert limiter.try_reserve() == (True, "ok")
    now[0] += 60
    assert limiter.try_reserve() == (False, "hourly_limit")
    now[0] += 3600
    assert limiter.try_reserve() == (True, "ok")


# ---------- StickerManager ----------


async def test_save_describes_image_with_the_model(store, tmp_path):
    unit = manager(store, tmp_path, DESCRIPTION)

    row = await unit.save(PNG_BYTES, source_user=999, hint="管理员说这是困惑")

    assert row.id == 1
    assert row.name == "一脸困惑的少女"
    assert row.triggers == ["为什么", "什么情况"]
    assert row.content_type == "image/png"
    assert row.source_user == 999
    assert (tmp_path / "stickers" / "1.png").read_bytes() == PNG_BYTES
    content = unit.router.calls[0][1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "管理员说这是困惑" in content[0]["text"]
    assert [item.id for item in await store.list_stickers()] == [1]


async def test_save_falls_back_to_hint_when_description_is_unusable(store, tmp_path):
    unit = manager(store, tmp_path, "收到～这张图")

    row = await unit.save(PNG_BYTES, source_user=999, hint="晚安")

    assert row.name == "晚安"
    assert row.triggers == ["晚安"]
    # Without a hint the sticker still gets a usable, distinct name.
    unnamed = await unit.save(PNG_BYTES, source_user=999)
    assert unnamed.id == 2
    assert unnamed.name == "表情#2"


async def test_save_rejects_non_images_and_oversized(store, tmp_path):
    unit = manager(store, tmp_path, DESCRIPTION, sticker_max_bytes=10)

    with pytest.raises(StickerError):
        await unit.save(b"<html>", source_user=999)
    with pytest.raises(StickerError):
        await unit.save(PNG_BYTES, source_user=999)
    assert unit.router.calls == []
    assert await store.list_stickers() == []


async def test_catalog_matches_chat_first_and_trigger_picks_sticker(store, tmp_path):
    unit = manager(store, tmp_path)
    await store.add_sticker(
        sticker_id=1,
        filename="1.png",
        name="笑到打滚的鸽子",
        tags=["开心"],
        triggers=["好耶"],
        content_type="image/png",
        size=len(PNG_BYTES),
        source_user=999,
    )
    await store.add_sticker(
        sticker_id=2,
        filename="2.png",
        name="困到睡着的月亮",
        tags=["晚安"],
        triggers=["晚安"],
        content_type="image/png",
        size=len(PNG_BYTES),
        source_user=999,
    )

    catalog = await unit.catalog_for(("大家晚安啦",), 1)
    assert [item.id for item in catalog] == [2]
    assert len(await unit.catalog_for(("",), 5)) == 2
    assert await unit.catalog_for(("",), 0) == []

    match = await unit.match_trigger("晚安")
    assert match is not None and match.id == 2
    assert await unit.match_trigger("明天见，晚安啦") is not None
    assert await unit.match_trigger("我今天心情很好") is None
    # Long messages, links and other stickers are never trigger phrases.
    assert await unit.match_trigger("晚安" * 11) is None
    assert await unit.match_trigger("晚安 https://example.com/a") is None
    assert await unit.match_trigger("[表情包:滑稽]") is None
    assert await unit.match_trigger("[图片]晚安") is None


async def test_segments_mark_used_and_delete(store, tmp_path):
    unit = manager(store, tmp_path)
    row = await unit.save(PNG_BYTES, source_user=999)

    segments = unit.segments_for(row)
    assert segments[0]["type"] == "image"
    payload = segments[0]["data"]
    assert payload["file"] == "base64://" + base64.b64encode(PNG_BYTES).decode()
    assert payload["subType"] == 1
    assert payload["summary"] == "[表情]"

    await unit.mark_used(row)
    used = await store.get_sticker(1)
    assert used.use_count == 1 and used.last_used_ts > 0

    unit.settings = make_settings(
        sticker_enabled=True,
        sticker_dir=str(tmp_path / "stickers"),
        sticker_as_face=False,
    )
    plain = unit.segments_for(row)[0]["data"]
    assert "subType" not in plain and "summary" not in plain

    assert (await unit.delete(1)).id == 1
    assert not (tmp_path / "stickers" / "1.png").exists()
    assert unit.segments_for(row) is None
    assert await store.list_stickers() == []


# ---------- prompt and trigger policy ----------


def test_prompt_offers_sticker_catalog_only_when_given():
    msg = IncomingMessage(
        db_id=None,
        message_id=1,
        group_id=1,
        user_id=2,
        nickname="张三",
        text="今天好开心",
        ts=int(time.time()),
        is_at_bot=True,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    kwargs = dict(
        persona="你叫小助手。",
        settings=make_settings(),
        msg=msg,
        profile_facts=[],
        profile_summary="",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
    )

    with_catalog = build_chat_messages(**kwargs, sticker_catalog=[sticker()])[1][
        "content"
    ]
    without = build_chat_messages(**kwargs)[1]["content"]
    assert "[表情包:1] 笑到打滚的鸽子（开心）" in with_catalog
    assert "最多发一张" in with_catalog
    assert "表情包" not in without


def _message(text: str) -> IncomingMessage:
    return IncomingMessage(
        db_id=None,
        message_id=1,
        group_id=1,
        user_id=2,
        nickname="张三",
        text=text,
        ts=int(time.time()),
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )


def test_sticker_only_message_gets_no_text_reply():
    settings = make_settings(reply_random_prob=1.0)
    decision = decide(
        _message("[表情包:滑稽]"), settings, now=time.time(), last_bot_ts=0
    )
    assert decision is TriggerDecision.NONE
    text = "[表情包:滑稽]哈哈哈这个太好笑了"
    decision = decide(_message(text), settings, now=time.time(), last_bot_ts=0)
    assert decision is TriggerDecision.RANDOM


# ---------- OneBot parsing ----------


async def test_parse_reads_sticker_segments(store):
    base = {
        "post_type": "message",
        "message_type": "group",
        "time": 1760000000,
        "self_id": 10001,
        "message_id": 1,
        "group_id": 123456,
        "user_id": 10002,
        "sender": {"user_id": 10002, "nickname": "张三", "card": ""},
    }

    market = await parse_group_message(
        {
            **base,
            "message": [
                {
                    "type": "mface",
                    "data": {
                        "summary": "滑稽",
                        "url": "https://gxh.vip.qq.com/club/x/raw300.gif",
                        "key": "secret",
                    },
                }
            ],
        },
        10001,
        store,
    )
    assert market.text == "[表情包:滑稽]"
    assert market.images == ["https://gxh.vip.qq.com/club/x/raw300.gif"]

    sticker_image = await parse_group_message(
        {
            **base,
            "message": [
                {
                    "type": "image",
                    "data": {"subType": 7, "url": "https://example.com/a.gif"},
                }
            ],
        },
        10001,
        store,
    )
    assert sticker_image.text == "[表情包]"
    assert sticker_image.images == ["https://example.com/a.gif"]


def test_normalize_image_takes_first_frame_and_downscales():
    from io import BytesIO

    from PIL import Image

    frames = [
        Image.new("RGB", (2000, 1500), (255, 0, 0)),
        Image.new("RGB", (2000, 1500), (0, 0, 255)),
    ]
    buf = BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    data = buf.getvalue()
    out, content_type = normalize_image(data, "image/gif")
    assert content_type == "image/jpeg"
    with Image.open(BytesIO(out)) as image:
        assert max(image.size) <= 1280


def test_normalize_image_leaves_small_png_alone():
    assert normalize_image(PNG_BYTES, "image/png") == (PNG_BYTES, "image/png")
