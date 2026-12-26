"""Recalled messages: watch recent incoming messages and forward them to the owner."""

from __future__ import annotations

import asyncio
import base64
import time

from app.onebot import image_items_from_segments, message_text_from_segments
from app.recall_watch import RecallWatcher, recall_key
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    PNG_BYTES,
    e2e_settings,
    group_event,
    image_segments,
    private_event,
    running_bot,
    text_of,
)

OWNER = 999
FRIEND = 5151
GROUP = 123456


def recall_settings(fake, **overrides):
    values = dict(
        owner_qqs=str(OWNER),
        group_names=f"{GROUP}:示例群",
        recall_forward_enabled=True,
        recall_forward_seconds=120,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


async def wait_private(fake: FakeOneBotServer, count: int = 1) -> list[dict]:
    for _ in range(200):
        if len(fake.private_sent) >= count:
            break
        await asyncio.sleep(0.05)
    assert len(fake.private_sent) >= count, "bot did not forward enough private messages"
    return list(fake.private_sent)


def test_image_items_keep_url_file_and_skip_other_segments():
    items = image_items_from_segments(
        [
            {"type": "text", "data": {"text": "hi"}},
            {
                "type": "image",
                "data": {
                    "url": "https://example.invalid/a.jpg?a=1&amp;b=2",
                    "file": "A.jpg",
                    "subType": 0,
                },
            },
            {"type": "mface", "data": {"url": "https://example.invalid/b.gif"}},
        ]
    )
    assert items == [
        {
            "url": "https://example.invalid/a.jpg?a=1&b=2",
            "file": "A.jpg",
            "subType": "0",
        },
        {
            "url": "https://example.invalid/b.gif",
            "file": "",
            "subType": "0",
        },
    ]


def test_message_text_reads_text_and_placeholders():
    text = message_text_from_segments(
        [
            {"type": "reply", "data": {"id": "1"}},
            {"type": "text", "data": {"text": "看 "}},
            {"type": "at", "data": {"qq": "300", "name": "Alice"}},
            {"type": "text", "data": {"text": " "}},
            {"type": "image", "data": {"url": "https://example.invalid/a.jpg"}},
            {"type": "mface", "data": {"summary": "笑"}},
            {"type": "face", "data": {"id": "1"}},
            {"type": "record", "data": {}},
        ]
    )
    assert text == "看 @Alice [图片][表情包:笑][表情][语音]"


def test_watcher_matches_recall_and_respects_window():
    watcher = RecallWatcher(window_seconds=120)
    base = time.time()
    event = group_event(
        [{"type": "image", "data": {"url": "https://example.invalid/a.jpg"}}],
        user_id=300,
        nickname="Alice",
        message_id=501,
        group_id=GROUP,
    )
    assert watcher.watch(event, now=base) is not None
    notice = {
        "post_type": "notice",
        "notice_type": "group_recall",
        "group_id": GROUP,
        "user_id": 300,
        "operator_id": 300,
        "message_id": 501,
    }
    key = recall_key(notice)
    assert key == ("group", GROUP, 501)
    taken = watcher.take(key, now=base + 1.0)
    assert taken is not None and taken.images[0]["url"].endswith("a.jpg")
    assert watcher.take(key, now=base + 2.0) is None

    old = dict(event, message_id=502, time=int(base) - 200)
    watcher.watch(old, now=base)
    old_notice = dict(notice, message_id=502)
    assert watcher.take(recall_key(old_notice), now=base) is None


def test_watcher_handles_text_and_ignores_private_bot_or_empty():
    watcher = RecallWatcher()
    text_event = group_event(
        [{"type": "text", "data": {"text": "群友想吃瓜找我"}}],
        user_id=300,
        nickname="Alice",
        message_id=510,
        group_id=GROUP,
    )
    item = watcher.watch(text_event, now=time.time())
    assert item is not None and item.text == "群友想吃瓜找我"
    assert item.images == []

    event = private_event(FRIEND, "", nickname="好友甲", message_id=601)
    event["message"] = [
        {"type": "image", "data": {"url": "https://example.invalid/p.jpg", "file": "p.jpg"}}
    ]
    assert watcher.watch(event, self_id=10001, now=time.time()) is None
    notice = {"notice_type": "friend_recall", "user_id": FRIEND, "message_id": 601}
    assert recall_key(notice) is None

    own = dict(text_event, post_type="message_sent", message_id=602)
    assert watcher.watch(own, self_id=300, now=time.time()) is None
    empty = dict(text_event, message=[], message_id=603)
    assert watcher.watch(empty, now=time.time()) is None


async def test_recalled_animated_sticker_keeps_gif_bytes(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    gif = b"GIF89a" + b"\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x00\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
    try:
        async with running_bot(fake, recall_settings(fake), store, router) as bot:
            async def fake_download(url, **normalize):
                assert normalize == {"normalize": False}
                return gif, "image/gif"

            bot._download_image = fake_download
            await fake.send_event(
                group_event(
                    [
                        {
                            "type": "image",
                            "data": {
                                "url": "https://example.invalid/sticker.gif",
                                "file": "sticker.gif",
                                "subType": 1,
                            },
                        }
                    ],
                    user_id=300,
                    nickname="Alice",
                    message_id=531,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.1)
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 531,
                }
            )
            sent = await wait_private(fake, 2)
            assert "1 张图片" in text_of(sent[0])
            images = image_segments(sent[1])
            assert len(images) == 1
            data = images[0]["data"]
            assert data["subType"] == "1"
            assert data["summary"] == "[表情]"
            raw = base64.b64decode(data["file"].removeprefix("base64://"))
            assert raw == gif
            assert raw.startswith(b"GIF89a")
    finally:
        await fake.close()


async def test_recalled_message_goes_to_archive_group_when_present(store):
    fake = FakeOneBotServer()
    fake.groups = [
        {"group_id": 777001, "group_name": "小助手防撤回存档", "member_count": 2}
    ]
    await fake.start()
    router = FakeRouter("嗯")
    settings = recall_settings(
        fake,
        group_whitelist=str(GROUP),
        recall_forward_group_id=0,
    )
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "这条等会儿会被撤回"}}],
                    user_id=300,
                    nickname="Alice",
                    message_id=541,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.1)
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 541,
                }
            )
            for _ in range(100):
                if fake.received:
                    break
                await asyncio.sleep(0.05)
            assert fake.received, "recall should be archived in the dedicated group"
            assert int(fake.received[0]["group_id"]) == 777001
            assert "这条等会儿会被撤回" in text_of(fake.received[0])
            assert fake.private_sent == []
    finally:
        await fake.close()


async def test_recalled_faces_and_sticker_keep_original_segments(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [
                        {"type": "text", "data": {"text": "emoji "}},
                        {"type": "face", "data": {"id": "14", "sub_type": "1"}},
                        {"type": "face", "data": {"id": "1"}},
                        {
                            "type": "mface",
                            "data": {
                                "emoji_id": "abc",
                                "emoji_package_id": "123",
                                "key": "k",
                                "summary": "笑",
                            },
                        },
                    ],
                    user_id=300,
                    nickname="Alice",
                    message_id=521,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.1)
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 521,
                }
            )
            sent = await wait_private(fake, 1)
            assert len(sent) == 1
            segments = sent[0]["message"]
            assert [seg["type"] for seg in segments] == [
                "text",
                "text",
                "face",
                "face",
                "mface",
            ]
            assert "【撤回消息】" in segments[0]["data"]["text"]
            assert segments[1]["data"]["text"] == "emoji "
            assert segments[2]["data"] == {"id": "14", "sub_type": "1"}
            assert segments[3]["data"] == {"id": "1"}
            assert segments[4]["data"]["emoji_id"] == "abc"
            assert segments[4]["data"]["summary"] == "笑"
            assert "[表情]" not in text_of(sent[0])
    finally:
        await fake.close()


async def test_recalled_group_text_is_forwarded_to_owner(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router):
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "群友想吃瓜找我"}}],
                    user_id=300,
                    nickname="Alice",
                    message_id=501,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.1)
            notice = {
                "post_type": "notice",
                "notice_type": "group_recall",
                "group_id": GROUP,
                "user_id": 300,
                "operator_id": 300,
                "message_id": 501,
            }
            await fake.send_event(notice)
            sent = await wait_private(fake, 1)
            assert sent[0]["user_id"] == OWNER
            forward = text_of(sent[0])
            assert "【撤回消息】" in forward
            assert "示例群（123456）" in forward and "Alice（300）" in forward
            assert "群友想吃瓜找我" in forward
            assert fake.received == []

            # A repeated notice must not forward the same message twice.
            await fake.send_event(notice)
            await asyncio.sleep(0.2)
            assert len(fake.private_sent) == 1
    finally:
        await fake.close()


async def test_recalled_group_image_is_forwarded_to_owner(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router) as bot:
            async def fake_download(url, **normalize):
                return PNG_BYTES, "image/png"

            bot._download_image = fake_download
            await fake.send_event(
                group_event(
                    [
                        {
                            "type": "image",
                            "data": {
                                "url": "https://example.invalid/a.jpg",
                                "file": "A.jpg",
                            },
                        }
                    ],
                    user_id=300,
                    nickname="Alice",
                    message_id=511,
                    group_id=GROUP,
                )
            )
            await asyncio.sleep(0.1)
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 511,
                }
            )
            sent = await wait_private(fake, 2)
            assert sent[0]["user_id"] == OWNER
            caption = text_of(sent[0])
            assert "【撤回消息】" in caption
            assert "示例群（123456）" in caption and "Alice（300）" in caption
            assert "1 张图片" in caption
            images = image_segments(sent[1])
            assert images and images[0]["data"]["file"].startswith("base64://")
            assert fake.received == []
    finally:
        await fake.close()


async def test_private_chats_are_not_watched_or_forwarded(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router) as bot:
            async def fake_download(url, **normalize):
                return PNG_BYTES, "image/png"

            bot._download_image = fake_download
            event = private_event(FRIEND, "", nickname="好友甲", message_id=601)
            event["message"] = [
                {
                    "type": "image",
                    "data": {
                        "url": "https://example.invalid/p.jpg",
                        "file": "P.jpg",
                    },
                }
            ]
            await fake.send_event(event)
            await asyncio.sleep(0.15)
            assert fake.private_sent == []

            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "friend_recall",
                    "user_id": FRIEND,
                    "message_id": 601,
                }
            )
            await asyncio.sleep(0.25)
            assert fake.private_sent == []
            assert fake.get_msg_calls == []
    finally:
        await fake.close()


async def test_old_recall_is_not_forwarded(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router) as bot:
            async def fake_download(url, **normalize):
                return PNG_BYTES, "image/png"

            async def no_msg(message_id):
                raise RuntimeError("message gone")

            bot._download_image = fake_download
            bot.client.get_msg = no_msg
            old = group_event(
                [{"type": "text", "data": {"text": "旧消息"}}],
                user_id=300,
                nickname="Alice",
                message_id=502,
                group_id=GROUP,
                time=int(time.time()) - 200,
            )
            await fake.send_event(old)
            await asyncio.sleep(0.1)
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 502,
                }
            )
            await asyncio.sleep(0.25)
            assert fake.private_sent == []
    finally:
        await fake.close()


async def test_recall_falls_back_to_get_msg(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, recall_settings(fake), store, router) as bot:
            async def fake_download(url, **normalize):
                return PNG_BYTES, "image/png"

            bot._download_image = fake_download
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_recall",
                    "group_id": GROUP,
                    "user_id": 300,
                    "operator_id": 300,
                    "message_id": 777,
                }
            )
            sent = await wait_private(fake, 2)
            assert fake.get_msg_calls == [{"message_id": 777}]
            assert image_segments(sent[1])
    finally:
        await fake.close()
