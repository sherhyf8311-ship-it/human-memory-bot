from __future__ import annotations

import asyncio
import base64

from aiohttp import web
from zoneinfo import ZoneInfo

from app.bot import QQBot
from app.memory.db import StickerRow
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
from tests.helpers import make_settings

DESCRIPTION = '{"name":"一脸困惑的少女","tags":["困惑"],"triggers":["为什么"]}'
ADMIN = 999


def sticker_settings(fake, tmp_path, **overrides):
    return e2e_settings(
        fake,
        sticker_enabled=True,
        sticker_dir=str(tmp_path / "stickers"),
        random_reply_min_gap_seconds=0,
        **overrides,
    )


def stub_download(bot: QQBot, data: bytes = PNG_BYTES) -> list[str]:
    calls: list[str] = []

    async def download(url: str):
        calls.append(url)
        return data, "image/png"

    bot._download_image = download
    return calls


def at_text(text: str) -> list[dict]:
    """A command aimed at the bot: sticker commands need the @ to fire."""
    return [
        {"type": "at", "data": {"qq": "10001"}},
        {"type": "text", "data": {"text": f" {text}"}},
    ]


async def teach(store, tmp_path, **overrides) -> StickerRow:
    """Put a sticker straight into the store, bypassing the teaching flow."""
    values = dict(
        sticker_id=1,
        filename="1.png",
        name="笑到打滚的鸽子",
        tags=["开心"],
        triggers=[],
        content_type="image/png",
        size=len(PNG_BYTES),
        source_user=ADMIN,
    )
    values.update(overrides)
    (tmp_path / "stickers").mkdir(exist_ok=True)
    (tmp_path / "stickers" / values["filename"]).write_bytes(PNG_BYTES)
    return await store.add_sticker(**values)


# ---------- teaching ----------


async def test_admin_teaches_sticker_by_replying_to_a_picture(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            downloads = stub_download(bot)
            await fake.send_event(
                group_event(
                    [
                        {"type": "reply", "data": {"id": "999"}},
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 存表情"}},
                    ],
                    user_id=ADMIN,
                )
            )
            sent = await wait_sends(fake)

            assert fake.get_msg_calls == [{"message_id": 999}]
            assert downloads == ["https://example.com/quoted.png"]
            # Confirmation and the sticker travel in one message, text first.
            assert types_of(sent[0]) == ["reply", "text", "image"]
            assert "存好了 #1「一脸困惑的少女」" in text_of(sent[0])
            image = image_segments(sent[0])[0]["data"]
            assert image["subType"] == 1
            assert base64.b64decode(image["file"][len("base64://") :]) == PNG_BYTES

            stickers = await store.list_stickers()
            assert len(stickers) == 1
            assert stickers[0].triggers == ["为什么"]
            # The command itself never reaches memory.
            rows = await store.recent_messages(123456, 10)
            assert rows and all(row.is_bot for row in rows)
    finally:
        await fake.close()


async def test_admin_teaches_sticker_sent_before_the_command(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            stub_download(bot)
            await fake.send_event(
                group_event(
                    [{"type": "image", "data": {"url": "https://example.com/a.png"}}],
                    user_id=ADMIN,
                    message_id=501,
                )
            )
            await asyncio.sleep(0.2)
            await fake.send_event(
                group_event(
                    at_text("存表情 晚安"),
                    user_id=ADMIN,
                    message_id=502,
                )
            )
            sent = await wait_sends(fake)

            assert fake.get_msg_calls[-1] == {"message_id": 501}
            assert "存好了 #1「一脸困惑的少女」" in text_of(sent[0])
            assert len(await store.list_stickers()) == 1
    finally:
        await fake.close()


async def test_admin_teaches_sticker_sent_after_the_command(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            stub_download(bot)
            await fake.send_event(
                group_event(
                    at_text("存表情"),
                    user_id=ADMIN,
                    message_id=601,
                )
            )
            assert text_of((await wait_sends(fake))[0]) == "好，把表情包发出来吧。"

            await fake.send_event(
                group_event(
                    [{"type": "image", "data": {"url": "https://example.com/b.png"}}],
                    user_id=ADMIN,
                    message_id=602,
                )
            )
            sent = await wait_sends(fake, 2)
            assert "存好了 #1「一脸困惑的少女」" in text_of(sent[1])
            assert image_segments(sent[1])

            # One command stores one picture; later pictures are left alone.
            await fake.send_event(
                group_event(
                    [{"type": "image", "data": {"url": "https://example.com/c.png"}}],
                    user_id=ADMIN,
                    message_id=603,
                )
            )
            await asyncio.sleep(0.3)
            assert len(await store.list_stickers()) == 1
    finally:
        await fake.close()


async def test_batch_teaching_collects_several_pictures(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            stub_download(bot)
            await fake.send_event(
                group_event(
                    at_text("批量存表情"),
                    user_id=ADMIN,
                    message_id=701,
                )
            )
            assert "批量存" in text_of((await wait_sends(fake))[0])

            for index in range(3):
                await fake.send_event(
                    group_event(
                        [
                            {
                                "type": "image",
                                "data": {"url": f"https://example.com/{index}.png"},
                            }
                        ],
                        user_id=ADMIN,
                        message_id=710 + index,
                    )
                )
                await asyncio.sleep(0.1)
            sent = await wait_sends(fake, 4)
            confirmations = sent[1:]
            assert all("存好了" in text_of(item) for item in confirmations)
            # Batch mode confirms with text only, to keep the group quiet.
            assert not any(image_segments(item) for item in confirmations)
            assert [row.id for row in await store.list_stickers()] == [1, 2, 3]

            await fake.send_event(
                group_event(
                    at_text("好了"),
                    user_id=ADMIN,
                    message_id=720,
                )
            )
            assert text_of((await wait_sends(fake, 5))[4]) == "好，存完了。"
    finally:
        await fake.close()


async def test_non_admin_cannot_teach(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            stub_download(bot)
            await fake.send_event(
                group_event(
                    at_text("存表情"),
                    user_id=10002,
                    message_id=801,
                )
            )
            sent = await wait_sends(fake)
            # A mention always gets a chat reply, but never a sticker.
            assert "存好了" not in text_of(sent[0])
            assert not image_segments(sent[0])
            assert await store.list_stickers() == []
    finally:
        await fake.close()


async def test_commands_without_at_are_ordinary_chat(store, tmp_path):
    """An admin's plain "存表情"/"好了" must not fire or get swallowed."""
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter(DESCRIPTION)
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            stub_download(bot)
            for text in ("存表情", "好了", "表情列表"):
                await fake.send_event(
                    group_event(
                        [{"type": "text", "data": {"text": text}}],
                        user_id=ADMIN,
                        message_id=810 + len(text),
                    )
                )
            await asyncio.sleep(0.4)
            assert fake.received == []
            assert await store.list_stickers() == []
            # The messages went through the normal path into memory.
            rows = await store.recent_messages(123456, 10)
            assert [row.content for row in rows] == ["存表情", "好了", "表情列表"]
    finally:
        await fake.close()


async def test_admin_lists_and_deletes_stickers(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter()
    try:
        async with running_bot(
            fake, sticker_settings(fake, tmp_path), store, router
        ) as bot:
            await teach(store, tmp_path)
            await fake.send_event(
                group_event(
                    at_text("表情列表"),
                    user_id=ADMIN,
                    message_id=901,
                )
            )
            assert "#1 笑到打滚的鸽子" in text_of((await wait_sends(fake))[0])

            await fake.send_event(
                group_event(
                    at_text("删表情 1"),
                    user_id=ADMIN,
                    message_id=902,
                )
            )
            assert "删掉了 #1" in text_of((await wait_sends(fake, 2))[1])
            assert await store.list_stickers() == []
            assert not (tmp_path / "stickers" / "1.png").exists()
    finally:
        await fake.close()


# ---------- sending ----------


async def test_trigger_phrase_gets_the_sticker_alone(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter()
    try:
        async with running_bot(
            fake,
            sticker_settings(fake, tmp_path, sticker_trigger_prob=1.0),
            store,
            router,
        ):
            await teach(
                store, tmp_path, name="晚安月亮", tags=["晚安"], triggers=["晚安"]
            )
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "晚安"}}], message_id=701
                )
            )
            sent = await wait_sends(fake)

            assert types_of(sent[0]) == ["image"]
            image = image_segments(sent[0])[0]["data"]
            assert image["subType"] == 1
            assert base64.b64decode(image["file"][len("base64://") :]) == PNG_BYTES
            assert router.calls == [], "a sticker reaction must not call the model"

            # It counts as the bot speaking, so context remembers it.
            rows = await store.recent_messages(123456, 5)
            assert any(row.is_bot and "表情包:晚安月亮" in row.content for row in rows)
    finally:
        await fake.close()


async def test_model_can_attach_a_sticker_to_its_reply(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("好耶[表情包:1]")
    try:
        async with running_bot(
            fake,
            sticker_settings(fake, tmp_path, sticker_offer_prob=1.0),
            store,
            router,
        ):
            await teach(store, tmp_path)
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 今天好开心呀"}},
                    ],
                    message_id=711,
                )
            )
            sent = await wait_sends(fake)

            assert types_of(sent[0]) == ["reply", "text", "image"]
            assert text_of(sent[0]) == "好耶"
            assert "[表情包:1] 笑到打滚的鸽子（开心）" in router.calls[0][1]["content"]
    finally:
        await fake.close()


async def test_sticker_first_and_sticker_only_replies(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("[表情包:1]晚安", "[表情包:1]")
    try:
        async with running_bot(
            fake,
            sticker_settings(fake, tmp_path, sticker_offer_prob=1.0),
            store,
            router,
        ):
            await teach(store, tmp_path)
            for index in range(2):
                await fake.send_event(
                    group_event(
                        [
                            {"type": "at", "data": {"qq": "10001"}},
                            {"type": "text", "data": {"text": f" 晚安呀{index}"}},
                        ],
                        user_id=10002 + index,
                        message_id=721 + index,
                    )
                )
                await asyncio.sleep(0.1)
            sent = await wait_sends(fake, 2)

            assert types_of(sent[0]) == ["reply", "image", "text"]
            assert text_of(sent[0]) == "晚安"
            assert types_of(sent[1]) == ["reply", "image"]
    finally:
        await fake.close()


async def test_stickers_are_rate_limited_and_unknown_ids_ignored(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("好耶[表情包:1]", "好耶[表情包:1]", "好耶[表情包:99]")
    try:
        async with running_bot(
            fake,
            sticker_settings(
                fake, tmp_path, sticker_offer_prob=1.0, sticker_min_gap_seconds=3600
            ),
            store,
            router,
        ):
            await teach(store, tmp_path)
            for index in range(3):
                await fake.send_event(
                    group_event(
                        [
                            {"type": "at", "data": {"qq": "10001"}},
                            {"type": "text", "data": {"text": f" 好开心{index}"}},
                        ],
                        user_id=10002 + index,
                        message_id=731 + index,
                    )
                )
                await asyncio.sleep(0.1)
            sent = await wait_sends(fake, 3)

            # First sticker goes out, the second waits for the gap, and a
            # number the model made up is stripped instead of sent.
            assert [types_of(item) for item in sent] == [
                ["reply", "text", "image"],
                ["reply", "text"],
                ["reply", "text"],
            ]
            assert [text_of(item) for item in sent] == ["好耶", "好耶", "好耶"]
    finally:
        await fake.close()


async def test_trigger_phrase_is_ignored_when_reactions_are_off(store, tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter()
    try:
        async with running_bot(fake, sticker_settings(fake, tmp_path), store, router):
            await teach(store, tmp_path, triggers=["晚安"])
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "晚安"}}], message_id=741
                )
            )
            await asyncio.sleep(0.3)
            assert fake.received == []
    finally:
        await fake.close()


# ---------- downloading ----------


def _bot() -> QQBot:
    return QQBot(
        settings=make_settings(),
        store=None,
        router=None,
        client=None,
        extractor=None,
        tz=ZoneInfo("Asia/Shanghai"),
    )


async def _serve(handler) -> tuple[web.AppRunner, int]:
    app = web.Application()
    app.router.add_get("/img", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, site._server.sockets[0].getsockname()[1]


async def test_download_reads_the_whole_body():
    body = PNG_BYTES * 1000

    async def handler(request):
        response = web.StreamResponse(
            status=200, headers={"Content-Type": "application/octet-stream"}
        )
        await response.prepare(request)
        for offset in range(0, len(body), 1024):
            await response.write(body[offset : offset + 1024])
            await asyncio.sleep(0.002)
        await response.write_eof()
        return response

    runner, port = await _serve(handler)
    try:
        data, content_type = await _bot()._download_image(
            f"http://127.0.0.1:{port}/img"
        )
        # read(n) would hand back only the first chunk that arrived.
        assert data == body
        assert content_type == "image/png", "type should come from the bytes"
    finally:
        await runner.cleanup()


async def test_download_retries_with_the_url_as_referer():
    async def handler(request):
        if request.headers.get("Referer") != str(request.url):
            raise web.HTTPForbidden()
        return web.Response(status=200, body=PNG_BYTES, content_type="image/png")

    runner, port = await _serve(handler)
    try:
        data, _ = await _bot()._download_image(f"http://127.0.0.1:{port}/img")
        assert data == PNG_BYTES
    finally:
        await runner.cleanup()


async def test_download_rejects_oversized_and_non_images():
    async def handler(request):
        return web.Response(status=200, body=b"<html>" * 10, content_type="text/html")

    runner, port = await _serve(handler)
    try:
        bot = _bot()
        assert await bot._download_image(f"http://127.0.0.1:{port}/img") is None
        assert await bot._download_image("file:///etc/passwd") is None
    finally:
        await runner.cleanup()
