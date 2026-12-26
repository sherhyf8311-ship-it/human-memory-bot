from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from aiohttp import WSMsgType, web

from app.bot import QQBot
from app.llm.base import ChatResult
from app.memory.db import Store
from app.memory.extractor import MemoryExtractor
from app.onebot import OneBotClient
from tests.helpers import make_settings


def make_png() -> bytes:
    """A valid 1x1 green PNG, so tests never depend on a fixture file."""
    import struct
    import zlib

    def chunk(kind: bytes, payload: bytes) -> bytes:
        checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", checksum)
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\xff\x00"))
        + chunk(b"IEND", b"")
    )


PNG_BYTES = make_png()


class FakeRouter:
    """Hands out canned replies in order; the last one repeats."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies) or ["你好呀，我是小助手。"]
        self.calls: list[list[dict[str, str]]] = []

    async def chat(
        self,
        messages,
        *,
        mode="chat",
        max_tokens=None,
        temperature=None,
    ):
        self.calls.append(messages)
        if len(self.replies) > 1:
            reply = self.replies.pop(0)
        else:
            reply = self.replies[0]
        return ChatResult(reply, "fake")

    def status(self):
        return {"fake": {"available": True}}

    def stats(self):
        return {"requests": len(self.calls)}

    def apply_config(self, config):
        """Hot-route swap hook, mirrors LLMRouter.apply_config."""
        self.applied = getattr(self, "applied", [])
        self.applied.append(config)


class FakeOneBotServer:
    def __init__(self) -> None:
        self.ws: web.WebSocketResponse | None = None
        self.received: list[dict] = []
        self.pokes: list[dict] = []
        # Private messages sent, and friend-request decisions made.
        self.private_sent: list[dict] = []
        self.friend_actions: list[dict] = []
        self.delete_friend_calls: list[dict] = []
        # Existing friends as QQ lists them for get_friend_list.
        self.friends: list[dict] = []
        # Groups QQ lists for get_group_list.
        self.groups: list[dict] = []
        # set_group_* calls the bot made, and the member list it will be given.
        self.manage_calls: list[dict] = []
        # When set, every management call (set_group_*, announcements) is
        # refused the way QQ refuses it.
        self.manage_fail: bool = False
        self.members: list[dict] | None = None
        # The group's announcements as LLBot lists them (_get_group_notice).
        self.notices: list[dict] = []
        # Join requests as LLBot lists them (get_group_system_msg): dicts of
        # request_id, requester_uin, requester_nick, message, group_id, checked.
        self.join_requests: list[dict] = []
        self.get_msg_calls: list[dict] = []
        self.quoted_image_url = "https://example.com/quoted.png"
        self.port = 0
        self._runner: web.AppRunner | None = None

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]

    async def _handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                continue
            data = json.loads(message.data)
            action = data.get("action")
            echo = data.get("echo")
            if action == "get_login_info":
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"user_id": 10001, "nickname": "小助手"},
                        "echo": echo,
                    }
                )
            elif action == "get_msg":
                self.get_msg_calls.append(data.get("params") or {})
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "message": [
                                {
                                    "type": "image",
                                    "data": {"url": self.quoted_image_url},
                                }
                            ]
                        },
                        "echo": echo,
                    }
                )
            elif action == "group_poke":
                self.pokes.append(data.get("params") or {})
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": None, "echo": echo}
                )
            elif action == "set_group_admin":
                # QQ applies the change; the verifier re-reads this list.
                params = data.get("params") or {}
                if not self.manage_fail and self.members is not None:
                    self.members = [
                        dict(item, role="admin" if params["enable"] else "member")
                        if item.get("user_id") == params["user_id"]
                        else dict(item)
                        for item in self.members
                    ]
                self.manage_calls.append({"action": action, **params})
                if self.manage_fail:
                    await ws.send_json(
                        {
                            "status": "failed",
                            "retcode": 1200,
                            "data": None,
                            "message": "操作失败",
                            "echo": echo,
                        }
                    )
                else:
                    await ws.send_json(
                        {"status": "ok", "retcode": 0, "data": None, "echo": echo}
                    )
            elif action == "get_group_member_list":
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {} if self.members is None else self.members,
                        "echo": echo,
                    }
                )
            elif action == "_get_group_notice":
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": self.notices, "echo": echo}
                )
            elif action == "get_group_system_msg":
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {
                            "invited_requests": [],
                            "join_requests": self.join_requests,
                        },
                        "echo": echo,
                    }
                )
            elif action == "get_group_list":
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": self.groups, "echo": echo}
                )
            elif action.startswith("set_group_") or action in (
                "_send_group_notice",
                "_delete_group_notice",
            ):
                self.manage_calls.append(
                    {"action": action, **(data.get("params") or {})}
                )
                if self.manage_fail:
                    await ws.send_json(
                        {
                            "status": "failed",
                            "retcode": 1200,
                            "data": None,
                            "message": "操作失败",
                            "echo": echo,
                        }
                    )
                else:
                    await ws.send_json(
                        {"status": "ok", "retcode": 0, "data": None, "echo": echo}
                    )
            elif action == "send_private_msg":
                self.private_sent.append(data.get("params") or {})
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"message_id": 30000 + len(self.private_sent)},
                        "echo": echo,
                    }
                )
            elif action == "get_friend_list":
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": self.friends, "echo": echo}
                )
            elif action == "set_friend_add_request":
                self.friend_actions.append(data.get("params") or {})
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": None, "echo": echo}
                )
            elif action == "delete_friend":
                self.delete_friend_calls.append(data.get("params") or {})
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": None, "echo": echo}
                )
            elif action == "send_group_msg":
                self.received.append(data.get("params") or {})
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"message_id": 20000 + len(self.received)},
                        "echo": echo,
                    }
                )
            else:
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": {}, "echo": echo}
                )
        return ws

    async def send_event(self, event: dict) -> None:
        assert self.ws is not None
        await self.ws.send_json(event)

    async def close(self) -> None:
        if self.ws is not None and not self.ws.closed:
            await self.ws.close()
        if self._runner is not None:
            await self._runner.cleanup()


def group_event(
    message,
    *,
    user_id: int = 10002,
    nickname: str = "张三",
    message_id: int | None = None,
    group_id: int = 123456,
    role: str = "",
    **extra: Any,
) -> dict:
    return {
        "post_type": "message",
        "message_type": "group",
        "sub_type": "normal",
        "time": int(time.time()),
        "self_id": 10001,
        "message_id": message_id or int(time.time() * 1000) % 1_000_000_000,
        "group_id": group_id,
        "user_id": user_id,
        "sender": {"user_id": user_id, "nickname": nickname, "card": "", "role": role},
        "message": message,
        "raw_message": "ignored",
        **extra,
    }


def join_request_event(
    *,
    user_id: int,
    group_id: int = 123456,
    flag: str = "",
    comment: str = "我是群友的朋友",
    invitor_id: int = 0,
    sub_type: str = "add",
    request_type: str = "group",
) -> dict:
    """A join request as LLBot pushes it. Its flag is "<group>|<seq>|<type>|<doubt>";
    a doubt flag of 1 marks a request QQ itself finds risky."""
    return {
        "post_type": "request",
        "request_type": request_type,
        "sub_type": sub_type,
        "time": int(time.time()),
        "self_id": 10001,
        "group_id": group_id,
        "user_id": user_id,
        "comment": comment,
        "flag": flag or f"{group_id}|{int(time.time())}|1|0",
        "invitor_id": invitor_id,
    }


def friend_request_event(
    user_id: int, *, comment: str = "", flag: str = "friend-flag-1", **extra: Any
) -> dict:
    return {
        "post_type": "request",
        "request_type": "friend",
        "time": int(time.time()),
        "self_id": 10001,
        "user_id": user_id,
        "comment": comment,
        "flag": flag,
        "via": "search",
        **extra,
    }


def private_event(
    user_id: int,
    text: str,
    *,
    nickname: str = "朋友",
    message_id: int | None = None,
) -> dict:
    return {
        "post_type": "message",
        "message_type": "private",
        "sub_type": "friend",
        "time": int(time.time()),
        "self_id": 10001,
        "message_id": message_id or int(time.time() * 1000) % 1_000_000_000,
        "user_id": user_id,
        "sender": {"user_id": user_id, "nickname": nickname, "card": ""},
        "message": [{"type": "text", "data": {"text": text}}],
        "raw_message": text,
    }


def text_of(params: dict) -> str:
    segments = params.get("message") or []
    return "".join(
        str(seg.get("data", {}).get("text", ""))
        for seg in segments
        if isinstance(seg, dict) and seg.get("type") == "text"
    )


def image_segments(params: dict) -> list[dict]:
    segments = params.get("message") or []
    return [
        seg for seg in segments if isinstance(seg, dict) and seg.get("type") == "image"
    ]


def types_of(params: dict) -> list[str]:
    segments = params.get("message") or []
    return [seg.get("type") for seg in segments if isinstance(seg, dict)]


async def wait_sends(fake: FakeOneBotServer, count: int = 1) -> list[dict]:
    for _ in range(200):
        if len(fake.received) >= count:
            break
        await asyncio.sleep(0.05)
    assert len(fake.received) >= count, "bot did not send enough messages"
    return list(fake.received)


@asynccontextmanager
async def running_bot(
    fake: FakeOneBotServer, settings, store: Store, router: FakeRouter
) -> Iterator[QQBot]:
    client = OneBotClient(settings.onebot_ws_url, "", on_event=None)
    tz = ZoneInfo(settings.group_timezone)
    extractor = MemoryExtractor(store, router, settings, tz)
    bot = QQBot(
        settings=settings,
        store=store,
        router=router,
        client=client,
        extractor=extractor,
        tz=tz,
    )
    client.on_event = bot.on_event

    task = asyncio.create_task(client.run())
    try:
        for _ in range(100):
            if client.self_id == 10001:
                break
            await asyncio.sleep(0.05)
        assert client.self_id == 10001
        yield bot
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()


def e2e_settings(fake: FakeOneBotServer, **overrides) -> Any:
    values = dict(
        bot_qq=10001,
        onebot_ws_url=f"ws://127.0.0.1:{fake.port}",
        max_message_age_seconds=99999,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
    )
    values.update(overrides)
    return make_settings(**values)
