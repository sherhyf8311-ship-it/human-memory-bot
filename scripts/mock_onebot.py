"""Local OneBot 11 mock server for testing the bot without QQ.

Usage:
    python scripts/mock_onebot.py --port 3001

Then in another terminal:
    ONEBOT_WS_URL=ws://127.0.0.1:3001 LLM_MOCK=1 python -m app.main
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import WSMsgType, web


class MockOneBot:
    def __init__(self, text: str):
        self.text = text
        self.ws: web.WebSocketResponse | None = None
        self.sent_event = False

    async def handler(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        print("bot connected")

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
                if not self.sent_event:
                    self.sent_event = True
                    await asyncio.sleep(0.5)
                    await self.send_group_message()
            elif action == "send_group_msg":
                params = data.get("params") or {}
                segments = params.get("message") or []
                text = "".join(
                    str(seg.get("data", {}).get("text", ""))
                    for seg in segments
                    if isinstance(seg, dict) and seg.get("type") == "text"
                )
                print(f"BOT REPLY: {text}")
                await ws.send_json(
                    {
                        "status": "ok",
                        "retcode": 0,
                        "data": {"message_id": 20001},
                        "echo": echo,
                    }
                )
            else:
                await ws.send_json(
                    {"status": "ok", "retcode": 0, "data": {}, "echo": echo}
                )

        return ws

    async def send_group_message(self) -> None:
        if self.ws is None:
            return
        event = {
            "post_type": "message",
            "message_type": "group",
            "sub_type": "normal",
            "time": int(time.time()),
            "self_id": 10001,
            "message_id": 10001,
            "group_id": 123456,
            "user_id": 10002,
            "sender": {"user_id": 10002, "nickname": "测试群友", "card": ""},
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": f" {self.text}"}},
            ],
            "raw_message": f"@小助手 {self.text}",
        }
        await self.ws.send_json(event)
        print(f"EVENT SENT: {self.text}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=3001)
    parser.add_argument("--text", default="你好，介绍一下你自己")
    args = parser.parse_args()

    mock = MockOneBot(args.text)
    app = web.Application()
    app.router.add_get("/", mock.handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", args.port)
    await site.start()
    print(f"mock OneBot listening on ws://127.0.0.1:{args.port}")
    print("press Ctrl+C to stop")

    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass