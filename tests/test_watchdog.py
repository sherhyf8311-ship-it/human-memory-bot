from __future__ import annotations

import asyncio
import time

from app.onebot import OneBotClient


class FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    async def close(self) -> None:
        self.closed = True


async def test_watchdog_closes_a_silent_socket():
    client = OneBotClient("ws://127.0.0.1:9", "")
    socket = FakeSocket()
    client._last_ws_activity = time.monotonic() - 500

    await client._watchdog(socket, idle_limit=1.0, interval=0.01)

    assert socket.closed is True


async def test_watchdog_keeps_a_live_socket_open():
    client = OneBotClient("ws://127.0.0.1:9", "")
    socket = FakeSocket()
    client._last_ws_activity = time.monotonic()

    task = asyncio.create_task(client._watchdog(socket, idle_limit=60.0, interval=0.01))
    await asyncio.sleep(0.1)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert socket.closed is False


async def test_watchdog_refreshes_when_frames_arrive():
    client = OneBotClient("ws://127.0.0.1:9", "")
    socket = FakeSocket()
    client._last_ws_activity = time.monotonic()

    task = asyncio.create_task(client._watchdog(socket, idle_limit=0.15, interval=0.02))
    # Keep the socket "alive" the way the reader loop does.
    for _ in range(10):
        await asyncio.sleep(0.05)
        client._last_ws_activity = time.monotonic()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert socket.closed is False, "activity must keep the socket alive"


def test_idle_seconds_is_reported():
    client = OneBotClient("ws://127.0.0.1:9", "")
    assert client.idle_seconds == 0.0
    client._last_ws_activity = time.monotonic() - 42
    assert 41 <= client.idle_seconds <= 44
