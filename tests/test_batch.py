from __future__ import annotations

import asyncio
import time

from app.batch import Burst, GroupBatcher
from app.onebot import IncomingMessage


def message(
    text: str, *, group_id: int = 1, user_id: int = 2, at: bool = False
) -> IncomingMessage:
    return IncomingMessage(
        db_id=None,
        message_id=int(time.time() * 1000) % 1_000_000,
        group_id=group_id,
        user_id=user_id,
        nickname="张三",
        text=text,
        ts=int(time.time()),
        is_at_bot=at,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )


async def test_messages_are_flushed_as_one_burst():
    flushed: list[tuple[int, Burst]] = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        flushed.append((group_id, burst))

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: msg.is_at_bot,
        debounce=0.1,
        direct_debounce=0.02,
        max_wait=1.0,
        max_messages=10,
    )
    try:
        for index in range(3):
            await batcher.add(message(f"消息{index}"))
            await asyncio.sleep(0.01)
        for _ in range(100):
            if flushed:
                break
            await asyncio.sleep(0.01)
    finally:
        await batcher.close()

    assert len(flushed) == 1
    group_id, burst = flushed[0]
    assert group_id == 1
    assert [msg.text for msg in burst.messages] == ["消息0", "消息1", "消息2"]
    assert burst.directed is False


async def test_directed_message_flushes_quickly():
    flushed: list[Burst] = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        flushed.append(burst)

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: msg.is_at_bot,
        debounce=5.0,
        direct_debounce=0.05,
        max_wait=10.0,
        max_messages=10,
    )
    try:
        started = asyncio.get_running_loop().time()
        await batcher.add(message("@你 在吗", at=True))
        for _ in range(200):
            if flushed:
                break
            await asyncio.sleep(0.01)
        elapsed = asyncio.get_running_loop().time() - started
    finally:
        await batcher.close()

    assert len(flushed) == 1
    assert flushed[0].directed is True
    assert elapsed < 1.0, "a mention must not wait for the normal debounce"


async def test_max_messages_flushes_immediately():
    flushed: list[Burst] = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        flushed.append(burst)

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: False,
        debounce=60.0,
        direct_debounce=60.0,
        max_wait=60.0,
        max_messages=3,
    )
    try:
        for index in range(3):
            await batcher.add(message(f"刷屏{index}"))
        for _ in range(100):
            if flushed:
                break
            await asyncio.sleep(0.01)
    finally:
        await batcher.close()

    assert len(flushed) == 1
    assert len(flushed[0].messages) == 3


async def test_max_wait_splits_a_never_ending_conversation():
    flushed: list[Burst] = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        flushed.append(burst)

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: False,
        debounce=10.0,
        direct_debounce=10.0,
        max_wait=0.15,
        max_messages=100,
    )
    try:
        # Keep the group busy past max_wait: the burst must still flush.
        for index in range(12):
            await batcher.add(message(f"一直聊{index}"))
            await asyncio.sleep(0.03)
        for _ in range(200):
            if flushed:
                break
            await asyncio.sleep(0.01)
    finally:
        await batcher.close()

    assert flushed, "a busy group must still produce a turn"
    assert len(flushed[0].messages) < 12


async def test_groups_are_batched_separately():
    flushed: list[tuple[int, Burst]] = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        flushed.append((group_id, burst))

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: False,
        debounce=0.05,
        direct_debounce=0.05,
        max_wait=1.0,
        max_messages=10,
    )
    try:
        await batcher.add(message("A群的话", group_id=1))
        await batcher.add(message("B群的话", group_id=2))
        for _ in range(200):
            if len(flushed) >= 2:
                break
            await asyncio.sleep(0.01)
    finally:
        await batcher.close()

    assert sorted(group for group, _ in flushed) == [1, 2]
    assert {burst.messages[0].text for _, burst in flushed} == {"A群的话", "B群的话"}


async def test_flush_failure_does_not_break_the_batcher():
    calls = []

    async def on_flush(group_id: int, burst: Burst) -> None:
        calls.append(group_id)
        raise RuntimeError("boom")

    batcher = GroupBatcher(
        on_flush=on_flush,
        is_directed=lambda msg: False,
        debounce=0.02,
        direct_debounce=0.02,
        max_wait=1.0,
        max_messages=10,
    )
    try:
        await batcher.add(message("第一轮"))
        await asyncio.sleep(0.1)
        await batcher.add(message("第二轮"))
        await asyncio.sleep(0.1)
    finally:
        await batcher.close()

    assert calls == [1, 1]


async def test_burst_reply_target_points_at_the_mention():
    burst = Burst(
        messages=[
            message("随便聊聊"),
            message("@你 看这个", at=True),
            message("还有这个"),
        ]
    )
    assert burst.reply_target() == burst.messages[1].message_id
    # Nothing addressed means no quoted reply.
    assert Burst(messages=[message("普通消息")]).reply_target() is None
