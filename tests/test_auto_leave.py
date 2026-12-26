"""Leaving groups that fall outside a non-empty whitelist."""

from __future__ import annotations

import asyncio
import time

from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    wait_sends,
)


def _leave_calls(fake: FakeOneBotServer) -> list[dict]:
    return [
        call
        for call in fake.manage_calls
        if call.get("action") == "set_group_leave"
    ]


async def _wait_for_leaves(fake: FakeOneBotServer, count: int = 1) -> list[dict]:
    for _ in range(200):
        calls = _leave_calls(fake)
        if len(calls) >= count:
            return calls
        await asyncio.sleep(0.05)
    return _leave_calls(fake)


async def test_unlisted_group_event_triggers_leave(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(
        fake, group_whitelist="123456", auto_leave_unlisted=True
    )
    try:
        async with running_bot(fake, settings, store, FakeRouter()):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 你好"}},
                    ],
                    group_id=999999,
                    raw_message="@小助手 你好",
                )
            )
            calls = await _wait_for_leaves(fake)
            assert calls == [
                {
                    "action": "set_group_leave",
                    "group_id": 999999,
                    "is_dismiss": False,
                }
            ]
            assert not fake.received, "bot must not reply in a group it is leaving"
    finally:
        await fake.close()


async def test_whitelisted_group_is_served_normally(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(
        fake, group_whitelist="123456", auto_leave_unlisted=True
    )
    try:
        async with running_bot(fake, settings, store, FakeRouter()):
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001"}},
                        {"type": "text", "data": {"text": " 你好"}},
                    ],
                    group_id=123456,
                    raw_message="@小助手 你好",
                )
            )
            sent = await wait_sends(fake)
            assert sent
            assert _leave_calls(fake) == []
    finally:
        await fake.close()


async def test_empty_whitelist_or_disabled_toggle_never_leaves(store):
    fake = FakeOneBotServer()
    await fake.start()
    try:
        for overrides in (
            {"group_whitelist": "", "auto_leave_unlisted": True},
            {"group_whitelist": "123456", "auto_leave_unlisted": False},
        ):
            settings = e2e_settings(fake, **overrides)
            async with running_bot(fake, settings, store, FakeRouter()) as bot:
                assert bot._should_auto_leave(999999) is False
                await bot.on_event(
                    {
                        "post_type": "notice",
                        "notice_type": "group_increase",
                        "sub_type": "approve",
                        "time": int(time.time()),
                        "self_id": 10001,
                        "group_id": 999999,
                        "operator_id": 10001,
                        "user_id": 10002,
                    }
                )
                await asyncio.sleep(0.05)
                assert _leave_calls(fake) == []
    finally:
        await fake.close()


async def test_sweep_leaves_only_unlisted_groups(store):
    fake = FakeOneBotServer()
    fake.groups = [
        {"group_id": 123456, "group_name": "白名单群", "member_count": 10},
        {"group_id": 777, "group_name": "白名单群二", "member_count": 20},
        {"group_id": 888, "group_name": "野群", "member_count": 30},
    ]
    await fake.start()
    settings = e2e_settings(
        fake, group_whitelist="123456,777", auto_leave_unlisted=True
    )
    try:
        async with running_bot(fake, settings, store, FakeRouter()) as bot:
            left = await bot.auto_leave_unlisted_groups()
            assert left == [888]
            assert _leave_calls(fake) == [
                {
                    "action": "set_group_leave",
                    "group_id": 888,
                    "is_dismiss": False,
                }
            ]
    finally:
        await fake.close()


async def test_schedule_sweep_runs_after_whitelist_change(store):
    fake = FakeOneBotServer()
    fake.groups = [
        {"group_id": 123456, "group_name": "白名单群", "member_count": 10},
        {"group_id": 777, "group_name": "野群", "member_count": 20},
    ]
    await fake.start()
    settings = e2e_settings(
        fake, group_whitelist="123456", auto_leave_unlisted=True
    )
    try:
        async with running_bot(fake, settings, store, FakeRouter()) as bot:
            bot.schedule_auto_leave_sweep()
            calls = await _wait_for_leaves(fake)
            assert calls == [
                {
                    "action": "set_group_leave",
                    "group_id": 777,
                    "is_dismiss": False,
                }
            ]
    finally:
        await fake.close()


async def test_self_leave_notice_does_not_retry_leaving(store):
    fake = FakeOneBotServer()
    await fake.start()
    settings = e2e_settings(
        fake, group_whitelist="123456", auto_leave_unlisted=True
    )
    try:
        async with running_bot(fake, settings, store, FakeRouter()):
            await fake.send_event(
                {
                    "post_type": "notice",
                    "notice_type": "group_decrease",
                    "sub_type": "leave",
                    "time": int(time.time()),
                    "self_id": 10001,
                    "group_id": 999999,
                    "operator_id": 10001,
                    "user_id": 10001,
                }
            )
            await asyncio.sleep(0.1)
            assert _leave_calls(fake) == []
    finally:
        await fake.close()
