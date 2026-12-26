"""Deterministic group games: no model, one game per room, persisted state."""

from __future__ import annotations

import random
import time

from app.games import GameManager, solve24
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    group_event,
    running_bot,
    text_of,
    wait_sends,
)
from tests.helpers import make_settings

GROUP = 1
A = 7
B = 8


def manager(store, **overrides):
    values = dict(
        group_whitelist=str(GROUP),
        games_enabled=True,
        game_idle_seconds=900,
        owner_qqs="999",
        admin_qqs="999",
    )
    values.update(overrides)
    return GameManager(store, make_settings(**values), rng=random.Random(3))


async def test_number_game_start_guess_and_win(store):
    game = manager(store)
    now = 1000
    assert "1 到 100" in await game.handle(GROUP, A, "A", "猜数字", now)
    state = await store.load_game(GROUP)
    assert state and state["kind"] == "number"
    secret = state["state"]["secret"]
    low = await game.handle(GROUP, A, "A", "1" if secret > 1 else "100", now + 1)
    assert "大" in low or "小" in low
    won = await game.handle(GROUP, A, "A", str(secret), now + 2)
    assert "中了" in won
    assert await store.load_game(GROUP) is None
    board = await game.command(GROUP, A, "排行")
    assert "胜" in board


async def test_number_game_stop_needs_starter_or_owner(store):
    game = manager(store)
    await game.handle(GROUP, A, "A", "猜数字", 1000)
    assert "别人开的" in await game.handle(GROUP, B, "B", "结束游戏", 1001)
    assert await store.load_game(GROUP) is not None
    assert "到这儿" in await game.handle(GROUP, A, "A", "结束游戏", 1002)
    assert await store.load_game(GROUP) is None


async def test_number_game_expires(store):
    game = manager(store)
    await game.handle(GROUP, A, "A", "猜数字", 1000)
    assert await game.handle(GROUP, B, "B", "在吗", 2000) is None
    assert await store.load_game(GROUP) is None


async def test_24_game_accepts_a_valid_expression(store):
    game = manager(store)
    reply = await game.handle(GROUP, A, "A", "24点", 1000)
    assert "24点" in reply
    state = await store.load_game(GROUP)
    numbers = state["state"]["numbers"]
    expression = solve24(numbers)
    assert expression
    won = await game.handle(GROUP, A, "A", expression, 1001)
    assert "对了" in won
    assert await store.load_game(GROUP) is None


async def test_24_game_rejects_wrong_numbers(store):
    game = manager(store)
    await game.handle(GROUP, A, "A", "24点", 1000)
    reply = await game.handle(GROUP, A, "A", "99+1+1+1", 1001)
    assert "四个数" in reply
    assert await store.load_game(GROUP) is not None


async def test_gomoku_turns_and_board(store):
    game = manager(store)
    start = await game.handle(GROUP, A, "A", "五子棋", 1000)
    assert "15×15" in start
    first = await game.handle(GROUP, A, "A", "下 H8", 1001)
    assert "●" in first and "轮到" in first
    second = await game.handle(GROUP, B, "B", "H9", 1002)
    assert "○" in second
    assert "还没轮到" in await game.handle(GROUP, B, "B", "A1", 1003)
    third = await game.handle(GROUP, A, "A", "A1", 1004)
    assert "●" in third
    state = await store.load_game(GROUP)
    assert state["state"]["players"] == [A, B]


def test_five_in_a_row_detection():
    board = [0] * 225
    for col in range(5):
        board[7 * 15 + col] = 1
    assert GameManager._five(board, 7 * 15 + 2, 1)
    assert not GameManager._five(board, 8 * 15 + 2, 1)


async def test_game_command_help_and_start(store):
    game = manager(store)
    assert "猜数字" in await game.command(GROUP, A, "")
    assert "1 到 100" in await game.command(GROUP, A, "猜数字")
    await game.command(GROUP, A, "结束")
    assert "24点" in await game.command(GROUP, A, "24点")


async def test_group_event_starts_and_finishes_a_number_game(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("普通聊天")
    try:
        settings = e2e_settings(
            fake,
            group_whitelist=str(GROUP),
            games_enabled=True,
            batch_enabled=False,
        )
        async with running_bot(fake, settings, store, router) as bot:
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": "猜数字"}}],
                    user_id=A,
                    group_id=GROUP,
                )
            )
            sent = await wait_sends(fake, 1)
            assert "1 到 100" in text_of(sent[-1])
            state = await store.load_game(GROUP)
            secret = state["state"]["secret"]
            await fake.send_event(
                group_event(
                    [{"type": "text", "data": {"text": str(secret)}}],
                    user_id=A,
                    group_id=GROUP,
                )
            )
            sent = await wait_sends(fake, 2)
            assert "中了" in text_of(sent[-1])
            assert router.calls == []
    finally:
        await fake.close()
