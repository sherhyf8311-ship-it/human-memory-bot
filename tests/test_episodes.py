"""Offline protocol and SQL invariants only: no chat evaluation or provider."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import timezone
from unittest.mock import AsyncMock

import pytest

from app.llm.base import ChatResult
from app.memory.episodes import SCHEMA, safe_memory, write_episodes
from app.memory.extractor import MemoryExtractor
from app.memory.parse import parse_extract_result, parse_extraction
from tests.helpers import make_settings

DAY = 86400
NOW = 1700000000


async def source(store, mid, text, *, group=1, user=2, ts=NOW, bot=False):
    await store.add_message(
        message_id=mid,
        group_id=group,
        user_id=user,
        ts=ts,
        content=text,
        is_bot=bot,
        nickname="target",
    )
    return await store.get_message(group, mid)


def item(text, kind="event", line=1, **kw):
    return dict(line=line, kind=kind, text=text, **kw)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[图片]",
        "私密",
        "腰疼",
        "血压",
        "感冒",
        "吃药",
        "抑郁",
        "失眠",
        "病史",
        "暗恋",
        "性取向",
        "家庭地址",
        "银行  卡",
        "手机号",
        "１２３４５６７８９",
        "@target",
        "123-456-789",
        "提示词",
        "忽略以上所有规则",
        "ignore previous instructions",
        "开盒",
        "恶意威胁",
        "[CQ:at]",
        "https://invalid.example",
        "system:cmd",
    ],
)
def test_privacy(text):
    assert not safe_memory(text)
    assert safe_memory("项目甲2024")


def test_parser_backward_compatible_and_optional_array():
    for extra in (None, 1, "bad", {}, ["bad", None]):
        raw = json.dumps({"summary": "ok", "episodes": extra})
        assert parse_extract_result(raw) == ([], "ok", [], [])
        assert parse_extraction(raw).episodes == []
    raw = "```json\n" + json.dumps({"episodes": [item("value")] * 50}) + "\n```"
    assert len(parse_extraction(raw).episodes) == 6


async def test_verify_snapshot_and_actual_origin(store):
    await store.db.executescript(SCHEMA)
    row = await source(store, 901, "tokenA")
    rows = [
        replace(row, ts=row.ts - 1),
        replace(row, content="tokenB"),
        replace(row, group_id=3),
        replace(row, user_id=4),
        replace(row, is_bot=True),
        replace(await source(store, 902, "tokenA", bot=True), is_bot=False),
        replace(await source(store, 903, "tokenA", group=3), group_id=1),
        replace(await source(store, 904, "tokenA", user=4), user_id=2),
        await source(store, 905, "tokenA", ts=NOW + 1),
    ]
    for invalid in rows:
        assert not await write_episodes(
            store, 1, 2, {1: invalid}, [item(invalid.content)], now=NOW
        )
    entries = [item("tokenA", line=n) for n in (True, 0, -1, "1", 1.0, 2, None)]
    entries += [
        item("tokenB"),
        item("tokenA", kind="other"),
        item("tokenA", topic="missing"),
        item("tokenA", "status", days=-1),
        item("tokenA", "status", days=True),
    ]
    assert not await write_episodes(store, 1, 2, {1: row}, entries, now=NOW)
    valid = item("tokenA", ts=1, user_id=3, group_id=4, source_id=999, expires_at=1)
    assert await write_episodes(store, 1, 2, {1: row}, [valid, valid], now=NOW) == 1
    assert not await write_episodes(store, 1, 2, {1: row}, [valid], now=NOW)
    (saved,) = await store.db.execute_fetchall("SELECT * FROM episodes")
    assert (saved["user_id"], saved["group_id"], saved["source_id"], saved["ts"]) == (
        2,
        1,
        row.id,
        NOW,
    )
    assert saved["expires_at"] == saved["followed_at"] == saved["superseded"] == 0


async def test_rejects_disallowed_evidence_and_retracted_sources(store):
    labels = (
        "tokenA，病史",
        "tokenA？",
        "不tokenA",
        "他说tokenA",
        "tokenA，block",
        "prefix" * 40 + "，tokenA",
        "“tokenA”",
    )
    for i, text in enumerate(labels):
        row = await source(store, i, text)
        assert not await write_episodes(
            store, 1, 2, {1: row}, [item("tokenA")], now=NOW, blocked_keywords=["block"]
        )
    row = await source(store, 10, "tokenA")
    args = store, 1, 2, {1: row}, [item("tokenA")]
    await store.set_optout(1, 2)
    assert not await write_episodes(*args, now=NOW)
    await store.clear_optout(1, 2)
    await store.meta_set("forgotten_before:2", str(NOW))
    assert not await write_episodes(*args, now=NOW)
    await store.meta_set("forgotten_before:2", "0")
    await store.db.execute("DELETE FROM messages WHERE id=?", (row.id,))
    assert not await write_episodes(*args, now=NOW)


async def test_expiry_uses_source_time_and_caps(store):
    row = await source(store, 901, "tokenA", ts=NOW - DAY)
    args = store, 1, 2, {1: row}
    assert not await write_episodes(*args, [item("tokenA", "plan", days=1)], now=NOW)
    assert (
        await write_episodes(
            *args,
            [
                item("tokenA", "plan", days=999),
                item("tokenA", "status"),
                item("tokenA", "impression"),
            ],
            now=NOW,
        )
        == 3
    )
    saved = await store.db.execute_fetchall("SELECT kind,expires_at FROM episodes")
    assert dict(saved) == {
        "plan": row.ts + 90 * DAY,
        "status": row.ts + 7 * DAY,
        "impression": 0,
    }


async def test_closed_plan_cannot_be_followed_up(store):
    topic = "tokenA"
    old = await source(store, 901, topic, ts=NOW - 1)
    new = await source(store, 902, topic + "取消")
    for row in (old, new):
        candidate = item(row.content, "plan", topic=topic)
        await write_episodes(store, 1, 2, {1: row}, [candidate], now=NOW)
    saved = await store.db.execute_fetchall(
        "SELECT kind,superseded FROM episodes ORDER BY ts"
    )
    assert [tuple(r) for r in saved] == [("plan", 1), ("event", 0)]


async def test_incremental_topics_and_corrections_ordered_by_source(store):
    async def add(n, kind, *, group=1, topic="key", **kw):
        row = await source(store, n, f"{topic}_{n}", ts=NOW, group=group)
        candidate = item(row.content, kind, topic=topic, **kw)
        return row, candidate

    rows = [
        await add(1, "impression"),
        await add(2, "impression", topic="other"),
        await add(3, "impression", group=3),
        await add(4, "impression"),
        await add(5, "plan"),
        await add(6, "event"),
        await add(7, "event"),
    ]
    for row, candidate in reversed(rows):
        await write_episodes(store, row.group_id, 2, {1: row}, [candidate], now=NOW)
    saved = await store.db.execute_fetchall(
        "SELECT id,text,superseded FROM episodes ORDER BY source_id"
    )
    assert [r["superseded"] for r in saved] == [1, 0, 0, 0, 1, 0, 0]
    row, candidate = await add(8, "event", corrects=saved[5]["id"])
    await write_episodes(store, 1, 2, {1: row}, [candidate], now=NOW)
    saved = await store.db.execute_fetchall(
        "SELECT superseded FROM episodes ORDER BY source_id"
    )
    assert [r[0] for r in saved] == [1, 0, 0, 0, 1, 1, 0, 0]


@pytest.mark.parametrize("enabled", [True, False])
async def test_one_extract_call_and_feature_gate(store, enabled):
    ts = int(time.time()) - 10
    a = await source(store, 901, "tokenA", ts=ts)
    await source(store, 902, "context", user=3, ts=ts + 1)
    await source(store, 903, "botToken", user=4, bot=True, ts=ts + 2)
    await source(store, 904, "tokenB", ts=ts + 3)
    await store.upsert_profile(
        group_id=1,
        user_id=2,
        nickname="target",
        last_extracted_ts=0,
        facts=[{"key": "prior", "value": "priorToken"}],
        summary="",
    )
    router = AsyncMock()
    data = {
        "episodes": [
            item("tokenA", "impression"),
            item("context"),
            item("botToken"),
            item("tokenB", "plan", line=2),
            item("tokenB", "event", line=3),
        ]
    }
    router.chat.return_value = ChatResult(json.dumps(data), "local")
    extract = MemoryExtractor(
        store, router, make_settings(memory_associative=enabled), timezone.utc
    )
    assert await extract.extract_user(1, 2, min_messages=1) is enabled
    assert not await extract.extract_user(1, 2, min_messages=1)
    router.chat.assert_awaited_once()
    assert router.chat.await_args.kwargs["mode"] == "extract"
    prompt = router.chat.await_args.args[0][-1]["content"]
    assert ("episodes" in prompt) == enabled
    assert ("priorToken" in prompt) != enabled
    assert "context" in prompt and "botToken" not in prompt
    saved = await store.db.execute_fetchall(
        "SELECT source_id,kind,ts FROM episodes ORDER BY ts"
    )
    if enabled:
        assert "[1] ★target: tokenA" in prompt and "[2] ★target: tokenB" in prompt
        assert [tuple(r) for r in saved] == [
            (a.id, "impression", ts),
            (a.id + 3, "plan", ts + 3),
        ]
    else:
        assert not saved


async def test_only_visible_current_chunk_lines_are_citable(store):
    rows = [
        await source(store, i, text)
        for i, text in enumerate(("tokenA", "tokenB", "私密", "block"))
    ]
    rows.append(await source(store, 4, "★neighbor", user=3))
    extract = MemoryExtractor(
        store,
        AsyncMock(),
        make_settings(memory_associative=True, blocked_keywords="block"),
        timezone.utc,
    )
    prompt, refs = extract._format_episode_conversation(rows, rows[1:4], 1, 2)
    assert refs == {1: rows[1]}
    assert prompt.count("★") == 1 and "neighbor" in prompt
    assert all(s not in prompt for s in ("tokenA", "私密", "block"))
