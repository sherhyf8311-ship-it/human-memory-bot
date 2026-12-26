"""Protocol and SQLite checks only; no provider or external data."""

import json
from datetime import UTC
from unittest.mock import AsyncMock

import pytest

from app.llm.base import ChatResult
from app.memory.extractor import MemoryExtractor
from app.memory.parse import merge_facts
from app.memory.timelines import backfill_from_messages
from tests.helpers import make_settings


async def add(store, mid, text, *, ts=100, user=2, group=1):
    sid, _ = await store.add_message(
        message_id=mid,
        group_id=group,
        user_id=user,
        nickname="target",
        content=text,
        ts=ts,
    )
    return sid


def extractor(store, facts=(), **settings):
    router = AsyncMock()
    router.chat.return_value = ChatResult(json.dumps({"facts": list(facts)}), "offline")
    return MemoryExtractor(store, router, make_settings(**settings), UTC)


async def test_citations_use_real_rows_not_batch_time_or_model_metadata(store):
    await add(store, 700, "other", user=3)
    sid = await add(store, 701, "tokenA")
    await add(store, 702, "不tokenB", ts=200)
    await add(store, 703, "他说tokenC", ts=300)
    await add(store, 704, "tokenD？", ts=400)
    job = extractor(
        store,
        [
            {
                "key": "ok",
                "value": "tokenA",
                "source_id": 1,
                "source_ts": 999,
                "group_id": 888,
                "confidence": 0,
            },
            {"key": "legacy", "value": "unknown", "source_ts": 999, "group_id": 888},
            {"key": "wrong", "value": "other", "source_id": 1},
            {"key": "negation", "value": "tokenB", "source_id": 2},
            {"key": "third", "value": "他说tokenC", "source_id": 3},
            {"key": "question", "value": "tokenD？", "source_id": 4},
            *(
                {"key": "invalid", "value": "tokenA", "source_id": i}
                for i in [True, "1", -1, 50]
            ),
        ],
        memory_associative=True,
    )
    assert await job.extract_user(1, 2, min_messages=1)
    profile = await store.get_profile(2)
    fact, legacy = profile.facts
    assert fact == {
        "key": "ok",
        "value": "tokenA",
        "confidence": 0,
        "source_id": sid,
        "source_ts": 100,
        "group_id": 1,
        "source_kind": "self",
    }
    assert legacy == {"key": "legacy", "value": "unknown", "confidence": 0.7}
    assert profile.watermarks == {1: 400}
    await store.db.execute("DELETE FROM messages WHERE id=?", (sid,))
    assert (await store.get_profile(2)).facts == [legacy]
    assert (await store.all_profiles())[0].facts == [legacy]
    assert len((await store.get_profile(2, raw=True)).facts) == 2


def test_low_confidence_correction_beats_older_and_uncited_values():
    old = {
        "key": "k",
        "value": "old",
        "confidence": 1,
        "source_ts": 100,
        "source_id": 10,
        "group_id": 1,
    }
    new = dict(old, value="new", confidence=0, source_id=11, topic="new")
    legacy = {"key": "k", "value": "old", "confidence": 1}
    (corrected,) = merge_facts([old], [new, old, legacy])
    assert corrected == dict(new, corrects_source_id=10)
    assert merge_facts([corrected], [dict(old, source_ts=99, source_id=100)]) == [
        corrected
    ]
    assert merge_facts([dict(legacy, confidence=0)], [])[0]["confidence"] == 0


@pytest.mark.parametrize("enabled", [True, False])
async def test_resume_at_first_gap_and_page_same_second(store, enabled):
    for n in range(4):
        await add(store, 900 + n, f"token{n}")
    job = extractor(
        store,
        memory_associative=enabled,
        memory_extract_chunk_messages=1,
        memory_max_messages_per_user=3,
    )
    job.router.chat.side_effect = [
        ChatResult('{"facts":[]}', "offline"),
        RuntimeError("offline"),
    ]
    await job.extract_user(1, 2, min_messages=1)
    assert job.router.chat.await_count == 2
    assert (await store.get_profile(2)).watermarks == {1: 100}
    job.router.chat.reset_mock(side_effect=True)
    await job.extract_user(1, 2, min_messages=1)
    await job.extract_user(1, 2, min_messages=1)
    assert job.router.chat.await_count == 3
    for n, call in enumerate(job.router.chat.await_args_list, 1):
        assert f"★target: token{n}" in call.args[0][-1]["content"]


async def test_snapshot_change_prevents_profile_and_cursor_write(store):
    sid = await add(store, 999, "tokenA")
    job = extractor(store, memory_associative=True)

    async def change(*args, **kwargs):
        await store.db.execute(
            "UPDATE messages SET content='tokenB' WHERE id=?", (sid,)
        )
        return ChatResult(
            '{"facts":[{"key":"k","value":"tokenA","source_id":1}]}', "offline"
        )

    job.router.chat.side_effect = change
    assert not await job.extract_user(1, 2, min_messages=1)
    assert await store.get_profile(2) is None
    assert not await store.meta_get("extract_cursor:2:1")


async def test_backfill_respects_both_endpoints_and_forget_cutoff(store):
    await store.upsert_entity("tokenA", "", 100)
    await add(store, 1, "tokenA @23456", user=12345, group=2)
    await add(store, 2, "@12345", user=23456)
    await add(store, 3, "tokenA", user=34567)
    await store.meta_set("forgotten_before:12345", "100")
    await store.set_optout(2, 34567)
    assert await backfill_from_messages(store) == (0, 0, 0)
    job = extractor(store, memory_associative=False)
    assert not await job.extract_user(2, 12345, min_messages=1)
    job.router.chat.assert_not_awaited()


async def test_out_of_order_graph_updates_widen_spans(store):
    for ts in (200, 100):
        eid = await store.upsert_entity("tokenA", "", ts)
        await store.add_user_entity(1, 2, eid, ts)
        await store.add_edge(1, 2, 3, "at", ts)
    for table in ("entities", "user_entities", "edges"):
        (row,) = await store.db.execute_fetchall(
            f"SELECT first_seen,last_seen FROM {table}"
        )
        assert tuple(row) == (100, 200)


async def test_associative_fact_quote_grounds_contextual_value(store):
    await add(store, 800, "ChatGPT App on macOS 上的新功能 computer use 有点超速", user=3, ts=90)
    sid = await add(store, 801, "mac上正常吧", ts=100)
    job = extractor(
        store,
        [
            {
                "key": "工具体验",
                "value": "觉得 ChatGPT macOS 版 computer use 表现正常",
                "quote": "mac上正常吧",
                "source_id": 1,
                "confidence": 0.8,
            },
            {
                "key": "编造",
                "value": "不存在的事实",
                "quote": "这话没说过",
                "source_id": 1,
            },
        ],
        memory_associative=True,
    )
    assert await job.extract_user(1, 2, min_messages=1)
    profile = await store.get_profile(2)
    assert len(profile.facts) == 1
    fact = profile.facts[0]
    assert fact["key"] == "工具体验"
    assert fact["value"] == "觉得 ChatGPT macOS 版 computer use 表现正常"
    assert fact["quote"] == "mac上正常吧"
    assert fact["source_id"] == sid
