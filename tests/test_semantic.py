from __future__ import annotations

import asyncio
import os
import threading

import aiosqlite
import numpy as np
import pytest

from app.memory import semantic
from app.memory.semantic import SCHEMA, SemanticIndex


@pytest.fixture
async def db():
    async with aiosqlite.connect(":memory:") as connection:
        await connection.executescript(SCHEMA)
        yield connection


@pytest.fixture
async def index(db):
    instance = SemanticIndex("unused", db)
    try:
        yield instance
    finally:
        await instance.close()


def fake_encode(texts):
    vectors = np.zeros((len(texts), 512), dtype=np.float32)
    for vector, text in zip(vectors, texts):
        vector[0:2] = {"猫": (1, 0), "狗": (0.6, 0.8), "鱼": (-1, 0)}[
            text.removeprefix(semantic._QUERY_PREFIX)
        ]
    return vectors


async def test_hits_only_content_changes_and_persisted_reload(index, db, monkeypatch):
    calls = []

    def encode(texts):
        calls.append(texts)
        return fake_encode(texts)

    monkeypatch.setattr(SemanticIndex, "_encode", staticmethod(encode))
    docs = {-3: "猫", 6: "狗", 7: "鱼", 8: " "}
    assert await index.scores("猫", docs) == {}
    assert calls == []
    assert await index.warm(docs) == 3
    assert await index.warm(docs) == 0
    assert await index.scores("猫", docs | {10: "猫"}) == pytest.approx(
        {-3: 1, 6: 0.6, 7: -1}
    )
    assert calls == [["猫", "狗", "鱼"], [semantic._QUERY_PREFIX + "猫"]]
    docs[6] = "鱼"
    assert await index.scores("猫", {6: "鱼"}) == {}
    assert await index.warm(docs) == 1
    assert calls[-1] == ["鱼"]
    await index.close()
    assert not db.in_transaction
    other = SemanticIndex("unused", db)
    try:
        assert await other.scores("猫", docs) == pytest.approx({-3: 1, 6: -1, 7: -1})
        assert await other.warm(docs) == 0
    finally:
        await other.close()


async def test_batches_and_no_repeated_vector_reads(index, db, monkeypatch):
    sizes = []

    def encode(texts):
        sizes.append(len(texts))
        return fake_encode(texts)

    monkeypatch.setattr(index, "_encode", encode)
    docs = {key: "猫" for key in range(1001)}
    counts = await asyncio.gather(index.warm(docs), index.warm(docs))
    assert sum(counts) == sum(sizes) == len(docs)
    assert max(sizes) <= semantic._BATCH
    queries = []
    await db.set_trace_callback(queries.append)
    candidates = docs | {5000: "狗"}
    for _ in range(3):
        assert (await index.scores("猫", candidates)).keys() == docs.keys()
    reads = [sql for sql in queries if "FROM memory_vectors" in sql]
    assert len(reads) == 1 and "IN (5000)" in reads[0]


async def test_deleted_and_malformed_vectors(index, db, monkeypatch):
    monkeypatch.setattr(index, "_encode", fake_encode)
    docs = {1: "猫", 2: "狗", 3: "鱼"}
    assert await index.warm(docs) == 3
    await db.execute("UPDATE memory_vectors SET vector = X'00' WHERE doc_id = 2")
    await db.execute(
        "UPDATE memory_vectors SET vector = zeroblob(2048) WHERE doc_id = 3"
    )
    await db.execute("DELETE FROM memory_vectors WHERE doc_id = 1")
    await db.commit()
    assert await index.scores("猫", docs) == {}
    assert await index.warm({2: "狗", 3: "鱼"}) == 2
    assert await index.scores("猫", docs) == pytest.approx({2: 0.6, 3: -1})


async def test_timeout_during_warm_and_delete_fences_late_results(
    index, db, monkeypatch
):
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def encode(texts):
        if texts == ["狗"]:
            loop.call_soon_threadsafe(started.set)
            release.wait(3)
        return fake_encode(texts)

    monkeypatch.setattr(index, "_encode", encode)
    monkeypatch.setattr(semantic, "_QUERY_TIMEOUT", 0.05)
    assert await index.warm({1: "猫"}) == 1
    task = asyncio.create_task(index.warm({1: "狗"}))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        assert await asyncio.wait_for(index.scores("猫", {1: "猫"}), timeout=1) == {}
        assert not task.done()
        await db.execute("DELETE FROM memory_vectors")
        await db.commit()
    finally:
        release.set()
    assert await task == 0
    assert await db.execute_fetchall("SELECT * FROM memory_vectors") == []
    assert await index.scores("狗", {1: "狗"}) == {}


async def test_warm_timeout_does_not_publish_late_vectors(index, db, monkeypatch):
    release = threading.Event()

    def encode(texts):
        release.wait(2)
        return fake_encode(texts)

    monkeypatch.setattr(index, "_encode", encode)
    monkeypatch.setattr(semantic, "_WARM_TIMEOUT", 0.05)
    try:
        assert await asyncio.wait_for(index.warm({1: "猫"}), timeout=1) == 0
    finally:
        release.set()
    await index.close()
    assert not await db.execute_fetchall("SELECT doc_id FROM memory_vectors")


async def test_missing_model_and_closed_index_are_safe(index, db):
    assert await index.warm({1: "猫"}) == 0
    await index.close()
    assert await index.scores("猫", {1: "猫"}) == {}
    assert await index.warm({1: "猫"}) == 0
    assert await db.execute_fetchall("SELECT 1") == [(1,)]


@pytest.mark.skipif(
    not os.getenv("BGE_TEST_MODEL_DIR"), reason="requires local BGE files"
)
async def test_local_quantized_encoder(db):
    instance = SemanticIndex(os.environ["BGE_TEST_MODEL_DIR"], db)
    docs = {
        1: "我最喜欢吃红烧肉和鱼香肉丝。",
        2: "小猫在窗边晒太阳。",
        3: "明天要坐高铁去北京。",
    }
    try:
        assert await instance.warm(docs) == len(docs)
        result = await instance.scores("爱吃什么菜？", docs)
        assert result.keys() == docs.keys()
        assert max(result, key=result.get) == 1
        assert all(-1 <= value <= 1 for value in result.values())
    finally:
        await instance.close()
