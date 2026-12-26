"""Per-group memory modes: lurk (不看新/不记新) and boost (优先整理/优先召回)."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.bot import QQBot
from app.config import Settings
from app.control import load_control_overrides, update_group
from app.memory.human import HumanMemory
from app.memory.db import Store
from app.memory.policy import sort_facts_for_recall
from app.onebot import IncomingMessage
from tests.helpers import make_settings

TZ = ZoneInfo("Asia/Shanghai")


class RecordingRouter:
    """Valid extraction/verify replies; records every prompt for assertions."""

    def __init__(self):
        self.prompts: list[str] = []
        self.calls = 0

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        text = str(messages[-1]["content"])
        self.calls += 1
        if mode == "extract":
            self.prompts.append(text)
            return ChatResult(
                text=json.dumps(
                    {
                        "scene": {"topic": "测试", "summary": "测试场景摘要。", "importance": 1},
                        "memories": [],
                        "relationships": [],
                        "prospective": [],
                        "entities": [],
                        "threads": [],
                    },
                    ensure_ascii=False,
                ),
                provider="mock",
            )
        return ChatResult(
            text=json.dumps(
                {
                    "scene": {"action": "keep"},
                    "memories": [],
                    "relationships": [],
                    "prospective": [],
                    "entities": [],
                },
                ensure_ascii=False,
            ),
            provider="mock",
        )


def _settings(db_path, **overrides) -> Settings:
    values = dict(
        db_path=str(db_path),
        memory_enabled=True,
        group_timezone="Asia/Shanghai",
    )
    values.update(overrides)
    return make_settings(**values)


async def _add(store: Store, gid: int, text: str, mid: int, ts: int) -> int:
    db_id, _ = await store.add_message(
        message_id=mid,
        group_id=gid,
        user_id=1002,
        nickname="张三",
        content=text,
        ts=ts,
    )
    return int(db_id or 0)


async def test_lurk_group_skipped_and_marked_in_backlog(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await _add(store, 100, "潜水群的消息一", 1, now)
        await _add(store, 100, "潜水群的消息二", 2, now + 1)
        router = RecordingRouter()
        hm = HumanMemory(
            store=store,
            router=router,
            settings=_settings(
                tmp_path / "bot.db", memory_lurk_group_ids="100"
            ),
            tz=TZ,
        )
        result = await hm.run(concurrency=1)
        await hm.aclose()
        assert router.calls == 0, "潜水群不应触发任何模型调用"
        assert result.get("lurked_messages") == 2
        rows = await store.db.execute_fetchall(
            "SELECT message_id FROM memory_processed WHERE group_id=100"
        )
        assert {r[0] for r in rows} == {1, 2}
        scenes = await store.db.execute_fetchall(
            "SELECT COUNT(*) FROM memory_scenes WHERE group_id=100"
        )
        assert scenes[0][0] == 0
    finally:
        await store.close()


async def test_boost_group_processed_first(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        # Insert normal group first so discovery order would start with 100.
        await _add(store, 100, "普通群的消息", 1, now)
        await _add(store, 300, "加强群的消息", 2, now + 1)
        router = RecordingRouter()
        hm = HumanMemory(
            store=store,
            router=router,
            settings=_settings(
                tmp_path / "bot.db",
                memory_boost_group_ids="300",
                group_names="100:普通群,300:加强群",
            ),
            tz=TZ,
        )
        await hm.run(concurrency=1)
        await hm.aclose()
        assert router.prompts, "应有场景被整理"
        assert "加强群" in router.prompts[0], "加强群应排在整理队列最前"
        assert "普通群" in router.prompts[-1]
    finally:
        await store.close()


async def test_bot_marks_lurk_message_processed_without_enqueuing(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        settings = make_settings(
            db_path=str(tmp_path / "bot.db"),
            memory_enabled=True,
            memory_live_enabled=True,
            memory_live_window_seconds=60,
            memory_lurk_group_ids="200",
            bot_qq=10001,
            bot_name="小助手",
            max_message_age_seconds=99999,
            batch_enabled=False,
        )
        router = SimpleNamespace(status=lambda: {}, stats=lambda: {})
        client = SimpleNamespace(self_id=10001, self_name="小助手")
        bot = QQBot(
            settings=settings,
            store=store,
            router=router,
            client=client,
            extractor=SimpleNamespace(),
            tz=TZ,
        )
        now = int(time.time())
        event = {
            "post_type": "message",
            "message_type": "group",
            "group_id": 200,
            "user_id": 1001,
            "message_id": 9001,
            "time": now,
            "message": [{"type": "text", "data": {"text": "大群闲聊一句话"}}],
            "sender": {"nickname": "李四", "card": "", "role": "member"},
        }
        await bot.on_event(event)
        realtime = bot.memory_realtime
        assert realtime is not None
        assert not realtime._pending.get(200), "潜水群不应进入实时整理窗口"
        row = await store.db.execute_fetchall(
            "SELECT id FROM messages WHERE group_id=200 AND message_id=9001"
        )
        assert row, "消息应照常入库"
        marked = await store.db.execute_fetchall(
            "SELECT 1 FROM memory_processed WHERE group_id=200 AND message_id=?",
            (row[0][0],),
        )
        assert marked, "潜水群消息应立即标记为已处理"
        await realtime.aclose()
    finally:
        await store.close()


def test_sort_facts_boost_ranks_boost_origin_first():
    now = int(time.time())
    weak_boost = {
        "key": "学校",
        "value": "加强群学校",
        "origin_group_id": 300,
        "salience": 0.45,
        "decay_class": "stable",
        "last_reinforced_at": now,
    }
    strong_plain = {
        "key": "学校",
        "value": "普通群学校",
        "origin_group_id": 100,
        "salience": 0.5,
        "decay_class": "stable",
        "last_reinforced_at": now,
    }
    base = sort_facts_for_recall([weak_boost, strong_plain], 100, now)
    assert base[0]["value"] == "普通群学校"
    boosted = sort_facts_for_recall([weak_boost, strong_plain], 100, now, {300})
    assert boosted[0]["value"] == "加强群学校"


def test_update_group_memory_mode_persists(tmp_path):
    db = str(tmp_path / "bot.db")
    settings = make_settings(db_path=db)
    update_group(settings, 100, memory_mode="boost")
    assert settings.memory_boost_group_set == {100}
    assert settings.memory_lurk_group_set == set()
    update_group(settings, 200, memory_mode="lurk")
    assert settings.memory_lurk_group_set == {200}
    assert settings.memory_boost_group_set == {100}
    # lurk wins over boost for the same group (single-mode per group).
    update_group(settings, 100, memory_mode="lurk")
    assert settings.memory_boost_group_set == set()
    assert settings.memory_lurk_group_set == {200, 100}
    update_group(settings, 100, memory_mode="inherit")
    assert 100 not in settings.memory_lurk_group_set
    # Persisted overrides survive reload.
    fresh = make_settings(db_path=db)
    load_control_overrides(fresh)
    assert fresh.memory_lurk_group_set == {200}
    assert fresh.memory_boost_group_set == set()
    try:
        update_group(settings, 100, memory_mode="nonsense")
        raise AssertionError("invalid mode must raise")
    except ValueError:
        pass


async def test_backlog_explicit_groups_ignore_lurk(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await _add(store, 100, "显式指定也要能整理", 1, now)
        router = RecordingRouter()
        hm = HumanMemory(
            store=store,
            router=router,
            settings=_settings(tmp_path / "bot.db", memory_lurk_group_ids="100"),
            tz=TZ,
        )
        result = await hm.run(group_ids=[100], concurrency=1)
        await hm.aclose()
        assert router.calls > 0
        assert result.get("lurked_messages", 0) == 0
    finally:
        await store.close()
