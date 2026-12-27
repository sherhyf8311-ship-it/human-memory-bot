from __future__ import annotations

import asyncio
import json
import time
from zoneinfo import ZoneInfo

from app.llm.base import ChatResult
from app.memory.human import HumanMemory
from app.memory.db import Store
from app.models import IncomingMessage
from tests.helpers import make_settings


class SceneRouter:
    def __init__(self, extracts, verifies):
        self.extracts = list(extracts)
        self.verifies = list(verifies)
        self.prompts: list[str] = []
        self.calls = 0

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        self.calls += 1
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "你在复核群" in prompt:
            reply = self.verifies.pop(0) if len(self.verifies) > 1 else self.verifies[0]
            return ChatResult(reply, "fake")
        reply = self.extracts.pop(0) if len(self.extracts) > 1 else self.extracts[0]
        return ChatResult(reply, "fake")

    def status(self):
        return {}

    def stats(self):
        return {"requests": self.calls}


def settings_for(db_path, **overrides):
    values = dict(
        db_path=str(db_path),
        memory_enabled=True,
        memory_live_enabled=True,
        memory_live_verify=True,
        memory_live_window_seconds=0.05,
        memory_live_window_max_wait_seconds=0.2,
        memory_scene_gap_seconds=180,
        memory_scene_max_messages=120,
        memory_scene_max_chars=12000,
        group_names="100:竹林小屋",
        group_whitelist="100",
    )
    values.update(overrides)
    return make_settings(**values)


async def add(store, *, gid=100, uid=1002, nick="张三", text="", ts=None, mid=None, is_bot=False):
    db_id, inserted = await store.add_message(
        message_id=mid,
        group_id=gid,
        user_id=uid,
        nickname=nick,
        content=text,
        ts=int(ts if ts is not None else time.time()),
        is_bot=is_bot,
    )
    assert inserted and db_id is not None
    return db_id


async def test_scene_pipeline_writes_human_memory_and_views(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        earlier_id = await add(store, uid=1003, nick="王五", text="你晚上能喝咖啡吗", ts=now - 600, mid=1)
        await store.db.execute(
            "INSERT INTO memory_processed(group_id,message_id) VALUES (?,?)",
            (100, earlier_id),
        )
        await store.db.commit()
        id1 = await add(store, uid=1002, nick="张三", text="我晚上不喝咖啡，会睡不着", ts=now - 20, mid=2)
        id2 = await add(store, uid=1001, nick="李四", text="我也是，一喝咖啡就睡不着", ts=now - 16, mid=3)
        await add(store, uid=10001, nick="阿尔法", text="那晚上就别喝啦", ts=now - 12, mid=4, is_bot=True)
        extract = json.dumps(
            {
                "scene": {
                    "topic": "晚上喝咖啡",
                    "summary": "张三说自己晚上不喝咖啡，会睡不着；李四也有同感。",
                    "importance": 2,
                },
                "memories": [
                    {
                        "line": 1,
                        "kind": "偏好",
                        "key": "饮食习惯",
                        "statement": "晚上不喝咖啡，怕睡不着",
                        "scope": "global",
                        "source_type": "self_stated",
                        "quote": "我晚上不喝咖啡，会睡不着",
                    }
                ],
                "relationships": [
                    {"from_line": 1, "to_line": 2, "rel": "朋友", "quote": "我也是"}
                ],
                "prospective": [
                    {
                        "line": 2,
                        "kind": "plan",
                        "content": "今晚不喝咖啡",
                        "quote": "一喝咖啡就睡不着",
                        "days": 3,
                    }
                ],
                "entities": [{"line": 1, "name": "咖啡", "kind": "工具"}],
            },
            ensure_ascii=False,
        )
        verify = json.dumps(
            {
                "scene": {"action": "keep"},
                "memories": [{"i": 0, "action": "keep"}],
                "relationships": [{"i": 0, "action": "keep"}],
                "prospective": [{"i": 0, "action": "keep"}],
                "entities": [{"i": 0, "action": "keep"}],
            },
            ensure_ascii=False,
        )
        router = SceneRouter([extract], [verify])
        settings = settings_for(tmp_path / "bot.db")
        hm = HumanMemory(
            store=store, router=router, settings=settings, tz=ZoneInfo("Asia/Shanghai")
        )
        result = await hm.run(group_ids=[100])
        await hm.aclose()
        assert result["scenes"] == 1
        assert result["memories"] == 1
        assert result["relationships"] == 1
        assert result["prospective"] == 1
        assert result["entities"] == 1
        assert len(router.prompts) == 2
        assert "更早上下文" in router.prompts[0]
        assert "你晚上能喝咖啡吗" in router.prompts[0]
        assert "🤖" in router.prompts[0]
        assert "记忆[0]" in router.prompts[1]

        scenes = await store.memory_episodes()
        assert scenes and scenes[0]["kind"] == "scene"
        assert "张三" in scenes[0]["text"]
        detail = await store.memory_profile_detail(1002)
        assert detail is not None
        assert detail["facts"] and detail["facts"][0]["value"] == "晚上不喝咖啡，怕睡不着"
        assert "confidence" not in detail["facts"][0]
        assert detail["facts"][0]["source_type"] == "self_stated"
        assert detail["facts"][0]["evidence"][0]["message_id"] == id1
        profile = await store.get_profile(1002)
        assert profile and profile.facts
        assert profile.facts[0]["value"] == "晚上不喝咖啡，怕睡不着"
        assert profile.facts[0].get("human") is True
        assert "晚上不喝咖啡" in profile.summary
        memories = await store.db.execute_fetchall(
            "SELECT * FROM person_memories WHERE user_id=1002"
        )
        assert len(memories) == 1
        assert await store.db.execute_fetchall(
            "SELECT 1 FROM memory_processed WHERE message_id=?", (id2,)
        )
        rel = await store.db.execute_fetchall("SELECT * FROM person_relationships")
        assert len(rel) == 1
        pros = await store.db.execute_fetchall("SELECT * FROM prospective_items")
        assert len(pros) == 1
    finally:
        await store.close()


async def test_verify_drops_rhetorical_age_claim(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=90001, nick="阿尔法", text="16岁都没有", ts=now - 60, mid=1, is_bot=True)
        await add(store, uid=20003, nick="小张", text="16岁都没有666", ts=now - 50, mid=2)
        await add(store, uid=20002, nick="小明", text="不到16能怎样。", ts=now - 40, mid=3)
        extract = json.dumps(
            {
                "scene": {"topic": "年龄玩笑", "summary": "群友在聊 16 岁的话题。", "importance": 2},
                "memories": [
                    {
                        "line": 2,
                        "kind": "身份",
                        "key": "年龄",
                        "statement": "未满16岁",
                        "scope": "global",
                        "source_type": "self_stated",
                        "quote": "不到16能怎样。",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        # First candidate index is the age memory; verifier drops it.
        verify = json.dumps(
            {
                "scene": {"action": "keep"},
                "memories": [{"i": 0, "action": "drop"}],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        hm = HumanMemory(
            store=store,
            router=SceneRouter([extract], [verify]),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        await hm.run(group_ids=[100])
        await hm.aclose()
        rows = await store.db.execute_fetchall(
            "SELECT * FROM person_memories WHERE user_id=20002"
        )
        assert rows == []
        detail = await store.memory_profile_detail(20002)
        # profile may not exist yet unless scene created one; no age fact anywhere
        if detail:
            assert all("未满16" not in str(f.get("value")) for f in detail.get("facts", []))
    finally:
        await store.close()


async def test_single_value_correction_supersedes_old_value(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=300, nick="阿甲", text="我哈工程的", ts=now - 1000, mid=1)
        await add(store, uid=300, nick="阿甲", text="不，我其实是哈工大的", ts=now - 10, mid=2)
        extract1 = json.dumps(
            {
                "scene": {"topic": "学校", "summary": "阿甲说自己在哈工程。", "importance": 2},
                "memories": [
                    {
                        "line": 1,
                        "kind": "学业",
                        "key": "学校",
                        "statement": "就读于哈尔滨工程大学",
                        "scope": "global",
                        "source_type": "self_stated",
                        "quote": "我哈工程的",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        extract2 = json.dumps(
            {
                "scene": {"topic": "学校更正", "summary": "阿甲更正自己其实在哈工大。", "importance": 2},
                "memories": [
                    {
                        "line": 1,
                        "kind": "学业",
                        "key": "学校",
                        "statement": "就读于哈尔滨工业大学",
                        "scope": "global",
                        "source_type": "self_stated",
                        "quote": "我其实是哈工大的",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        verify = json.dumps(
            {
                "scene": {"action": "keep"},
                "memories": [{"i": 0, "action": "keep"}],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        hm = HumanMemory(
            store=store,
            router=SceneRouter([extract1, extract2], [verify]),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        await hm.run(group_ids=[100])
        await hm.aclose()
        rows = await store.db.execute_fetchall(
            "SELECT status,statement,supersedes_id FROM person_memories WHERE user_id=300 ORDER BY id"
        )
        assert len(rows) == 2
        assert rows[0]["status"] == "superseded"
        assert rows[1]["status"] == "active"
        assert rows[1]["supersedes_id"] == 1
        assert "哈尔滨工业大学" in rows[1]["statement"]
        profile = await store.get_profile(300)
        assert profile
        active = [f for f in profile.facts if "哈尔滨工业大学" in f["value"]]
        assert len(active) == 1
    finally:
        await store.close()


async def test_live_enqueue_flushes_into_scene(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        db_id, _ = await store.add_message(
            message_id=9,
            group_id=100,
            user_id=1002,
            nickname="张三",
            content="我每天跑步五公里",
            ts=now,
        )
        assert db_id
        extract = json.dumps(
            {
                "scene": {"topic": "跑步", "summary": "张三说自己每天跑步五公里。", "importance": 2},
                "memories": [
                    {
                        "line": 1,
                        "kind": "习惯",
                        "key": "运动习惯",
                        "statement": "每天跑步五公里",
                        "scope": "global",
                        "source_type": "self_stated",
                        "quote": "我每天跑步五公里",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        verify = json.dumps(
            {
                "scene": {"action": "keep"},
                "memories": [{"i": 0, "action": "keep"}],
                "relationships": [],
                "prospective": [],
                "entities": [],
            },
            ensure_ascii=False,
        )
        hm = HumanMemory(
            store=store,
            router=SceneRouter([extract], [verify]),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        msg = IncomingMessage(
            db_id=db_id,
            message_id=9,
            group_id=100,
            user_id=1002,
            nickname="张三",
            text="我每天跑步五公里",
            ts=now,
            is_at_bot=False,
            is_reply_to_bot=False,
            is_bot=False,
            raw={},
        )
        hm.enqueue(msg)
        await asyncio.sleep(0.25)
        await hm.flush_now(100)
        await hm.aclose()
        rows = await store.db.execute_fetchall(
            "SELECT statement FROM person_memories WHERE user_id=1002"
        )
        assert len(rows) == 1
        assert "跑步五公里" in rows[0]["statement"]
    finally:
        await store.close()
