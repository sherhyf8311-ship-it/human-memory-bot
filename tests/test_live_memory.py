from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.bot import QQBot
from app.llm.base import ChatResult
from app.memory.realtime import RealtimeMemory
from app.onebot import IncomingMessage
from tests.helpers import make_settings


class WindowRouter:
    """Returns extraction and verification replies keyed by the prompt kind."""

    def __init__(self, extract: str, verify: str | None = None):
        self.extract = extract
        self.verify = verify
        self.prompts: list[str] = []
        self.calls = 0

    async def chat(
        self,
        messages,
        *,
        mode="chat",
        max_tokens=None,
        temperature=None,
    ):
        self.calls += 1
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "你在复核群" in prompt:
            return ChatResult(self.verify, "fake")
        return ChatResult(self.extract, "fake")

    def status(self):
        return {}

    def stats(self):
        return {"requests": self.calls}


def make_realtime(store, router, **overrides) -> RealtimeMemory:
    values = dict(
        memory_enabled=True,
        memory_live_enabled=True,
        memory_live_window_seconds=0.05,
        memory_live_window_max_wait_seconds=0.2,
        memory_live_verify=True,
        group_timezone="Asia/Shanghai",
        group_names="100:测试群",
    )
    values.update(overrides)
    settings = make_settings(**values)
    return RealtimeMemory(
        store=store,
        router=router,
        settings=settings,
        tz=ZoneInfo("Asia/Shanghai"),
    )


async def add_msg(store, *, gid, uid, nick, text, ts, message_id=None, is_bot=False):
    db_id, inserted = await store.add_message(
        message_id=message_id,
        group_id=gid,
        user_id=uid,
        nickname=nick,
        content=text,
        ts=ts,
        is_bot=is_bot,
    )
    assert inserted and db_id is not None
    return db_id


def incoming(db_id, *, gid, uid, nick, text, ts, message_id=None, reply_id=None):
    return IncomingMessage(
        db_id=db_id,
        message_id=message_id,
        group_id=gid,
        user_id=uid,
        nickname=nick,
        text=text,
        ts=ts,
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
        reply_id=reply_id,
    )


async def test_window_coalesces_full_context_and_writes_grounded_memory(store):
    gid = 100
    now = int(time.time())
    # Earlier context (not in this window), plus a reply target.
    await add_msg(
        store,
        gid=gid,
        uid=1003,
        nick="王五",
        text="你晚上能喝咖啡吗",
        ts=now - 120,
        message_id=5001,
    )
    msg1_id = await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="我晚上不喝咖啡，会睡不着",
        ts=now - 10,
        message_id=6001,
    )
    msg2_id = await add_msg(
        store,
        gid=gid,
        uid=1001,
        nick="李四",
        text="我也是，一喝咖啡就睡不着",
        ts=now - 6,
        message_id=6002,
    )
    # Bot reply lands after the last human message, before the window flushes.
    await add_msg(
        store,
        gid=gid,
        uid=10001,
        nick="小助手",
        text="那晚上就别喝啦",
        ts=now - 4,
        is_bot=True,
    )
    extract = json.dumps(
        {
            "facts": [
                {
                    "line": 1,
                    "key": "饮食习惯",
                    "value": "晚上不喝咖啡，怕睡不着",
                    "quote": "晚上不喝咖啡，会睡不着",
                    "confidence": 0.9,
                }
            ],
            "episodes": [
                {
                    "line": 2,
                    "kind": "impression",
                    "text": "一喝咖啡就睡不着",
                    "topic": "咖啡",
                }
            ],
            "relations": [
                {"from_line": 1, "to_line": 2, "rel": "朋友", "confidence": 0.8}
            ],
            "entities": [{"line": 1, "name": "咖啡", "kind": "工具"}],
        },
        ensure_ascii=False,
    )
    verify = json.dumps(
        {
            "facts": [{"i": 0, "action": "keep"}],
            "episodes": [{"i": 0, "action": "keep"}],
            "relations": [{"i": 0, "action": "keep"}],
            "entities": [{"i": 0, "action": "keep"}],
        },
        ensure_ascii=False,
    )
    router = WindowRouter(extract, verify)
    realtime = make_realtime(store, router)
    realtime.enqueue(
        incoming(
            msg1_id,
            gid=gid,
            uid=1002,
            nick="张三",
            text="我晚上不喝咖啡，会睡不着",
            ts=now - 10,
            message_id=6001,
            reply_id=5001,
        )
    )
    realtime.enqueue(
        incoming(
            msg2_id,
            gid=gid,
            uid=1001,
            nick="李四",
            text="我也是，一喝咖啡就睡不着",
            ts=now - 6,
            message_id=6002,
        )
    )
    await realtime.flush_now(gid)
    await realtime.aclose()

    assert router.calls == 2
    extract_prompt, verify_prompt = router.prompts
    assert "更早上下文" in extract_prompt
    assert "王五: 你晚上能喝咖啡吗" in extract_prompt
    assert "🤖 小助手: 那晚上就别喝啦" in extract_prompt
    assert "↪ 回复 王五: 你晚上能喝咖啡吗" in extract_prompt
    assert "[1]" in extract_prompt and "张三: 我晚上不喝咖啡，会睡不着" in extract_prompt
    assert "[2]" in extract_prompt and "李四: 我也是，一喝咖啡就睡不着" in extract_prompt
    assert "测试群" in extract_prompt
    assert "事实[0]" in verify_prompt

    profile = await store.get_profile(1002)
    assert profile is not None
    assert profile.facts and profile.facts[0]["key"] == "饮食习惯"
    fact = profile.facts[0]
    assert fact["value"] == "晚上不喝咖啡，怕睡不着"
    assert fact["quote"] == "晚上不喝咖啡，会睡不着"
    assert fact["source_id"] == msg1_id
    assert fact["source_ts"] == now - 10
    assert fact["group_id"] == gid
    assert profile.watermarks.get(gid) == now - 10
    assert await store.meta_get(f"extract_cursor:1002:{gid}") == f"{now - 10}:{msg1_id}"

    profile2 = await store.get_profile(1001)
    assert profile2 is not None
    assert profile2.watermarks.get(gid) == now - 6
    episodes = await store.db.execute_fetchall(
        "SELECT source_id,kind,text,topic FROM episodes WHERE user_id=1001 AND group_id=?",
        (gid,),
    )
    assert len(episodes) == 1
    assert episodes[0]["source_id"] == msg2_id
    assert episodes[0]["kind"] == "impression"
    assert episodes[0]["topic"] == "咖啡"

    rels = await store.relations_for(gid, 1002)
    assert any(r["other"] == 1001 and r["label"] == "朋友" for r in rels)
    ents = await store.entities_for(gid, 1002)
    assert any(e["name"] == "咖啡" and e["kind"] == "工具" for e in ents)

    result = json.loads(await store.meta_get("last_realtime_memory_result"))
    assert result["verified"] is True
    assert result["facts"] == 1 and result["episodes"] == 1
    assert result["relations"] == 1 and result["entities"] == 1


async def test_verify_can_drop_a_candidate(store):
    gid = 100
    now = int(time.time())
    db_id = await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="我家在南京",
        ts=now - 5,
        message_id=7001,
    )
    extract = json.dumps(
        {
            "facts": [
                {
                    "line": 1,
                    "key": "所在地",
                    "value": "家在南京",
                    "quote": "我家在南京",
                    "confidence": 0.9,
                }
            ]
        },
        ensure_ascii=False,
    )
    verify = json.dumps({"facts": [{"i": 0, "action": "drop"}]})
    router = WindowRouter(extract, verify)
    realtime = make_realtime(store, router)
    realtime.enqueue(
        incoming(
            db_id,
            gid=gid,
            uid=1002,
            nick="张三",
            text="我家在南京",
            ts=now - 5,
            message_id=7001,
        )
    )
    await realtime.flush_now(gid)
    await realtime.aclose()

    profile = await store.get_profile(1002)
    assert profile is not None
    assert profile.facts == []
    # Watermark still advances: the window was processed and audited.
    assert profile.watermarks.get(gid) == now - 5
    assert router.calls == 2


async def test_invalid_extraction_leaves_watermark_untouched(store):
    gid = 100
    now = int(time.time())
    db_id = await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="今天去图书馆了",
        ts=now - 5,
        message_id=7002,
    )
    router = WindowRouter("不是 JSON")
    realtime = make_realtime(store, router)
    realtime.enqueue(
        incoming(
            db_id,
            gid=gid,
            uid=1002,
            nick="张三",
            text="今天去图书馆了",
            ts=now - 5,
            message_id=7002,
        )
    )
    await realtime.flush_now(gid)
    await realtime.aclose()

    assert router.calls == 2  # one retry, then give up
    assert await store.get_profile(1002) is None
    assert await store.meta_get("last_realtime_memory_result") is None


async def test_failed_verification_writes_nothing(store):
    gid = 100
    now = int(time.time())
    db_id = await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="我晚上不喝咖啡",
        ts=now - 5,
        message_id=7003,
    )
    extract = json.dumps(
        {
            "facts": [
                {
                    "line": 1,
                    "key": "饮食习惯",
                    "value": "晚上不喝咖啡",
                    "quote": "晚上不喝咖啡",
                    "confidence": 0.9,
                }
            ]
        },
        ensure_ascii=False,
    )
    router = WindowRouter(extract, "也不是 JSON")
    realtime = make_realtime(store, router)
    realtime.enqueue(
        incoming(
            db_id,
            gid=gid,
            uid=1002,
            nick="张三",
            text="我晚上不喝咖啡",
            ts=now - 5,
            message_id=7003,
        )
    )
    await realtime.flush_now(gid)
    await realtime.aclose()

    assert router.calls == 3
    assert await store.get_profile(1002) is None


async def test_older_backlog_is_left_for_daily_extractor(store):
    gid = 100
    now = int(time.time())
    await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="很久以前没提取的消息",
        ts=now - 1000,
        message_id=7100,
    )
    db_id = await add_msg(
        store,
        gid=gid,
        uid=1002,
        nick="张三",
        text="今天去图书馆了",
        ts=now - 5,
        message_id=7004,
    )
    extract = json.dumps({"facts": [], "episodes": [], "relations": [], "entities": []})
    router = WindowRouter(extract)
    realtime = make_realtime(store, router)
    realtime.enqueue(
        incoming(
            db_id,
            gid=gid,
            uid=1002,
            nick="张三",
            text="今天去图书馆了",
            ts=now - 5,
            message_id=7004,
        )
    )
    await realtime.flush_now(gid)
    await realtime.aclose()

    assert router.calls == 1  # empty result means no verification call
    profile = await store.get_profile(1002)
    assert profile is None or profile.watermarks.get(gid, 0) == 0
    assert await store.meta_get(f"extract_cursor:1002:{gid}") is None


async def test_bot_enqueues_even_in_silent_group_without_reply(store):
    settings = make_settings(
        memory_enabled=True,
        memory_live_enabled=True,
        memory_live_window_seconds=60,
        silent_group_ids="200",
        bot_qq=10001,
        bot_name="小助手",
        max_message_age_seconds=99999,
        batch_enabled=False,
    )
    router = SimpleNamespace(status=lambda: {}, stats=lambda: {})
    extractor = SimpleNamespace()
    client = SimpleNamespace(self_id=10001, self_name="小助手")
    bot = QQBot(
        settings=settings,
        store=store,
        router=router,
        client=client,
        extractor=extractor,
        tz=ZoneInfo("Asia/Shanghai"),
    )
    now = int(time.time())
    event = {
        "post_type": "message",
        "message_type": "group",
        "group_id": 200,
        "user_id": 1001,
        "message_id": 9001,
        "time": now,
        "message": [{"type": "text", "data": {"text": "今天天气不错呀"}}],
        "sender": {"nickname": "张三", "card": "", "role": "member"},
    }
    await bot.on_event(event)
    realtime = bot.memory_realtime
    assert realtime is not None
    pending = realtime._pending.get(200, [])
    assert len(pending) == 1 and pending[0].text == "今天天气不错呀"
    rows = await store.recent_messages(200, 5)
    assert [r.content for r in rows] == ["今天天气不错呀"]
    await realtime.aclose()


def test_deterministic_validation_rejects_ungrounded_and_ephemeral_items():
    from app.memory.db import MessageRow

    settings = make_settings(memory_live_verify=True)
    realtime = RealtimeMemory(
        store=None, router=None, settings=settings, tz=ZoneInfo("Asia/Shanghai")
    )
    row = MessageRow(
        id=1,
        message_id=10,
        group_id=100,
        user_id=1002,
        nickname="张三",
        content="项目 12 月初开的，现在基本上就很完善了",
        ts=1000,
        is_bot=False,
    )
    line_map = {1: row}
    facts = realtime._validate_facts(
        [
            {
                "line": 1,
                "key": "项目进度",
                "value": "项目12月初开启，目前基本完善",
                "quote": "项目 12 月初开的，现在基本上就很完善了",
            },
            {
                "line": 1,
                "key": "项目",
                "value": "项目12月初开启",
                "quote": "这句话不在原消息里",
            },
            {
                "line": 1,
                "key": "项目",
                "value": "项目12月初开启，目前基本完善",
                "quote": "项目 12 月初开的，现在基本上就很完善了",
            },
        ],
        100,
        line_map,
        (),
    )
    assert len(facts) == 1 and facts[0]["key"] == "项目"

    entities = realtime._validate_entities(
        [
            {"line": 1, "name": "项目", "kind": "项目"},
            {"line": 1, "name": "火星", "kind": "地点"},
        ],
        line_map,
    )
    assert entities == [{"line": 1, "name": "项目", "kind": "项目"}]
