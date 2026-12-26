"""Memory v2 upgrades: event threads, evidence/links, visibility, forgetting,
shared experiences, and strong-model review queues."""

from __future__ import annotations

import json
import time
from zoneinfo import ZoneInfo

import pytest

from app.llm.base import ChatResult
from app.memory.db import Store
from app.memory.human import HumanMemory
from app.memory.policy import fact_visibility
from app.memory.review import enqueue_review, run_reviews
from tests.helpers import make_settings


class ScriptedRouter:
    def __init__(self, extracts, verifies=(), reviews=()):
        self.extracts = list(extracts)
        self.verifies = list(verifies)
        self.reviews = list(reviews)
        self.prompts: list[str] = []
        self.calls = 0

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        self.calls += 1
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if mode == "review":
            reply = self.reviews.pop(0) if len(self.reviews) > 1 else self.reviews[0]
        elif "你在复核群" in prompt:
            reply = self.verifies.pop(0) if len(self.verifies) > 1 else self.verifies[0]
        else:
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
        memory_scene_gap_seconds=180,
        memory_scene_max_messages=120,
        memory_scene_max_chars=12000,
        group_names="100:示例群|200:月宫",
        group_whitelist="100,200",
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


async def test_threads_carry_short_followups_across_scenes(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=300, nick="小王", text="周五要二面了，有点紧张", ts=now - 1000, mid=1)
        extract1 = json.dumps(
            {
                "scene": {"topic": "准备面试", "summary": "小王说周五要二面。", "importance": 4},
                "memories": [],
                "relationships": [],
                "prospective": [],
                "entities": [],
                "threads": [
                    {
                        "line": 1,
                        "thread_id": 0,
                        "topic": "小王二面",
                        "goal": "拿到二面通过",
                        "event_type": "goal",
                        "description": "小王周五要参加二面",
                        "status": "open",
                        "quote": "周五要二面了",
                    }
                ],
            },
            ensure_ascii=False,
        )
        await add(store, uid=300, nick="小王", text="过了", ts=now - 10, mid=2)
        # A later scene follows up with a 2-char quote.
        extract2 = json.dumps(
            {
                "scene": {"topic": "面试结果", "summary": "小王说面试过了。", "importance": 4},
                "memories": [],
                "relationships": [],
                "prospective": [],
                "entities": [],
                "threads": [
                    {
                        "line": 1,
                        "thread_id": 1,
                        "topic": "小王二面",
                        "goal": "",
                        "event_type": "success",
                        "description": "二面通过了",
                        "status": "done",
                        "quote": "过了",
                    }
                ],
            },
            ensure_ascii=False,
        )
        hm = HumanMemory(
            store=store,
            router=ScriptedRouter([extract1, extract2], []),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        result = await hm.run(group_ids=[100])
        await hm.aclose()
        assert result["threads"] == 2
        threads = await store.db.execute_fetchall("SELECT * FROM memory_threads")
        assert len(threads) == 1
        assert threads[0]["status"] == "done"
        events = await store.db.execute_fetchall(
            "SELECT * FROM thread_events ORDER BY id"
        )
        assert [e["event_type"] for e in events] == ["goal", "success"]
        assert events[1]["previous_event_id"] == events[0]["id"]
        queue = await store.db.execute_fetchall(
            "SELECT reason FROM memory_review_queue WHERE thread_id=?",
            (int(threads[0]["id"]),),
        )
        assert any(row["reason"] == "thread_success" for row in queue)
    finally:
        await store.close()


async def test_visibility_evidence_links_and_forget_purge(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=300, nick="阿甲", text="我其实是哈工大的", ts=now - 60, mid=1)
        extract = json.dumps(
            {
                "scene": {"topic": "学校", "summary": "阿甲说自己在哈工大。", "importance": 2},
                "memories": [
                    {
                        "line": 1,
                        "kind": "学业",
                        "key": "学校",
                        "statement": "就读于哈尔滨工业大学",
                        "scope": "global",
                        "visibility": "group",
                        "polarity": "neutral",
                        "modality": "corrected",
                        "source_type": "self_stated",
                        "quote": "我其实是哈工大的",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
                "threads": [],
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
            router=ScriptedRouter([extract], [verify]),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        await hm.run(group_ids=[100])
        await hm.aclose()
        row = (
            await store.db.execute_fetchall(
                "SELECT * FROM person_memories WHERE user_id=300"
            )
        )[0]
        assert row["visibility"] == "group"
        assert json.loads(row["allowed_groups"]) == [100]
        assert row["modality"] == "corrected"
        assert fact_visibility(dict(row), 100) is True
        assert fact_visibility(dict(row), 200) is False
        evidence = await store.db.execute_fetchall(
            "SELECT * FROM memory_evidence WHERE memory_id=?", (int(row["id"]),)
        )
        assert len(evidence) == 1
        assert evidence[0]["quote"] == "我其实是哈工大的"
        # forget-me purges derived memory tables
        await store.delete_user_data(100, 300)
        for table, col in (
            ("person_memories", "user_id"),
            ("memory_evidence", "memory_id"),
            ("memory_links", "from_id"),
            ("memory_review_queue", "subject_qq"),
            ("profiles", "user_id"),
        ):
            rows = await store.db.execute_fetchall(
                f"SELECT COUNT(*) AS c FROM {table} WHERE {col}=?", (int(row["id"]) if table in ("memory_evidence", "memory_links") else 300,)
            )
            assert rows[0]["c"] == 0, table
    finally:
        await store.close()


async def test_silent_group_memories_stay_group_scoped(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=301, nick="阿乙", text="我每天跑步五公里", ts=now - 30, mid=1)
        extract = json.dumps(
            {
                "scene": {"topic": "运动", "summary": "阿乙说自己每天跑步五公里。", "importance": 2},
                "memories": [
                    {
                        "line": 1,
                        "kind": "习惯",
                        "key": "运动习惯",
                        "statement": "每天跑步五公里",
                        "scope": "global",
                        "visibility": "global",
                        "source_type": "self_stated",
                        "quote": "我每天跑步五公里",
                    }
                ],
                "relationships": [],
                "prospective": [],
                "entities": [],
                "threads": [],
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
            router=ScriptedRouter([extract], [verify]),
            settings=settings_for(
                tmp_path / "bot.db", group_whitelist="100,200", silent_group_ids="100"
            ),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        await hm.run(group_ids=[100])
        await hm.aclose()
        row = (
            await store.db.execute_fetchall(
                "SELECT visibility,allowed_groups FROM person_memories WHERE user_id=301"
            )
        )[0]
        assert row["visibility"] == "group"
        assert json.loads(row["allowed_groups"]) == [100]
    finally:
        await store.close()


async def test_shared_experience_and_bot_commitment_not_user_evidence(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=302, nick="阿丙", text="明天帮我查下考试安排", ts=now - 50, mid=1)
        await add(store, uid=10001, nick="小助手", text="我明天帮你查考试安排", ts=now - 40, mid=2, is_bot=True)
        extract = json.dumps(
            {
                "scene": {"topic": "查考试安排", "summary": "阿丙请小助手明天帮忙查考试安排，她答应了。", "importance": 3},
                "memories": [],
                "relationships": [],
                "prospective": [],
                "entities": [],
                "threads": [],
            },
            ensure_ascii=False,
        )
        hm = HumanMemory(
            store=store,
            router=ScriptedRouter([extract], []),
            settings=settings_for(tmp_path / "bot.db"),
            tz=ZoneInfo("Asia/Shanghai"),
        )
        await hm.run(group_ids=[100])
        await hm.aclose()
        shared = await store.db.execute_fetchall("SELECT * FROM shared_experiences")
        assert len(shared) == 1 and shared[0]["qq"] == 302
        commits = await store.db.execute_fetchall("SELECT * FROM bot_commitments")
        assert len(commits) == 1 and commits[0]["qq"] == 302
        assert "考试安排" in commits[0]["content"]
        # Bot's promise must never become a user memory fact.
        rows = await store.db.execute_fetchall(
            "SELECT COUNT(*) AS c FROM person_memories WHERE user_id=302"
        )
        assert rows[0]["c"] == 0
    finally:
        await store.close()


async def test_review_queue_applies_structured_patch(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = int(time.time())
        await add(store, uid=300, nick="阿甲", text="我在海城大学", ts=now - 100, mid=1)
        row_id = (
            await store.db.execute(
                """INSERT INTO person_memories
                   (user_id,kind,key_label,statement,scope,status,source_type,
                    evidence,evidence_count,first_seen_ts,last_seen_ts,mention_count,
                    supersedes_id,created_at,updated_at,value_norm,visibility,
                    allowed_groups,origin_group_id,decay_class,salience)
                   VALUES (300,'学业','学校','就读于哈尔滨工程大学','global','active',
                           'self_stated','[]',1,?,?,1,0,?,?, '就读于哈尔滨工程大学',
                           'global','[]',100,'stable',0.55)""",
                    (now - 100, now - 100, now, now),
                )
            ).lastrowid
        await store.db.commit()
        await enqueue_review(
            store, subject_qq=300, reason="conflict", priority=1, group_id=100
        )
        review = json.dumps(
            {
                "decision": "fix",
                "supporting_ids": [],
                "opposing_ids": [row_id],
                "patch": {
                    "memories": [
                        {"id": row_id, "status": "uncertain", "statement": "可能就读于哈尔滨工程大学"}
                    ],
                    "facets": [
                        {"facet": "stable_facts", "summary": "学校信息待确认"}
                    ],
                },
            },
            ensure_ascii=False,
        )
        router = ScriptedRouter([], [], [review])
        settings = settings_for(tmp_path / "bot.db", memory_review_enabled=True)
        result = await run_reviews(router, settings, store, limit=5)
        assert result["processed"] == 1
        row = (
            await store.db.execute_fetchall(
                "SELECT status,statement,value_norm FROM person_memories WHERE id=?",
                (int(row_id),),
            )
        )[0]
        assert row["status"] == "uncertain"
        assert "可能" in row["statement"]
        facet = await store.db.execute_fetchall(
            "SELECT summary FROM profile_facets WHERE user_id=300 AND facet='stable_facts'"
        )
        assert facet and "待确认" in facet[0]["summary"]
        reviews = await store.db.execute_fetchall("SELECT * FROM memory_reviews")
        assert len(reviews) == 1 and reviews[0]["decision"] == "fix"
        queue = await store.db.execute_fetchall(
            "SELECT status FROM memory_review_queue"
        )
        assert queue[0]["status"] == "done"
    finally:
        await store.close()


def test_memory_usage_note_is_injected_when_memory_exists():
    from app.prompts import build_chat_messages
    from app.memory.db import MessageRow
    from app.onebot import IncomingMessage

    settings = make_settings()
    msg = IncomingMessage(
        db_id=1, message_id=1, group_id=100, user_id=300, nickname="阿甲",
        text="你记得我吗", ts=int(time.time()), is_at_bot=False,
        is_reply_to_bot=False, is_bot=False, raw={},
    )
    messages = build_chat_messages(
        persona="persona",
        settings=settings,
        msg=msg,
        profile_facts=[{"key": "学校", "value": "哈工大"}],
        profile_summary="",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
    )
    assert "怎么用你记得的事" in messages[-1]["content"]
    assert "explicit" in messages[-1]["content"]


def test_parse_requests_accepts_counter_and_context():
    from app.memory.request import parse_requests

    reqs = parse_requests(
        [
            {"op": "counter", "query": "学校"},
            {"op": "context", "query": "面试"},
        ]
    )
    assert [r["op"] for r in reqs] == ["counter", "context"]
