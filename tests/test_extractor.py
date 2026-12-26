from __future__ import annotations

import time
from zoneinfo import ZoneInfo

from app.llm.base import ChatResult
from app.memory.extractor import MemoryExtractor
from tests.helpers import make_settings


class FakeRouter:
    def __init__(self, fact_json: str, note_json: str = '{"summary":"大家在聊考试"}'):
        self.fact_json = fact_json
        self.note_json = note_json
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
        if "群聊纪要" in prompt:
            return ChatResult(self.note_json, "fake")
        return ChatResult(self.fact_json, "fake")

    def status(self):
        return {"fake": {"available": True}}

    def stats(self):
        return {"requests": self.calls}


async def seed_messages(store, group_id=1, user_id=1001, count=3, start=None):
    now = start or int(time.time())
    for i in range(count):
        await store.add_message(
            message_id=user_id * 100 + i,
            group_id=group_id,
            user_id=user_id,
            nickname="张三",
            content=f"我是第{i}条消息",
            ts=now - 300 + i * 10,
        )
    return now


async def test_extractor_creates_profile_and_note(store):
    now = int(time.time())
    await seed_messages(store, user_id=1001, count=3, start=now)
    await seed_messages(store, user_id=1002, count=2, start=now)

    router = FakeRouter(
        '{"facts":[{"key":"职业","value":"大学生","confidence":0.9}],'
        '"summary":"一名大学生，最近在准备考试"}'
    )
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))

    result = await extractor.run([1])
    assert result["profiles_updated"] == 1
    assert result["notes_updated"] == 1

    profile = await store.get_profile(1001)
    assert profile is not None
    assert profile.facts[0]["value"].startswith("大学生")
    assert "大学生" in profile.summary
    assert profile.last_extracted_ts > 0

    notes = await store.group_notes(1, 2)
    assert notes and notes[0][1] == "大家在聊考试"


async def test_extractor_survives_invalid_json(store):
    now = int(time.time())
    await seed_messages(store, user_id=1001, count=3, start=now)
    router = FakeRouter("这不是 JSON", note_json="也不是 JSON")
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))

    result = await extractor.run([1])
    assert result["profiles_updated"] == 0
    # Unparseable answers are retried on the next run (watermark unchanged)
    # rather than counted as hard failures; only exceptions count now.
    assert await store.get_profile(1001) is None


async def test_extractor_filters_sensitive_facts(store):
    now = int(time.time())
    await seed_messages(store, user_id=1001, count=3, start=now)
    router = FakeRouter(
        '{"facts":[{"key":"手机号","value":"13800138000","confidence":0.9}],'
        '"summary":"喜欢篮球"}'
    )
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))

    await extractor.run([1])
    profile = await store.get_profile(1001)
    assert profile is not None
    assert profile.facts == []
    assert profile.summary == "喜欢篮球"


async def test_extractor_skips_optout(store):
    now = int(time.time())
    await seed_messages(store, user_id=1001, count=3, start=now)
    await store.set_optout(1, 1001)

    router = FakeRouter(
        '{"facts":[{"key":"职业","value":"大学生","confidence":0.9}],"summary":""}'
    )
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))

    result = await extractor.run([1])
    assert result["profiles_updated"] == 0
    assert await store.get_profile(1001) is None


async def test_extraction_in_group_b_keeps_group_a_facts(store):
    """One brain: facts learned in group A survive an extraction that runs
    for the same user in group B."""
    now = int(time.time())
    await seed_messages(store, group_id=1, user_id=1001, count=3, start=now)

    router = FakeRouter(
        '{"facts":[{"key":"职业","value":"大学生","confidence":0.9}],'
        '"summary":"一名大学生"}'
    )
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.run([1])

    # Later, the same person chats in group B and is extracted there.
    await seed_messages(store, group_id=2, user_id=1001, count=3, start=now + 100)
    router2 = FakeRouter(
        '{"facts":[{"key":"爱好","value":"跑步","confidence":0.8}],'
        '"summary":"喜欢跑步"}'
    )
    extractor2 = MemoryExtractor(store, router2, settings, ZoneInfo("Asia/Shanghai"))
    await extractor2.run([2])

    profile = await store.get_profile(1001)
    assert profile is not None
    values = {f["key"]: f["value"] for f in profile.facts}
    assert values.get("职业").startswith("大学生") and values.get("爱好").startswith(
        "跑步"
    )
    assert profile.group_ids == [1, 2]


class EmptyRouter:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        self.calls += 1
        prompt = messages[-1]["content"]
        if "群聊纪要" in prompt:
            return ChatResult('{"summary":""}', "fake")
        return ChatResult('{"facts":[],"summary":""}', "fake")

    def status(self):
        return {"fake": {"available": True}}

    def stats(self):
        return {"requests": self.calls}


async def test_empty_extraction_advances_without_wiping_memory(store):
    """Empty model answers now advance the per-group watermark (chunked
    backlog must make progress) but must never wipe existing facts."""
    now = int(time.time())
    await seed_messages(store, group_id=1, user_id=1001, count=3, start=now)
    settings = make_settings(memory_min_user_messages=3)
    router = EmptyRouter()
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    result = await extractor.run([1])

    # Nothing was learned, but the backlog is consumed: watermark set, no facts.
    profile = await store.get_profile(1001)
    assert profile is not None
    assert profile.facts == []
    assert profile.watermarks.get(1, 0) > 0
    assert result["profiles_updated"] == 0

    # A second run has nothing new to read.
    calls_before = router.calls
    await extractor.run([1])
    assert router.calls == calls_before

    # Existing data survives empty extractions.
    await store.upsert_profile(
        group_id=1,
        user_id=1001,
        nickname="张三",
        facts=[{"key": "职业", "value": "大学生", "confidence": 0.9}],
        summary="一名大学生",
        last_extracted_ts=0,
    )
    await seed_messages(store, group_id=1, user_id=1001, count=3, start=now + 50)
    await extractor.run([1])
    profile = await store.get_profile(1001)
    assert profile is not None
    assert profile.facts and profile.facts[0]["value"] == "大学生"
    assert profile.summary == "一名大学生"


async def test_extraction_collects_name_aliases(store):
    """Group cards differ per group; the profile must remember every display
    name so name recall keeps working across groups."""
    now = int(time.time())
    await seed_messages(store, group_id=1, user_id=1001, count=3, start=now)
    # The same person under a different card in another group.
    for i in range(2):
        await store.add_message(
            message_id=99900 + i,
            group_id=2,
            user_id=1001,
            nickname="小蓝",
            content=f"另一群的第{i}条",
            ts=now - 100 + i,
        )
    router = FakeRouter(
        '{"facts":[{"key":"身份","value":"大学生","confidence":0.9}],"summary":"一名大学生"}'
    )
    settings = make_settings(memory_min_user_messages=3)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.run([1])

    profile = await store.get_profile(1001)
    assert profile is not None
    assert "小蓝" in profile.aliases
    assert "张三" in profile.aliases


async def test_full_history_is_chunked_and_merges(store):
    """All of a user's backlog is extracted, in chunks, merging into one
    profile; per-group watermarks advance chunk by chunk."""
    now = int(time.time())
    settings = make_settings(
        memory_min_user_messages=3, memory_extract_chunk_messages=2
    )
    for i in range(5):
        await store.add_message(
            message_id=7000 + i,
            group_id=1,
            user_id=1001,
            nickname="张三",
            content=f"第{i}条消息，聊点日常",
            ts=now - 500 + i * 10,
        )
    router = FakeRouter(
        '{"facts":[{"key":"爱好","value":"跑步","confidence":0.8}],"summary":"喜欢跑步"}'
    )
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.run([1])

    # 5 messages in chunks of 2 -> 3 extraction calls (+1 note call).
    assert router.calls >= 3
    profile = await store.get_profile(1001)
    assert profile is not None
    values = {f["key"]: f["value"] for f in profile.facts}
    assert values.get("爱好").startswith("跑步")
    assert profile.watermarks.get(1, 0) >= now - 500 + 40


async def test_long_chunk_gets_context_around_each_cluster(store):
    """A chunk spanning hours must not lose context near its later messages."""
    now = int(time.time())
    settings = make_settings(
        memory_min_user_messages=2,
        memory_extract_chunk_messages=200,
        memory_extract_chunk_chars=12000,
    )
    await store.add_message(
        message_id=1001,
        group_id=1,
        user_id=1001,
        nickname="张三",
        content="第一段自述",
        ts=now - 5000,
    )
    await store.add_message(
        message_id=1002,
        group_id=1,
        user_id=1001,
        nickname="张三",
        content="第二段回答",
        ts=now - 50,
    )
    # Fill the middle with far more than the old 400-row limit.
    for i in range(450):
        await store.add_message(
            message_id=2000 + i,
            group_id=1,
            user_id=2002,
            nickname="话痨",
            content=f"填充消息{i}",
            ts=now - 4000 + i,
        )
    await store.add_message(
        message_id=3001,
        group_id=1,
        user_id=3003,
        nickname="提问者",
        content="这是第二段前面的问题",
        ts=now - 80,
    )
    seen_prompts = []

    class CaptureRouter(FakeRouter):
        async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
            seen_prompts.append(messages[-1]["content"])
            return await super().chat(
                messages, mode=mode, max_tokens=max_tokens, temperature=temperature
            )

    router = CaptureRouter('{"facts":[],"summary":""}', note_json='{"summary":""}')
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.extract_user(1, 1001, min_messages=2)
    prompt = seen_prompts[0]
    assert "第一段自述" in prompt and "第二段回答" in prompt
    assert "这是第二段前面的问题" in prompt
