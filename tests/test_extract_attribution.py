from __future__ import annotations

import asyncio
import time
from zoneinfo import ZoneInfo

from app.llm.base import ChatResult
from app.memory.extractor import MemoryExtractor
from tests.helpers import make_settings


class CapturingRouter:
    def __init__(self, fact_json: str, note_json: str = '{"summary":""}'):
        self.fact_json = fact_json
        self.note_json = note_json
        self.prompts: list[str] = []

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        prompt = messages[-1]["content"]
        if "群聊纪要" in prompt:
            return ChatResult(self.note_json, "fake")
        self.prompts.append(prompt)
        return ChatResult(self.fact_json, "fake")

    def status(self):
        return {"fake": {"available": True}}

    def stats(self):
        return {"requests": len(self.prompts)}


async def test_extraction_sees_other_speakers_and_marks_target(store):
    """The attribution bug (anonymized fixture): extraction only saw the target's own lines, so
    a chime-in got attributed as her own situation. The prompt must now
    carry the surrounding conversation with names and ★ on the target."""
    now = int(time.time())
    # Group discussion about 数学一 by someone else...
    for i in range(3):
        await store.add_message(
            message_id=500 + i,
            group_id=1,
            user_id=777,
            nickname="考研人",
            content=f"数学一太难了，我还有{i}套卷子",
            ts=now - 300 + i * 5,
        )
    # ...and the target merely chiming in.
    await store.add_message(
        message_id=600,
        group_id=1,
        user_id=1001,
        nickname="群友甲",
        content="数学一能考74分吗",
        ts=now - 280,
    )
    router = CapturingRouter(
        '{"facts":[{"key":"日常","value":"常聊考试","confidence":0.6}],"summary":"常聊考试"}'
    )
    settings = make_settings(memory_min_user_messages=1)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.run([1])

    assert router.prompts, "extraction prompt was never built"
    prompt = router.prompts[0]
    # Other speakers' lines are present as context...
    assert "考研人" in prompt
    assert "数学一太难了" in prompt
    # ...and the target's line is marked with ★.
    assert "★群友甲" in prompt
    # The attribution rule is spelled out.
    assert "不要把别人的话题安到TA头上" in prompt


async def test_chunk_context_includes_neighbors(store):
    now = int(time.time())
    # Target speaks, later someone else replies in the same window.
    await store.add_message(
        message_id=700,
        group_id=1,
        user_id=1001,
        nickname="群友甲",
        content="下周有考试",
        ts=now - 200,
    )
    await store.add_message(
        message_id=701,
        group_id=1,
        user_id=888,
        nickname="路人",
        content="我也考",
        ts=now - 190,
    )
    router = CapturingRouter('{"facts":[],"summary":""}')
    settings = make_settings(memory_min_user_messages=1)
    extractor = MemoryExtractor(store, router, settings, ZoneInfo("Asia/Shanghai"))
    await extractor.extract_user(1, 1001, min_messages=1)
    assert router.prompts
    assert "路人" in router.prompts[0]
    assert "我也考" in router.prompts[0]
