from __future__ import annotations

from app.llm.base import ChatResult


class FakeRouter:
    """Hands out canned replies in order; the last one repeats."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies) or ["你好呀，我是小助手。"]
        self.calls: list[list[dict[str, str]]] = []

    async def chat(self, messages, *, mode="chat", max_tokens=None, temperature=None):
        self.calls.append(messages)
        if len(self.replies) > 1:
            reply = self.replies.pop(0)
        else:
            reply = self.replies[0]
        return ChatResult(reply, "fake")

    def status(self):
        return {"fake": {"available": True}}

    def stats(self):
        return {"requests": len(self.calls)}

    def apply_config(self, config):
        self.applied = getattr(self, "applied", [])
        self.applied.append(config)
