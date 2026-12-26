from __future__ import annotations

from typing import Any

from .base import ChatResult


class MockRouter:
    """Development-only LLM client. Enable with LLM_MOCK=1."""

    def __init__(self) -> None:
        self._requests = 0

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "chat",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        self._requests += 1
        if mode == "extract":
            return ChatResult('{"facts":[],"summary":""}', "mock")

        last = messages[-1]["content"] if messages else ""
        if isinstance(last, list):
            last = " ".join(
                str(part.get("text", ""))
                for part in last
                if isinstance(part, dict) and part.get("type") == "text"
            )
        lines = [line.strip() for line in last.splitlines() if line.strip()]
        snippet = lines[-1] if lines else ""
        if snippet.startswith("张三:") or ": " in snippet:
            snippet = snippet.split(":", 1)[-1].strip()
        snippet = snippet[-40:]
        return ChatResult(f"收到～{snippet}", "mock")

    def status(self) -> dict:
        return {"mock": {"available": True, "failures": 0, "circuit_open": False}}

    def stats(self) -> dict:
        return {
            "requests": self._requests,
            "failed_requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "last_provider": "mock",
        }
