from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class LLMError(Exception):
    """Raised when an LLM provider cannot produce a response."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass
class ChatResult:
    text: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatClient(Protocol):
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "chat",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult: ...

    def status(self) -> dict: ...

    def stats(self) -> dict: ...
