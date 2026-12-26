from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import aiohttp

from .base import ChatResult, LLMError

log = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatProvider:
    """Minimal OpenAI-compatible chat-completions provider.

    Works with GLM, DeepSeek, SiliconFlow, Ollama and most local servers.
    """

    def __init__(
        self,
        *,
        name: str,
        session: aiohttp.ClientSession | None,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 30.0,
        max_tokens: int = 300,
        temperature: float = 0.8,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ):
        self.name = name
        self.session = session
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_headers = extra_headers or {}
        self.extra_body = extra_body or {}

    @property
    def available(self) -> bool:
        if not self.base_url or not self.model:
            return False
        if self.api_key:
            return True
        # Local OpenAI-compatible servers usually accept any/empty key.
        return any(
            h in self.base_url
            for h in ("127.0.0.1", "localhost", "host.docker.internal")
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        if self.session is None:
            raise LLMError(f"{self.name}: no HTTP session")
        if not self.available:
            raise LLMError(f"{self.name}: missing API key or model")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        payload.update(self.extra_body)
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        last_error: Exception | None = None

        for attempt in range(2):
            try:
                timeout = aiohttp.ClientTimeout(total=self.timeout)
                async with self.session.post(
                    url, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    body = await resp.text()
                    if resp.status >= 400:
                        raise LLMError(
                            f"{self.name} HTTP {resp.status}: {body[:300]}",
                            status=resp.status,
                        )
                    data = json.loads(body)
                    choices = data.get("choices") or []
                    if not choices:
                        raise LLMError(f"{self.name}: empty choices")
                    message = choices[0].get("message") or {}
                    content = message.get("content")
                    if not isinstance(content, str):
                        content = "" if content is None else str(content)
                    if not content.strip():
                        # DashScope content filtering (and some timeouts)
                        # returns HTTP 200 with empty content; treat it as a
                        # failure so the router falls through to the next
                        # provider instead of propagating silence.
                        finish = choices[0].get("finish_reason")
                        raise LLMError(
                            f"{self.name}: empty content (finish_reason={finish})"
                        )
                    usage = data.get("usage") or {}
                    return ChatResult(
                        text=content,
                        provider=self.name,
                        prompt_tokens=int(usage.get("prompt_tokens") or 0),
                        completion_tokens=int(usage.get("completion_tokens") or 0),
                    )
            except LLMError as exc:
                last_error = exc
                if exc.status in _RETRYABLE_STATUS and attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                raise
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                json.JSONDecodeError,
            ) as exc:
                last_error = exc
                if attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
                raise LLMError(f"{self.name}: {exc}") from exc

        raise LLMError(f"{self.name}: {last_error}")
