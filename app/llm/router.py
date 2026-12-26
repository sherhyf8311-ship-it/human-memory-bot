from __future__ import annotations

import inspect
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import aiohttp
from pydantic import BaseModel, Field

from .base import ChatResult, LLMError
from .openai_compat import OpenAICompatProvider
from .usage import current_llm_group

log = logging.getLogger(__name__)

CIRCUIT_FAILURE_THRESHOLD = 3
CIRCUIT_OPEN_SECONDS = 120


class ProviderSpec(BaseModel):
    base_url: str
    model: str
    api_key: str = ""
    api_key_env: str = ""
    timeout: float = 30.0
    max_tokens: int = 300
    temperature: float = 0.8
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ProvidersConfig(BaseModel):
    chat: list[str]
    extract: list[str] = Field(default_factory=list)
    review: list[str] = Field(default_factory=list)
    providers: dict[str, ProviderSpec]


def build_providers_config(data: dict[str, Any]) -> ProvidersConfig:
    config = ProvidersConfig.model_validate(data)
    if not config.extract:
        config.extract = list(config.chat)
    if not config.review:
        config.review = list(config.chat)
    if not config.chat:
        raise ValueError("providers.json: chat list must not be empty")
    for name in set(config.chat + config.extract + config.review):
        if name not in config.providers:
            raise ValueError(
                f"providers.json: route references unknown provider {name!r}"
            )
    return config


def load_providers(path: str | Path) -> ProvidersConfig:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(
            f"LLM provider config not found: {file}. "
            "Copy providers.example.json to providers.json and fill in the API key."
        )
    data = json.loads(file.read_text(encoding="utf-8"))
    return build_providers_config(data)


class LLMRouter:
    """Ordered fallback router with a small circuit breaker."""

    def __init__(
        self,
        config: ProvidersConfig,
        session: aiohttp.ClientSession | None,
        *,
        providers: dict[str, Any] | None = None,
    ):
        self.config = config
        self.session = session
        self.providers: dict[str, Any] = providers or {}

        if not providers:
            self.providers = self._build_providers(config)

        self._failures: dict[str, int] = defaultdict(int)
        self._open_until: dict[str, float] = {}
        self._requests = 0
        self._failed_requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._last_provider = ""
        self._usage_recorder: Any = None

    def set_usage_recorder(self, recorder: Any) -> None:
        """Register an async callback(group_id, prompt, completion, failed).

        It is awaited after each provider attempt made inside
        ``group_llm_scope`` and must never break the model call.
        """
        self._usage_recorder = recorder

    async def _record_usage(
        self, prompt_tokens: int, completion_tokens: int, failed: int = 0
    ) -> None:
        group_id = current_llm_group()
        recorder = self._usage_recorder
        if not group_id or recorder is None:
            return
        try:
            result = recorder(
                int(group_id),
                int(prompt_tokens or 0),
                int(completion_tokens or 0),
                int(failed),
            )
            if inspect.isawaitable(result):
                await result
        except Exception:  # noqa: BLE001 - accounting must not break replies
            log.debug("LLM group usage recorder failed", exc_info=True)

    def _build_providers(self, config: ProvidersConfig) -> dict[str, Any]:
        providers: dict[str, Any] = {}
        for name, spec in config.providers.items():
            key = spec.api_key
            if not key and spec.api_key_env:
                key = os.getenv(spec.api_key_env, "")
            provider = OpenAICompatProvider(
                name=name,
                session=self.session,
                base_url=spec.base_url,
                model=spec.model,
                api_key=key,
                timeout=spec.timeout,
                max_tokens=spec.max_tokens,
                temperature=spec.temperature,
                extra_headers=spec.extra_headers,
                extra_body=spec.extra_body,
            )
            providers[name] = provider
            if not provider.available:
                log.warning(
                    "LLM provider %s is unavailable (missing API key or model)",
                    name,
                )
        return providers

    def apply_config(self, config: ProvidersConfig) -> None:
        """Hot-swap routes and providers without restarting the process."""
        self.config = config
        self.providers = self._build_providers(config)
        self._failures = defaultdict(int)
        self._open_until = {}
        log.info(
            "LLM routes hot-applied chat=%s extract=%s review=%s",
            config.chat,
            config.extract,
            config.review,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        mode: str = "chat",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResult:
        if mode == "chat":
            names = self.config.chat
        elif mode == "review":
            names = self.config.review or self.config.chat
        else:
            names = self.config.extract
        if not names:
            names = self.config.chat

        now = time.monotonic()
        errors: list[str] = []

        for name in names:
            if self._open_until.get(name, 0.0) > now:
                continue
            provider = self.providers.get(name)
            if provider is None:
                continue
            if getattr(provider, "available", True) is False:
                continue
            try:
                result = await provider.chat(
                    messages, max_tokens=max_tokens, temperature=temperature
                )
                self._failures[name] = 0
                self._open_until.pop(name, None)
                self._requests += 1
                self._prompt_tokens += result.prompt_tokens
                self._completion_tokens += result.completion_tokens
                self._last_provider = name
                await self._record_usage(
                    result.prompt_tokens, result.completion_tokens, 0
                )
                return result
            except Exception as exc:  # noqa: BLE001 - try the next provider
                self._failures[name] += 1
                self._failed_requests += 1
                if self._failures[name] >= CIRCUIT_FAILURE_THRESHOLD:
                    self._open_until[name] = time.monotonic() + CIRCUIT_OPEN_SECONDS
                errors.append(f"{name}: {str(exc)[:300]}")
                log.warning("LLM provider %s failed: %s", name, str(exc)[:300])
                await self._record_usage(0, 0, 1)

        if errors:
            raise LLMError("all providers failed: " + " | ".join(errors))
        raise LLMError("no LLM provider available (check API keys in .env)")

    def status(self) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        return {
            name: {
                "available": bool(getattr(provider, "available", True)),
                "failures": self._failures.get(name, 0),
                "circuit_open": self._open_until.get(name, 0.0) > now,
            }
            for name, provider in self.providers.items()
        }

    def stats(self) -> dict[str, Any]:
        return {
            "requests": self._requests,
            "failed_requests": self._failed_requests,
            "prompt_tokens": self._prompt_tokens,
            "completion_tokens": self._completion_tokens,
            "last_provider": self._last_provider,
        }
