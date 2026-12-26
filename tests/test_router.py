from __future__ import annotations

import json

import pytest

from app.llm.base import ChatResult, LLMError
from app.llm.router import LLMRouter, ProvidersConfig, load_providers
from app.llm.usage import group_llm_scope


class FakeProvider:
    def __init__(self, name: str, *, fail: bool = False):
        self.name = name
        self.fail = fail
        self.calls = 0

    @property
    def available(self) -> bool:
        return True

    async def chat(
        self,
        messages,
        *,
        max_tokens=None,
        temperature=None,
    ) -> ChatResult:
        self.calls += 1
        if self.fail:
            raise LLMError("boom")
        return ChatResult("ok", self.name)


class TokenProvider(FakeProvider):
    def __init__(
        self,
        name: str,
        *,
        fail: bool = False,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
    ):
        super().__init__(name, fail=fail)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens

    async def chat(self, messages, *, max_tokens=None, temperature=None) -> ChatResult:
        self.calls += 1
        if self.fail:
            raise LLMError("boom")
        return ChatResult(
            "ok",
            self.name,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
        )


async def test_router_records_group_usage_only_inside_scope():
    bad = TokenProvider("bad", fail=True)
    good = TokenProvider("good", prompt_tokens=120, completion_tokens=30)
    config = ProvidersConfig(chat=["bad", "good"], extract=["good"], providers={})
    router = LLMRouter(config, None, providers={"bad": bad, "good": good})
    recorded: list[tuple[int, int, int, int]] = []

    async def recorder(group_id, prompt, completion, failed):
        recorded.append((group_id, prompt, completion, failed))

    router.set_usage_recorder(recorder)

    with group_llm_scope(12345):
        await router.chat([{"role": "user", "content": "hi"}])
    await router.chat([{"role": "user", "content": "no group"}])

    assert recorded == [(12345, 0, 0, 1), (12345, 120, 30, 0)]


async def test_router_usage_recorder_failure_does_not_break_chat():
    good = TokenProvider("good")
    config = ProvidersConfig(chat=["good"], extract=["good"], providers={})
    router = LLMRouter(config, None, providers={"good": good})

    async def broken(*_args):
        raise RuntimeError("db busy")

    router.set_usage_recorder(broken)
    with group_llm_scope(777):
        result = await router.chat([{"role": "user", "content": "hi"}])
    assert result.text == "ok"


async def test_router_falls_back_to_second_provider():
    bad = FakeProvider("bad", fail=True)
    good = FakeProvider("good")
    config = ProvidersConfig(chat=["bad", "good"], extract=["good"], providers={})
    router = LLMRouter(config, None, providers={"bad": bad, "good": good})

    result = await router.chat([{"role": "user", "content": "hi"}])
    assert result.text == "ok"
    assert result.provider == "good"
    assert bad.calls == 1
    assert good.calls == 1


async def test_router_circuit_breaker_skips_failing_provider():
    bad = FakeProvider("bad", fail=True)
    good = FakeProvider("good")
    config = ProvidersConfig(chat=["bad", "good"], extract=["good"], providers={})
    router = LLMRouter(config, None, providers={"bad": bad, "good": good})

    for _ in range(4):
        await router.chat([{"role": "user", "content": "hi"}])

    assert bad.calls == 3
    assert good.calls == 4
    assert router.status()["bad"]["circuit_open"] is True


async def test_router_raises_when_all_fail():
    bad = FakeProvider("bad", fail=True)
    config = ProvidersConfig(chat=["bad"], extract=["bad"], providers={})
    router = LLMRouter(config, None, providers={"bad": bad})

    with pytest.raises(LLMError):
        await router.chat([{"role": "user", "content": "hi"}])


def test_load_providers(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_GLM_KEY", "secret")
    path = tmp_path / "providers.json"
    path.write_text(
        json.dumps(
            {
                "chat": ["glm"],
                "extract": ["glm"],
                "providers": {
                    "glm": {
                        "base_url": "https://example.com/v4",
                        "api_key_env": "TEST_GLM_KEY",
                        "model": "test-model",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    config = load_providers(path)
    assert config.chat == ["glm"]
    assert config.providers["glm"].api_key_env == "TEST_GLM_KEY"

    router = LLMRouter(config, None)
    assert router.status()["glm"]["available"] is True
