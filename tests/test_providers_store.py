"""App-managed LLM provider config: overrides, write-only secrets, validation."""

from __future__ import annotations

import json

import pytest

from app.llm.providers_store import (
    load_effective_providers,
    providers_snapshot,
    save_providers,
)
from tests.helpers import make_settings


def make_provider_settings(tmp_path, monkeypatch):
    base = tmp_path / "providers.json"
    base.write_text(
        json.dumps(
            {
                "chat": ["alpha", "beta"],
                "extract": ["alpha"],
                "review": ["beta"],
                "providers": {
                    "alpha": {
                        "base_url": "https://alpha.example/v1",
                        "api_key_env": "ALPHA_KEY",
                        "model": "alpha-model",
                        "timeout": 30,
                        "max_tokens": 300,
                        "temperature": 0.8,
                        "extra_body": {"thinking": {"type": "disabled"}},
                    },
                    "beta": {
                        "base_url": "https://beta.example/v1",
                        "api_key_env": "BETA_KEY",
                        "model": "beta-model",
                        "timeout": 30,
                        "max_tokens": 300,
                        "temperature": 0.8,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ALPHA_KEY", "env-alpha-secret")
    monkeypatch.delenv("BETA_KEY", raising=False)
    return make_settings(db_path=str(tmp_path / "bot.db"), providers_file=str(base))


def test_snapshot_hides_keys_and_reports_source(tmp_path, monkeypatch):
    settings = make_provider_settings(tmp_path, monkeypatch)
    snap = providers_snapshot(settings)
    assert snap["chat"] == ["alpha", "beta"]
    assert snap["providers"]["alpha"]["api_key_set"] is True
    assert snap["providers"]["alpha"]["api_key_source"] == "env"
    assert snap["providers"]["beta"]["api_key_set"] is False
    assert "env-alpha-secret" not in json.dumps(snap)


def test_save_provider_fields_and_secret_then_effective_load(tmp_path, monkeypatch):
    settings = make_provider_settings(tmp_path, monkeypatch)
    snap = save_providers(
        settings,
        {
            "chat": ["beta", "alpha"],
            "extract": ["beta"],
            "review": ["beta"],
            "providers": {
                "beta": {
                    "base_url": "https://beta2.example/v1",
                    "model": "beta-model-2",
                    "timeout": 45,
                    "max_tokens": 800,
                    "temperature": 0.4,
                    "extra_body": {"thinking": {"type": "enabled"}},
                    "new_api_key": "app-beta-secret",
                },
                "alpha": {
                    "base_url": "https://alpha.example/v1",
                    "api_key_env": "ALPHA_KEY",
                    "model": "alpha-model",
                    "timeout": 30,
                    "max_tokens": 300,
                    "temperature": 0.8,
                    "extra_body": {"thinking": {"type": "disabled"}},
                },
            },
        },
    )
    assert snap["chat"] == ["beta", "alpha"]
    beta = snap["providers"]["beta"]
    assert beta["base_url"] == "https://beta2.example/v1"
    assert beta["model"] == "beta-model-2"
    assert beta["timeout"] == 45
    assert beta["max_tokens"] == 800
    assert beta["api_key_set"] is True
    assert beta["api_key_source"] == "app"
    assert "app-beta-secret" not in json.dumps(snap)

    overrides = json.loads(
        (tmp_path / "provider_overrides.json").read_text(encoding="utf-8")
    )
    assert "api_key" not in overrides["providers"]["beta"]
    secrets = json.loads(
        (tmp_path / "provider_secrets.json").read_text(encoding="utf-8")
    )
    assert secrets["beta"] == "app-beta-secret"

    config = load_effective_providers(settings)
    assert config.chat == ["beta", "alpha"]
    assert config.providers["beta"].model == "beta-model-2"
    assert config.providers["beta"].api_key == "app-beta-secret"
    assert config.providers["beta"].extra_body == {"thinking": {"type": "enabled"}}
    assert config.providers["alpha"].api_key == ""


def test_clear_secret_falls_back_to_env(tmp_path, monkeypatch):
    settings = make_provider_settings(tmp_path, monkeypatch)
    save_providers(
        settings,
        {"providers": {"alpha": {"new_api_key": "app-alpha"}}},
    )
    assert load_effective_providers(settings).providers["alpha"].api_key == "app-alpha"
    snap = save_providers(
        settings,
        {"providers": {"alpha": {"clear_api_key": True}}},
    )
    assert snap["providers"]["alpha"]["api_key_source"] == "env"
    assert load_effective_providers(settings).providers["alpha"].api_key == ""


def test_save_rejects_invalid_provider_and_route(tmp_path, monkeypatch):
    settings = make_provider_settings(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        save_providers(
            settings, {"providers": {"alpha": {"base_url": "ftp://bad"}}}
        )
    with pytest.raises(ValueError):
        save_providers(settings, {"chat": ["missing-provider"]})
    with pytest.raises(ValueError):
        save_providers(
            settings,
            {"providers": {"alpha": {"extra_body": ["not", "an", "object"]}}},
        )
