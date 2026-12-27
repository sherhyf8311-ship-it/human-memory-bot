"""Effective LLM provider config with app-managed overrides and secrets.

The base providers.json stays read-only.  Changes saved from the
overrides are written to two files next to the database:

* ``provider_overrides.json`` — routes and non-secret provider fields
* ``provider_secrets.json``  — provider name -> API key (never sent back)

At startup (and when the application reads configuration) both files are merged onto the
base config.  API keys are write-only from the application's point of view.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

from .router import ProvidersConfig, build_providers_config

log = logging.getLogger(__name__)

_ROUTE_KEYS = ("chat", "extract", "review")
_EDITABLE_TEXT = ("base_url", "model", "api_key_env")


def _paths(settings: Any) -> tuple[Path, Path, Path]:
    base = Path(str(getattr(settings, "providers_file", "") or "providers.json"))
    raw = str(getattr(settings, "db_path", "") or "bot.db")
    db = Path(raw)
    parent = db.parent if str(db.parent) not in ("", ".") else Path(".")
    return (
        base,
        parent / "provider_overrides.json",
        parent / "provider_secrets.json",
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError) as exc:
        log.warning("ignoring unreadable %s: %s", path, exc)
        return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def effective_provider_data(settings: Any) -> dict[str, Any]:
    base_path, override_path, secret_path = _paths(settings)
    if not base_path.is_file():
        raise FileNotFoundError(f"LLM provider config not found: {base_path}")
    data = copy.deepcopy(json.loads(base_path.read_text(encoding="utf-8")))
    override = _read_json(override_path)
    if override:
        for key in _ROUTE_KEYS:
            value = override.get(key)
            if isinstance(value, list):
                data[key] = value
        for name, fields in (override.get("providers") or {}).items():
            if not isinstance(fields, dict):
                continue
            providers = data.setdefault("providers", {})
            current = providers.get(name)
            if not isinstance(current, dict):
                current = {}
            merged = dict(current)
            merged.update(fields)
            providers[name] = merged
    secrets = _read_json(secret_path)
    providers = data.get("providers") or {}
    for name, key in secrets.items():
        if isinstance(key, str) and key.strip() and name in providers:
            providers[name]["api_key"] = key.strip()
    return data


def load_effective_providers(settings: Any) -> ProvidersConfig:
    return build_providers_config(effective_provider_data(settings))


def _key_source(
    settings: Any, name: str, base_fields: dict[str, Any], secrets: dict[str, Any]
) -> tuple[bool, str]:
    if str(secrets.get(name) or "").strip():
        return True, "app"
    if str(base_fields.get("api_key") or "").strip():
        return True, "inline"
    env_name = str(base_fields.get("api_key_env") or "").strip()
    if env_name and str(os.getenv(env_name, "") or "").strip():
        return True, "env"
    return False, ""


def providers_snapshot(settings: Any) -> dict[str, Any]:
    """Return effective config with API keys reduced to set/source metadata."""
    base_path, override_path, secret_path = _paths(settings)
    base_data = _read_json(base_path)
    base_providers = base_data.get("providers") or {}
    secrets = _read_json(secret_path)
    data = effective_provider_data(settings)
    providers_out: dict[str, Any] = {}
    for name, fields in (data.get("providers") or {}).items():
        if not isinstance(fields, dict):
            continue
        base_fields = base_providers.get(name) or {}
        if not isinstance(base_fields, dict):
            base_fields = {}
        key_set, key_source = _key_source(settings, name, base_fields, secrets)
        providers_out[name] = {
            "base_url": str(fields.get("base_url") or ""),
            "model": str(fields.get("model") or ""),
            "api_key_env": str(fields.get("api_key_env") or ""),
            "api_key_set": key_set,
            "api_key_source": key_source,
            "timeout": float(fields.get("timeout") or 30),
            "max_tokens": int(fields.get("max_tokens") or 300),
            "temperature": float(fields.get("temperature") if fields.get("temperature") is not None else 0.8),
            "extra_body": fields.get("extra_body") if isinstance(fields.get("extra_body"), dict) else {},
            "extra_headers": fields.get("extra_headers") if isinstance(fields.get("extra_headers"), dict) else {},
        }
    return {
        "chat": list(data.get("chat") or []),
        "extract": list(data.get("extract") or []),
        "review": list(data.get("review") or []),
        "providers": providers_out,
        "overridden": bool(override_path.is_file()),
        "secrets_saved": bool(secret_path.is_file()),
    }


def _parse_route(value: Any, key: str, current: list[str]) -> list[str]:
    if value is None:
        return list(current)
    if isinstance(value, str):
        raw = [part for part in value.replace("\n", ",").split(",")]
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        raise ValueError(f"{key} 必须是线路名称列表")
    out: list[str] = []
    for item in raw:
        name = str(item).strip()
        if name and name not in out:
            out.append(name)
    if key == "chat" and not out:
        raise ValueError("chat 线路不能为空")
    return out


def save_providers(settings: Any, payload: dict[str, Any]) -> dict[str, Any]:
    base_path, override_path, secret_path = _paths(settings)
    if not base_path.is_file():
        raise FileNotFoundError(f"LLM provider config not found: {base_path}")
    base_data = copy.deepcopy(json.loads(base_path.read_text(encoding="utf-8")))
    existing_override = _read_json(override_path)
    secrets = dict(_read_json(secret_path))

    submitted = payload.get("providers")
    if submitted is not None and not isinstance(submitted, dict):
        raise ValueError("providers 必须是对象")

    stored_providers = dict(existing_override.get("providers") or {})
    merged_providers = dict(base_data.get("providers") or {})
    for name, fields in (existing_override.get("providers") or {}).items():
        if isinstance(fields, dict) and isinstance(merged_providers.get(name), dict):
            merged_providers[name] = {**merged_providers[name], **fields}

    for name, fields in (submitted or {}).items():
        name = str(name).strip()
        if not name:
            raise ValueError("provider 名称不能为空")
        if not isinstance(fields, dict):
            raise ValueError(f"{name}: provider 配置必须是对象")
        current = merged_providers.get(name) or {}
        out: dict[str, Any] = {}
        for key in _EDITABLE_TEXT:
            val = str(fields.get(key) if fields.get(key) is not None else current.get(key) or "").strip()
            out[key] = val
        base_url = out["base_url"]
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"{name}: base_url 必须以 http:// 或 https:// 开头")
        if not out["model"]:
            raise ValueError(f"{name}: model 不能为空")
        try:
            timeout = float(fields.get("timeout", current.get("timeout", 30)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: timeout 必须是数字") from exc
        if not (1 <= timeout <= 600):
            raise ValueError(f"{name}: timeout 必须在 1-600 秒")
        try:
            max_tokens = int(fields.get("max_tokens", current.get("max_tokens", 300)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: max_tokens 必须是整数") from exc
        if not (1 <= max_tokens <= 100000):
            raise ValueError(f"{name}: max_tokens 超出范围")
        try:
            temperature = float(
                fields.get("temperature", current.get("temperature", 0.8))
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: temperature 必须是数字") from exc
        if not (0 <= temperature <= 2):
            raise ValueError(f"{name}: temperature 必须在 0-2")
        extra_body = fields.get("extra_body", current.get("extra_body", {}))
        if extra_body is None:
            extra_body = {}
        if not isinstance(extra_body, dict):
            raise ValueError(f"{name}: extra_body 必须是 JSON 对象")
        extra_headers = fields.get("extra_headers", current.get("extra_headers", {}))
        if extra_headers is None:
            extra_headers = {}
        if not isinstance(extra_headers, dict):
            raise ValueError(f"{name}: extra_headers 必须是 JSON 对象")
        out.update(
            {
                "timeout": timeout,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "extra_body": extra_body,
                "extra_headers": {str(k): str(v) for k, v in extra_headers.items()},
            }
        )
        new_key = fields.get("new_api_key")
        if new_key is not None:
            new_key = str(new_key).strip()
            if new_key:
                secrets[name] = new_key
        if fields.get("clear_api_key"):
            secrets.pop(name, None)
        stored_providers[name] = out
        base_spec = merged_providers.get(name) or {}
        merged_providers[name] = {**base_spec, **out}

    routes: dict[str, list[str]] = {}
    for key in _ROUTE_KEYS:
        current = base_data.get(key)
        if not isinstance(current, list):
            current = []
        if key in existing_override and isinstance(existing_override.get(key), list):
            current = existing_override[key]
        routes[key] = _parse_route(payload.get(key), key, current)
    if not routes["extract"]:
        routes["extract"] = list(routes["chat"])
    if not routes["review"]:
        routes["review"] = list(routes["chat"])
    for key in _ROUTE_KEYS:
        for name in routes[key]:
            if name not in merged_providers:
                raise ValueError(f"{key} 线路引用了不存在的 provider: {name}")

    override_payload = {**routes, "providers": stored_providers}
    # Validate the complete effective config before touching files.
    check_data = copy.deepcopy(base_data)
    check_data.update(routes)
    check_providers = dict(base_data.get("providers") or {})
    for name, fields in stored_providers.items():
        base_spec = check_providers.get(name) or {}
        check_providers[name] = {**base_spec, **fields}
    check_data["providers"] = check_providers
    build_providers_config(check_data)

    _write_json(override_path, override_payload)
    _write_json(secret_path, {k: v for k, v in secrets.items() if str(v).strip()})
    return providers_snapshot(settings)
