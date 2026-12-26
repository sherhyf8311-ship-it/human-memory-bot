"""Local control plane for the bot.

The HTTP endpoints live on the localhost health server; requests are
forwarded to them by whatever local bridge the operator chooses. Runtime toggles and group lists are
persisted to control_overrides.json next to the database so they survive a
restart, and are applied on top of .env at startup.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .config import format_join_risk_rules, parse_join_risk_rules

log = logging.getLogger(__name__)
_UNSET = object()

BOOL_KEYS = frozenset(
    {
        "voice_enabled",
        "sticker_enabled",
        "poke_enabled",
        "active_poke_enabled",
        "serious_mode_enabled",
        "games_enabled",
        "memory_enabled",
        "memory_live_enabled",
        "memory_recall_enabled",
        "private_chat_enabled",
        "recall_forward_enabled",
        "manage_enabled",
        "auto_leave_unlisted",
    }
)
FLOAT_KEYS = {"voice_reply_prob": (0.0, 1.0)}
INT_KEYS = {
    "manage_join_recent_days": (0, 365),
    "manage_join_recent_max_groups": (0, 999),
}
LIST_KEYS = frozenset(
    {
        "strict_group_ids",
        "silent_group_ids",
        "dead_group_ids",
        "proactive_group_ids",
        "group_whitelist",
        "memory_boost_group_ids",
        "memory_lurk_group_ids",
    }
)


def overrides_path(settings: Any) -> Path:
    raw = str(getattr(settings, "db_path", "") or "bot.db")
    db = Path(raw)
    parent = db.parent if str(db.parent) not in ("", ".") else Path(".")
    return parent / "control_overrides.json"


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "on", "yes"):
            return True
        if text in ("0", "false", "off", "no"):
            return False
    raise ValueError("expected a boolean")


def parse_group_ids(value: Any) -> list[int]:
    if isinstance(value, (list, tuple, set)):
        raw = [str(item) for item in value]
    else:
        raw = str(value or "").split(",")
    result: set[int] = set()
    for part in raw:
        text = str(part).strip()
        if not text:
            continue
        if not text.isdigit():
            raise ValueError(f"invalid group id: {text}")
        result.add(int(text))
    return sorted(result)


def normalize_group_ids(value: Any) -> str:
    return ",".join(str(gid) for gid in parse_group_ids(value))


def parse_qq_ids(value: Any) -> list[int]:
    if isinstance(value, (list, tuple, set)):
        raw = [str(item) for item in value]
    else:
        text = str(value or "")
        for sep in ("，", ";", "；", "\n", "\r", "\t", " "):
            text = text.replace(sep, ",")
        raw = text.split(",")
    result: set[int] = set()
    for part in raw:
        item = str(part).strip()
        if not item:
            continue
        if not item.isdigit() or int(item) <= 0:
            raise ValueError(f"QQ号必须是正整数: {item}")
        result.add(int(item))
    return sorted(result)


def normalize_qq_ids(value: Any) -> str:
    return ",".join(str(qq) for qq in parse_qq_ids(value))


def parse_risk_rule_payload(risk_rule: Any) -> tuple[set[int], set[int], int, int]:
    """Validate one `risk_rule` object from the control API / App."""
    if not isinstance(risk_rule, dict):
        raise ValueError("risk_rule 必须是对象")
    try:
        whitelist = set(parse_group_ids(risk_rule.get("whitelist") or []))
        blacklist = set(parse_group_ids(risk_rule.get("blacklist") or []))
    except ValueError as exc:
        raise ValueError("白名单/黑名单群号必须是正整数") from exc
    if not whitelist and not blacklist:
        raise ValueError("至少选择一个白名单或黑名单群聊")
    raw_threshold = risk_rule.get("threshold")
    if isinstance(raw_threshold, bool):
        raise ValueError("阈值必须是 0-999 的整数")
    if isinstance(raw_threshold, int):
        threshold = raw_threshold
    elif isinstance(raw_threshold, str) and raw_threshold.strip().isdigit():
        threshold = int(raw_threshold.strip())
    else:
        raise ValueError("阈值必须是 0-999 的整数")
    if not 0 <= threshold <= 999:
        raise ValueError("阈值必须是 0-999 的整数")
    raw_level = risk_rule.get("min_qq_level", 0)
    if isinstance(raw_level, bool):
        raise ValueError("QQ等级下限必须是 0-999 的整数")
    if isinstance(raw_level, int):
        min_qq_level = raw_level
    elif isinstance(raw_level, str) and raw_level.strip().isdigit():
        min_qq_level = int(raw_level.strip())
    else:
        raise ValueError("QQ等级下限必须是 0-999 的整数")
    if not 0 <= min_qq_level <= 999:
        raise ValueError("QQ等级下限必须是 0-999 的整数")
    return whitelist, blacklist, threshold, min_qq_level


def apply_setting(settings: Any, key: str, value: Any) -> Any:
    """Validate and apply one allowed setting on the live settings object."""
    if key in BOOL_KEYS:
        coerced: Any = _coerce_bool(value)
    elif key in FLOAT_KEYS:
        if isinstance(value, bool):
            raise ValueError("expected a number")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("expected a number") from exc
        if not math.isfinite(number):
            raise ValueError("expected a finite number")
        low, high = FLOAT_KEYS[key]
        if number < low or number > high:
            raise ValueError(f"value must be between {low} and {high}")
        coerced = round(number, 4)
    elif key in INT_KEYS:
        if isinstance(value, bool):
            raise ValueError("expected an integer")
        if isinstance(value, int):
            number = value
        elif isinstance(value, str) and value.strip().lstrip("-").isdigit():
            number = int(value.strip())
        else:
            raise ValueError("expected an integer")
        low, high = INT_KEYS[key]
        if number < low or number > high:
            raise ValueError(f"value must be between {low} and {high}")
        coerced = number
    elif key in LIST_KEYS:
        coerced = normalize_group_ids(value)
    elif key == "manage_join_risk_rules":
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ValueError("expected a rule string")
        coerced = format_join_risk_rules(
            parse_join_risk_rules(value, strict=True)
        )
    elif key == "manage_join_special_whitelist":
        coerced = normalize_qq_ids(value)
    else:
        raise ValueError(f"unknown setting: {key}")
    setattr(settings, key, coerced)
    return coerced


def load_control_overrides(settings: Any) -> dict[str, Any]:
    path = overrides_path(settings)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("control overrides unreadable (%s): %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    applied: dict[str, Any] = {}
    for key, value in raw.items():
        try:
            applied[str(key)] = apply_setting(settings, str(key), value)
        except ValueError as exc:
            log.warning("ignoring control override %s=%r: %s", key, value, exc)
    if applied:
        log.info("applied control overrides: %s", sorted(applied))
    return applied


def save_control_overrides(settings: Any, updates: dict[str, Any]) -> None:
    if not updates:
        return
    path = overrides_path(settings)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = {str(k): v for k, v in loaded.items()}
        except (OSError, ValueError):
            existing = {}
    existing.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix="control_overrides.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(existing, handle, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def set_toggle(settings: Any, key: str, value: Any) -> Any:
    key = str(key or "")
    coerced = apply_setting(settings, key, value)
    save_control_overrides(settings, {key: coerced})
    return coerced


def update_group(
    settings: Any,
    group_id: Any,
    *,
    tier: Any = None,
    whitelisted: Any = None,
    proactive: Any = None,
    risk_rule: Any = _UNSET,
    memory_mode: Any = None,
) -> dict[str, Any]:
    try:
        gid = int(group_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("group_id must be an integer") from exc
    if gid <= 0:
        raise ValueError("group_id must be positive")
    updates: dict[str, Any] = {}

    if tier is not None:
        name = str(tier).strip().lower()
        if name not in ("normal", "strict", "silent", "dead"):
            raise ValueError("tier must be normal, strict, silent or dead")
        strict = set(parse_group_ids(settings.strict_group_ids))
        silent = set(parse_group_ids(settings.silent_group_ids))
        dead = set(parse_group_ids(settings.dead_group_ids))
        if name == "strict":
            strict.add(gid)
            silent.discard(gid)
            dead.discard(gid)
        elif name == "silent":
            silent.add(gid)
            strict.discard(gid)
            dead.discard(gid)
        elif name == "dead":
            dead.add(gid)
            strict.discard(gid)
            silent.discard(gid)
        else:
            strict.discard(gid)
            silent.discard(gid)
            dead.discard(gid)
        strict_text = ",".join(str(x) for x in sorted(strict))
        silent_text = ",".join(str(x) for x in sorted(silent))
        dead_text = ",".join(str(x) for x in sorted(dead))
        settings.strict_group_ids = strict_text
        settings.silent_group_ids = silent_text
        settings.dead_group_ids = dead_text
        updates["strict_group_ids"] = strict_text
        updates["silent_group_ids"] = silent_text
        updates["dead_group_ids"] = dead_text

    if whitelisted is not None:
        wanted = _coerce_bool(whitelisted)
        current = str(settings.group_whitelist or "").strip()
        if not current:
            if not wanted:
                raise ValueError("whitelist is empty (all groups allowed)")
        else:
            ids = set(parse_group_ids(current))
            if wanted:
                ids.add(gid)
            else:
                ids.discard(gid)
            text = ",".join(str(x) for x in sorted(ids))
            settings.group_whitelist = text
            updates["group_whitelist"] = text

    if proactive is not None:
        wanted = _coerce_bool(proactive)
        ids = set(parse_group_ids(settings.proactive_group_ids))
        if wanted:
            ids.add(gid)
        else:
            ids.discard(gid)
        text = ",".join(str(x) for x in sorted(ids))
        settings.proactive_group_ids = text
        updates["proactive_group_ids"] = text

    if risk_rule is not _UNSET:
        rules = parse_join_risk_rules(
            str(getattr(settings, "manage_join_risk_rules", "") or "")
        )
        if risk_rule is None:
            rules.pop(gid, None)
        else:
            rules[gid] = parse_risk_rule_payload(risk_rule)
        text = format_join_risk_rules(rules)
        settings.manage_join_risk_rules = text
        updates["manage_join_risk_rules"] = text

    if memory_mode is not None:
        mode = str(memory_mode).strip().lower()
        if mode not in ("inherit", "boost", "lurk"):
            raise ValueError("memory_mode must be inherit, boost or lurk")
        boost = set(parse_group_ids(getattr(settings, "memory_boost_group_ids", "")))
        lurk = set(parse_group_ids(getattr(settings, "memory_lurk_group_ids", "")))
        boost.discard(gid)
        lurk.discard(gid)
        if mode == "boost":
            boost.add(gid)
        elif mode == "lurk":
            lurk.add(gid)
        boost_text = ",".join(str(x) for x in sorted(boost))
        lurk_text = ",".join(str(x) for x in sorted(lurk))
        settings.memory_boost_group_ids = boost_text
        settings.memory_lurk_group_ids = lurk_text
        updates["memory_boost_group_ids"] = boost_text
        updates["memory_lurk_group_ids"] = lurk_text

    if not updates:
        raise ValueError("nothing to update")
    save_control_overrides(settings, updates)
    return updates


def _local_day(settings: Any) -> str:
    try:
        tz = ZoneInfo(str(getattr(settings, "group_timezone", "") or "Asia/Shanghai"))
    except Exception:  # noqa: BLE001 - invalid zone must not break status
        tz = ZoneInfo("Asia/Shanghai")
    return datetime.now(tz).strftime("%Y-%m-%d")


async def collect_status(
    *,
    bot: Any,
    settings: Any,
    client: Any,
    router: Any,
    store: Any,
    started_at: float,
) -> dict[str, Any]:
    stats = await store.stats()
    group_counts: dict[int, dict[str, int]] = {}
    if hasattr(store, "group_message_stats"):
        try:
            group_counts = await store.group_message_stats()
        except Exception:  # noqa: BLE001 - status must still answer
            group_counts = {}
    group_llm: dict[int, dict[str, int]] = {}
    if hasattr(store, "group_llm_usage"):
        try:
            group_llm = await store.group_llm_usage(_local_day(settings))
        except Exception:  # noqa: BLE001 - older DB or transient read error
            group_llm = {}
    private_chats: list[dict[str, Any]] = []
    if hasattr(store, "private_conversations"):
        try:
            private_chats = await store.private_conversations()
        except Exception:  # noqa: BLE001 - status must still answer
            private_chats = []

    live_groups: dict[int, dict[str, Any]] = {}
    if getattr(client, "connected", False):
        try:
            data = await asyncio.wait_for(
                client.call("get_group_list", {}, timeout=6), timeout=8
            )
            for item in data or []:
                if not isinstance(item, dict):
                    continue
                try:
                    gid = int(item.get("group_id") or 0)
                except (TypeError, ValueError):
                    continue
                if gid:
                    live_groups[gid] = {
                        "name": str(item.get("group_name") or ""),
                        "member_count": int(item.get("member_count") or 0),
                    }
        except Exception:  # noqa: BLE001 - LLBot may be busy/disconnected
            pass

    whitelist = settings.group_whitelist_set
    strict = settings.strict_group_set
    silent = settings.silent_group_set
    dead = settings.dead_group_set
    proactive = settings.proactive_group_set
    memory_boost = getattr(settings, "memory_boost_group_set", set())
    memory_lurk = getattr(settings, "memory_lurk_group_set", set())
    risk_rules = getattr(settings, "join_risk_rule_map", {}) or {}
    owners = sorted(settings.owner_set)
    for chat in private_chats:
        try:
            chat["is_owner"] = int(chat.get("user_id") or 0) in set(owners)
        except (TypeError, ValueError):
            chat["is_owner"] = False
    names = settings.group_name_map
    prob_map = settings.voice_prob_map
    rule_groups: set[int] = set(risk_rules)
    for white, black, _threshold, _min_level in risk_rules.values():
        rule_groups |= set(white) | set(black)
    all_ids = (
        set(group_counts)
        | set(live_groups)
        | set(group_llm)
        | whitelist
        | strict
        | silent
        | dead
        | proactive
        | rule_groups
    )
    groups: list[dict[str, Any]] = []
    for gid in all_ids:
        live = live_groups.get(gid) or {}
        counts = group_counts.get(gid) or {}
        usage = group_llm.get(gid) or {}
        prompt_today = int(usage.get("prompt_tokens_today") or 0)
        completion_today = int(usage.get("completion_tokens_today") or 0)
        prompt_total = int(usage.get("prompt_tokens_total") or 0)
        completion_total = int(usage.get("completion_tokens_total") or 0)
        if gid in dead:
            tier = "dead"
        elif gid in silent:
            tier = "silent"
        elif gid in strict:
            tier = "strict"
        else:
            tier = "normal"
        if gid in memory_lurk:
            memory_mode = "lurk"
        elif gid in memory_boost:
            memory_mode = "boost"
        else:
            memory_mode = "inherit"
        rule = risk_rules.get(gid)
        risk_rule = None
        if rule:
            white, black, threshold, min_qq_level = rule
            risk_rule = {
                "whitelist": sorted(int(x) for x in white),
                "blacklist": sorted(int(x) for x in black),
                "threshold": int(threshold),
                "min_qq_level": int(min_qq_level),
            }
        groups.append(
            {
                "group_id": gid,
                "name": names.get(gid) or live.get("name") or f"群{gid}",
                "joined": bool(gid in live_groups),
                "member_count": int(live.get("member_count") or 0),
                "messages": int(counts.get("messages") or 0),
                "last_ts": int(counts.get("last_ts") or 0),
                "llm_calls_today": int(usage.get("requests_today") or 0),
                "llm_failed_today": int(usage.get("failed_today") or 0),
                "llm_prompt_tokens_today": prompt_today,
                "llm_completion_tokens_today": completion_today,
                "llm_tokens_today": prompt_today + completion_today,
                "llm_calls_total": int(usage.get("requests_total") or 0),
                "llm_prompt_tokens_total": prompt_total,
                "llm_completion_tokens_total": completion_total,
                "llm_tokens_total": prompt_total + completion_total,
                "tier": tier,
                "memory_mode": memory_mode,
                "whitelisted": bool((not whitelist) or gid in whitelist),
                "proactive": gid in proactive,
                "voice_prob": float(prob_map.get(gid, settings.voice_reply_prob)),
                "risk_rule": risk_rule,
            }
        )
    groups.sort(key=lambda g: (not g["whitelisted"], g["name"], g["group_id"]))
    memory_v2 = {
        "pending_reviews": 0,
        "failed_reviews": 0,
        "threads_open": 0,
        "threads_total": 0,
        "active_memories": 0,
    }
    try:
        for key, sql in (
            ("pending_reviews", "SELECT COUNT(*) FROM memory_review_queue WHERE status='pending'"),
            ("failed_reviews", "SELECT COUNT(*) FROM memory_review_queue WHERE status='failed'"),
            ("threads_open", "SELECT COUNT(*) FROM memory_threads WHERE status IN ('open','stalled')"),
            ("threads_total", "SELECT COUNT(*) FROM memory_threads"),
            ("active_memories", "SELECT COUNT(*) FROM person_memories WHERE status='active'"),
        ):
            rows = await store.db.execute_fetchall(sql)
            memory_v2[key] = int(rows[0][0] or 0) if rows else 0
    except Exception:  # noqa: BLE001 - older DB without memory v2 tables
        pass

    llm_today = {
        "requests": sum(
            int(item.get("requests_today") or 0) for item in group_llm.values()
        ),
        "failed": sum(
            int(item.get("failed_today") or 0) for item in group_llm.values()
        ),
        "prompt_tokens": sum(
            int(item.get("prompt_tokens_today") or 0) for item in group_llm.values()
        ),
        "completion_tokens": sum(
            int(item.get("completion_tokens_today") or 0)
            for item in group_llm.values()
        ),
    }
    llm_today["tokens"] = llm_today["prompt_tokens"] + llm_today["completion_tokens"]

    return {
        "ok": True,
        "memory_v2": memory_v2,
        "server_time": int(time.time()),
        "uptime_seconds": max(0, int(time.time() - started_at)),
        "bot": {
            "connected": bool(getattr(client, "connected", False)),
            "self_id": int(getattr(client, "self_id", 0) or 0),
            "self_name": str(getattr(client, "self_name", "") or settings.bot_name),
            "ws_idle_seconds": float(getattr(client, "idle_seconds", 0.0) or 0.0),
        },
        "providers": router.status(),
        "llm": router.stats(),
        "llm_today": llm_today,
        "db": stats,
        "toggles": {
            "voice_enabled": bool(settings.voice_enabled),
            "voice_reply_prob": float(settings.voice_reply_prob),
            "sticker_enabled": bool(settings.sticker_enabled),
            "poke_enabled": bool(settings.poke_enabled),
            "active_poke_enabled": bool(settings.active_poke_enabled),
            "serious_mode_enabled": bool(settings.serious_mode_enabled),
            "games_enabled": bool(settings.games_enabled),
            "memory_enabled": bool(settings.memory_enabled),
            "memory_live_enabled": bool(settings.memory_live_enabled),
            "memory_recall_enabled": bool(settings.memory_recall_enabled),
            "private_chat_enabled": bool(settings.private_chat_enabled),
            "recall_forward_enabled": bool(settings.recall_forward_enabled),
            "manage_enabled": bool(settings.manage_enabled),
            "auto_leave_unlisted": bool(
                getattr(settings, "auto_leave_unlisted", True)
            ),
        },
        "groups": groups,
        "group_whitelist": sorted(int(gid) for gid in whitelist),
        "private_chats": private_chats,
        "owners": owners,
        "join_special_whitelist": sorted(
            getattr(settings, "join_special_whitelist_set", set())
        ),
        "join_protection": {
            "recent_days": int(getattr(settings, "manage_join_recent_days", 7) or 0),
            "recent_max_groups": int(
                getattr(settings, "manage_join_recent_max_groups", 2) or 0
            ),
        },
    }


async def run_private_action(
    store: Any,
    op: str,
    user_id: Any,
    *,
    reason: str = "",
    remark: str = "",
    nickname: str = "",
    mode: str = "",
) -> dict[str, Any]:
    """Allow / block / unblock / set reply mode for a private-chat peer."""
    try:
        uid = int(user_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("user_id must be an integer") from exc
    if uid <= 0:
        raise ValueError("user_id must be positive")
    action = str(op or "").strip().lower()
    if action == "allow":
        existing = None
        if hasattr(store, "private_contacts"):
            try:
                for item in await store.private_contacts(500):
                    if int(item.get("user_id") or 0) == uid:
                        existing = item
                        break
            except Exception:  # noqa: BLE001 - lookup is best effort
                existing = None
        await store.unblock_private(uid)
        if existing is None:
            await store.allow_private(
                uid,
                nickname=str(nickname or "")[:40],
                remark=str(remark or "App 手动允许")[:40],
                source="owner_app",
            )
        elif nickname or remark:
            await store.allow_private(
                uid,
                nickname=str(nickname or existing.get("nickname") or "")[:40],
                remark=str(remark or existing.get("remark") or "")[:40],
                source=str(existing.get("source") or "owner_app")[:30],
            )
    elif action == "block":
        await store.block_private(
            uid,
            nickname=str(nickname or "")[:40],
            reason=str(reason or "主人手动屏蔽")[:80],
            source="owner_app",
        )
    elif action == "unblock":
        await store.unblock_private(uid)
    elif action == "mode":
        chosen = str(mode or "").strip().lower()
        if chosen not in ("normal", "strict", "silent"):
            raise ValueError("mode must be normal, strict or silent")
        await store.set_private_mode(uid, chosen)
    else:
        raise ValueError("op must be allow, block, unblock or mode")
    result = {"ok": True, "op": action, "user_id": uid}
    if action == "mode":
        result["mode"] = str(mode or "").strip().lower()
    return result


async def collect_memory_overview(
    *, settings: Any, store: Any, bot: Any = None
) -> dict[str, Any]:
    data = await store.memory_overview_data()
    names = settings.group_name_map
    whitelist = settings.group_whitelist_set
    groups: list[dict[str, Any]] = []
    for raw in data.get("groups") or []:
        gid = int(raw.get("group_id") or 0)
        total = int(raw.get("total") or 0)
        pending = int(raw.get("pending") or 0)
        processed = max(0, total - pending)
        groups.append(
            {
                "group_id": gid,
                "name": names.get(gid) or f"群{gid}",
                "whitelisted": bool((not whitelist) or gid in whitelist),
                "total": total,
                "processed": processed,
                "pending": pending,
                "percent": round(processed / total * 100.0, 1) if total else 100.0,
                "last_ts": int(raw.get("last_ts") or 0),
            }
        )
    groups.sort(
        key=lambda g: (
            -int(g.get("pending") or 0),
            str(g.get("name") or ""),
            int(g.get("group_id") or 0),
        )
    )
    served_groups = [g for g in groups if g.get("whitelisted")]
    total_messages = sum(int(g.get("total") or 0) for g in served_groups)
    pending_messages = sum(int(g.get("pending") or 0) for g in served_groups)
    processed_messages = max(0, total_messages - pending_messages)
    percent = (
        round(processed_messages / total_messages * 100.0, 1)
        if total_messages
        else 100.0
    )
    last_job_at = 0
    last_job_date = ""
    last_result: dict[str, Any] = {}
    if hasattr(store, "meta_get"):
        try:
            last_job_at = int(await store.meta_get("last_memory_job_at") or 0)
        except (TypeError, ValueError):
            last_job_at = 0
        last_job_date = str(await store.meta_get("last_memory_job_date") or "")
        raw_result = str(await store.meta_get("last_memory_job_result") or "")
        if raw_result:
            try:
                parsed = json.loads(raw_result)
                if isinstance(parsed, dict):
                    last_result = parsed
            except ValueError:
                last_result = {}
    running = False
    live_tasks = 0
    if bot is not None:
        lock = getattr(bot, "_memory_job_lock", None)
        try:
            running = bool(lock is not None and lock.locked())
        except Exception:  # noqa: BLE001
            running = False
        realtime = getattr(bot, "memory_realtime", None)
        if realtime is not None:
            live_tasks = len(getattr(realtime, "_tasks", ()) or ())
        else:
            live_tasks = len(getattr(bot, "_background_tasks", ()) or ())
    return {
        "ok": True,
        "toggles": {
            "memory_enabled": bool(settings.memory_enabled),
            "memory_live_enabled": bool(settings.memory_live_enabled),
        },
        "schedule": {
            "hour": int(settings.memory_extract_hour),
            "minute": int(settings.memory_extract_minute),
        },
        "running": running,
        "live_tasks": live_tasks,
        "totals": {
            "messages": total_messages,
            "processed": processed_messages,
            "pending": pending_messages,
            "percent": percent,
        },
        "counts": {
            "profiles": int(data.get("profiles") or 0),
            "facts": int(data.get("facts") or 0),
            "episodes": int(data.get("episodes") or 0),
            "group_notes": int(data.get("group_notes") or 0),
            "private_messages": int(data.get("private_messages") or 0),
        },
        "last_job": {
            "date": last_job_date,
            "at": last_job_at,
            "result": last_result,
        },
        "last_profile_update_ts": int(data.get("last_profile_update_ts") or 0),
        "last_extracted_ts": int(data.get("last_extracted_ts") or 0),
        "last_message_ts": int(data.get("last_message_ts") or 0),
        "groups": groups,
    }


async def collect_memory_threads(
    store: Any,
    settings: Any,
    *,
    query: str = "",
    status: str = "",
    limit: int = 60,
) -> list[dict[str, Any]]:
    where: list[str] = []
    args: list[Any] = []
    chosen = str(status or "").strip().lower()
    if chosen in ("open", "done", "failed", "cancelled", "stalled"):
        where.append("t.status=?")
        args.append(chosen)
    text = str(query or "").strip()
    if text:
        where.append("(t.topic LIKE ? OR t.goal LIKE ?)")
        args += [f"%{text}%", f"%{text}%"]
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    try:
        rows = await store.db.execute_fetchall(
            f"""SELECT t.*, COALESCE(p.nickname,'') AS subject_name,
                       (SELECT COUNT(*) FROM thread_events e WHERE e.thread_id=t.id) AS event_count,
                       (SELECT description FROM thread_events e WHERE e.thread_id=t.id
                        ORDER BY occurred_at DESC, e.id DESC LIMIT 1) AS last_description
                FROM memory_threads t
                LEFT JOIN profiles p ON p.user_id=t.subject_qq
                {clause}
                ORDER BY t.last_event_at DESC, t.id DESC LIMIT ?""",
            [*args, max(1, min(200, int(limit)))],
        )
    except Exception:  # noqa: BLE001
        return []
    names = settings.group_name_map
    out: list[dict[str, Any]] = []
    for r in rows:
        gid = int(r["group_id"] or 0)
        out.append(
            {
                "id": int(r["id"]),
                "subject_qq": int(r["subject_qq"] or 0),
                "subject_name": str(r["subject_name"] or "") or f"QQ{r['subject_qq']}",
                "group_id": gid,
                "group_name": names.get(gid, f"群{gid}"),
                "topic": str(r["topic"] or ""),
                "goal": str(r["goal"] or ""),
                "status": str(r["status"] or "open"),
                "started_at": int(r["started_at"] or 0),
                "last_event_at": int(r["last_event_at"] or 0),
                "event_count": int(r["event_count"] or 0),
                "last_description": str(r["last_description"] or ""),
                "updated_at": int(r["updated_at"] or 0),
            }
        )
    return out


async def collect_memory_thread(
    store: Any, settings: Any, thread_id: int
) -> dict[str, Any] | None:
    try:
        rows = await store.db.execute_fetchall(
            """SELECT t.*, COALESCE(p.nickname,'') AS subject_name
               FROM memory_threads t LEFT JOIN profiles p ON p.user_id=t.subject_qq
               WHERE t.id=? LIMIT 1""",
            (int(thread_id),),
        )
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    r = rows[0]
    try:
        events = await store.db.execute_fetchall(
            """SELECT id,thread_id,scene_id,event_type,description,occurred_at,
                      previous_event_id,evidence_ids,created_at
               FROM thread_events WHERE thread_id=?
               ORDER BY occurred_at ASC, id ASC LIMIT 100""",
            (int(thread_id),),
        )
    except Exception:  # noqa: BLE001
        events = []
    gid = int(r["group_id"] or 0)
    events_out: list[dict[str, Any]] = []
    for e in events:
        try:
            evidence = json.loads(e["evidence_ids"] or "[]")
        except (TypeError, ValueError):
            evidence = []
        events_out.append(
            {
                "id": int(e["id"]),
                "scene_id": int(e["scene_id"] or 0),
                "event_type": str(e["event_type"] or "update"),
                "description": str(e["description"] or ""),
                "occurred_at": int(e["occurred_at"] or 0),
                "previous_event_id": int(e["previous_event_id"] or 0),
                "evidence": evidence if isinstance(evidence, list) else [],
            }
        )
    return {
        "id": int(r["id"]),
        "subject_qq": int(r["subject_qq"] or 0),
        "subject_name": str(r["subject_name"] or "") or f"QQ{r['subject_qq']}",
        "group_id": gid,
        "group_name": settings.group_name_map.get(gid, f"群{gid}"),
        "topic": str(r["topic"] or ""),
        "goal": str(r["goal"] or ""),
        "status": str(r["status"] or "open"),
        "scope": str(r["scope"] or "group"),
        "started_at": int(r["started_at"] or 0),
        "last_event_at": int(r["last_event_at"] or 0),
        "next_check_at": int(r["next_check_at"] or 0),
        "events": events_out,
    }


def _parse_json_list(raw: Any) -> list[Any]:
    try:
        value = json.loads(raw or "[]")
        return value if isinstance(value, list) else []
    except (TypeError, ValueError):
        return []


async def collect_memory_reviews(
    store: Any, settings: Any, *, limit: int = 50
) -> dict[str, Any]:
    limit = max(1, min(200, int(limit)))
    queue: list[dict[str, Any]] = []
    reviews: list[dict[str, Any]] = []
    try:
        qrows = await store.db.execute_fetchall(
            """SELECT q.*, COALESCE(p.nickname,'') AS subject_name
               FROM memory_review_queue q
               LEFT JOIN profiles p ON p.user_id=q.subject_qq
               ORDER BY CASE q.status WHEN 'pending' THEN 0 WHEN 'running' THEN 1
                                      WHEN 'failed' THEN 2 ELSE 3 END,
                        q.priority ASC, q.updated_at DESC LIMIT ?""",
            (limit,),
        )
        for r in qrows:
            gid = int(r["group_id"] or 0)
            queue.append(
                {
                    "id": int(r["id"]),
                    "subject_qq": int(r["subject_qq"] or 0),
                    "subject_name": str(r["subject_name"] or "") or f"QQ{r['subject_qq']}",
                    "group_id": gid,
                    "group_name": settings.group_name_map.get(gid, f"群{gid}" if gid else ""),
                    "thread_id": int(r["thread_id"] or 0),
                    "reason": str(r["reason"] or ""),
                    "priority": int(r["priority"] or 5),
                    "status": str(r["status"] or "pending"),
                    "attempts": int(r["attempts"] or 0) if "attempts" in r.keys() else 0,
                    "created_at": int(r["created_at"] or 0),
                    "updated_at": int(r["updated_at"] or 0),
                }
            )
    except Exception:  # noqa: BLE001
        queue = []
    try:
        vrows = await store.db.execute_fetchall(
            """SELECT v.*, COALESCE(p.nickname,'') AS subject_name
               FROM memory_reviews v LEFT JOIN profiles p ON p.user_id=v.subject_qq
               ORDER BY v.created_at DESC, v.id DESC LIMIT ?""",
            (limit,),
        )
        for r in vrows:
            try:
                patch = json.loads(r["patch"] or "{}")
            except (TypeError, ValueError):
                patch = {}
            reviews.append(
                {
                    "id": int(r["id"]),
                    "queue_id": int(r["queue_id"] or 0),
                    "subject_qq": int(r["subject_qq"] or 0),
                    "subject_name": str(r["subject_name"] or "") or f"QQ{r['subject_qq']}",
                    "decision": str(r["decision"] or ""),
                    "input_ids": _parse_json_list(r["input_ids"]),
                    "supporting_ids": _parse_json_list(r["supporting_ids"]),
                    "opposing_ids": _parse_json_list(r["opposing_ids"]),
                    "patch": patch if isinstance(patch, dict) else {},
                    "created_at": int(r["created_at"] or 0),
                }
            )
    except Exception:  # noqa: BLE001
        reviews = []
    return {"ok": True, "queue": queue, "reviews": reviews}
