from __future__ import annotations

import asyncio
import hmac
import logging
import os
import time
from typing import Any

from aiohttp import web

from .control import (
    collect_memory_overview,
    collect_memory_reviews,
    collect_memory_thread,
    collect_memory_threads,
    collect_status,
    parse_risk_rule_payload,
    run_private_action,
    set_toggle,
    update_group,
)
from .llm.base import ChatClient
from .llm.providers_store import providers_snapshot, save_providers
from .memory.db import Store
from .onebot import OneBotClient

log = logging.getLogger(__name__)


class HealthServer:
    def __init__(
        self,
        *,
        settings: Any,
        client: OneBotClient,
        router: ChatClient,
        store: Store,
        bot: Any = None,
    ):
        self.settings = settings
        self.client = client
        self.router = router
        self.store = store
        self.bot = bot
        self.started_at = time.time()
        self._runner: web.AppRunner | None = None

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/healthz", self._handle)
        app.router.add_get("/control/status", self._control_status)
        app.router.add_post("/control/toggle", self._control_toggle)
        app.router.add_post("/control/group", self._control_group)
        app.router.add_post("/control/join_risk_report", self._control_join_risk_report)
        app.router.add_post("/control/send", self._control_send)
        app.router.add_post("/control/messages", self._control_messages)
        app.router.add_post("/control/private/history", self._control_private_history)
        app.router.add_post("/control/private", self._control_private_action)
        app.router.add_post("/control/memory", self._control_memory)
        app.router.add_post("/control/extract", self._control_extract)
        app.router.add_post("/control/restart", self._control_restart)
        app.router.add_get("/control/providers", self._control_providers_get)
        app.router.add_post("/control/providers", self._control_providers_save)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(
            self._runner, self.settings.health_host, self.settings.health_port
        )
        await site.start()
        log.info(
            "health endpoint on http://%s:%s/healthz",
            self.settings.health_host,
            self.settings.health_port,
        )

    async def _handle(self, request: web.Request) -> web.Response:
        stats = await self.store.stats()
        return web.json_response(
            {
                "ok": self.client.connected,
                "self_id": self.client.self_id,
                "self_name": self.client.self_name,
                "ws_idle_seconds": self.client.idle_seconds,
                "providers": self.router.status(),
                "llm": self.router.stats(),
                "db": stats,
            }
        )

    # ---------- control API (localhost, X-Control-Token) ----------

    def _authorized(self, request: web.Request) -> bool:
        token = str(getattr(self.settings, "control_token", "") or "")
        if not token:
            return False
        given = str(request.headers.get("X-Control-Token") or "")
        return hmac.compare_digest(given, token)

    @staticmethod
    def _error(status: int, message: str) -> web.Response:
        return web.json_response({"ok": False, "error": message}, status=status)

    async def _json_body(self, request: web.Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid JSON body") from exc
        if not isinstance(body, dict):
            raise ValueError("JSON body must be an object")
        return body

    async def _control_status(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        status = await collect_status(
            bot=self.bot,
            settings=self.settings,
            client=self.client,
            router=self.router,
            store=self.store,
            started_at=self.started_at,
        )
        return web.json_response(status)

    def _schedule_whitelist_sweep(self) -> None:
        """Let the bot leave groups that a changed whitelist just excluded."""
        if self.bot is None:
            return
        sweep = getattr(self.bot, "schedule_auto_leave_sweep", None)
        if callable(sweep):
            try:
                sweep()
            except Exception:  # noqa: BLE001 - never fail the control call
                log.exception("scheduling whitelist sweep failed")

    async def _control_toggle(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
            key = str(body.get("key") or "")
            value = set_toggle(self.settings, key, body.get("value"))
        except ValueError as exc:
            return self._error(400, str(exc))
        if key in ("group_whitelist", "auto_leave_unlisted"):
            self._schedule_whitelist_sweep()
        log.info("control toggle %s=%r", key, value)
        return web.json_response({"ok": True, "key": key, "value": value})

    async def _control_group(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
            extra: dict[str, Any] = {}
            if "risk_rule" in body:
                extra["risk_rule"] = body.get("risk_rule")
            if body.get("memory_mode") is not None:
                extra["memory_mode"] = body.get("memory_mode")
            updates = update_group(
                self.settings,
                body.get("group_id"),
                tier=body.get("tier"),
                whitelisted=body.get("whitelisted"),
                proactive=body.get("proactive"),
                **extra,
            )
        except ValueError as exc:
            return self._error(400, str(exc))
        if "group_whitelist" in updates:
            self._schedule_whitelist_sweep()
        log.info("control group=%s updates=%s", body.get("group_id"), updates)
        return web.json_response({"ok": True, "updates": updates})

    async def _control_join_risk_report(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
        except ValueError as exc:
            return self._error(400, str(exc))
        try:
            group_id = int(body.get("group_id"))
        except (TypeError, ValueError):
            return self._error(400, "group_id 必须是数字")
        if group_id <= 0:
            return self._error(400, "group_id 必须是正整数")
        manager = getattr(self.bot, "manager", None)
        report = getattr(manager, "join_risk_report", None)
        if report is None:
            return self._error(503, "群管理不可用")
        rule = None
        if body.get("risk_rule") is not None:
            try:
                rule = parse_risk_rule_payload(body.get("risk_rule"))
            except ValueError as exc:
                return self._error(400, str(exc))
        try:
            data = await report(group_id, rule=rule)
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("join risk report failed group=%s", group_id)
            return self._error(502, f"统计失败：{str(exc)[:120]}")
        log.info(
            "control join risk report group=%s threshold=%s",
            group_id,
            (data.get("rule") or {}).get("threshold"),
        )
        return web.json_response(data)

    async def _control_send(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
        except ValueError as exc:
            return self._error(400, str(exc))
        text = str(body.get("text") or "").strip()
        if not text:
            return self._error(400, "消息不能为空")
        if len(text) > 2000:
            return self._error(400, "消息太长（最多 2000 字）")
        group_raw = body.get("group_id")
        user_raw = body.get("user_id")
        if group_raw is not None and str(group_raw).strip() != "":
            try:
                group_id = int(group_raw)
            except (TypeError, ValueError):
                return self._error(400, "group_id 必须是数字")
            if not self.client.connected:
                return self._error(503, "机器人还没有连上 OneBot")
            try:
                sent_id = await self.client.send_group_msg(group_id, text)
            except Exception as exc:  # noqa: BLE001
                return self._error(502, f"发送失败：{str(exc)[:180]}")
            try:
                await self.store.add_message(
                    message_id=sent_id,
                    group_id=group_id,
                    user_id=int(self.client.self_id or 0),
                    nickname=self.client.self_name or self.settings.bot_name,
                    content=text,
                    ts=int(time.time()),
                    is_bot=True,
                )
            except Exception:  # noqa: BLE001 - delivery already happened
                log.exception("store sent group message failed group=%s", group_id)
            log.info("control send group=%s message_id=%s", group_id, sent_id)
            return web.json_response(
                {"ok": True, "group_id": group_id, "message_id": sent_id}
            )
        if user_raw is not None and str(user_raw).strip() != "":
            try:
                user_id = int(user_raw)
            except (TypeError, ValueError):
                return self._error(400, "user_id 必须是数字")
            if not self.client.connected:
                return self._error(503, "机器人还没有连上 OneBot")
            try:
                sent_id = await self.client.send_private_text(user_id, text)
            except Exception as exc:  # noqa: BLE001
                return self._error(502, f"发送失败：{str(exc)[:180]}")
            try:
                await self.store.add_private_message(
                    user_id, True, text, int(time.time())
                )
            except Exception:  # noqa: BLE001 - delivery already happened
                log.exception("store sent private message failed user=%s", user_id)
            log.info("control send private user=%s message_id=%s", user_id, sent_id)
            return web.json_response(
                {"ok": True, "user_id": user_id, "message_id": sent_id}
            )
        return self._error(400, "缺少 group_id 或 user_id")

    async def _control_messages(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
        except ValueError as exc:
            return self._error(400, str(exc))
        group_raw = body.get("group_id")
        group_id: int | None = None
        if group_raw is not None and str(group_raw).strip() != "":
            try:
                group_id = int(group_raw)
            except (TypeError, ValueError):
                return self._error(400, "group_id 必须是数字")
        try:
            limit = int(body.get("limit") or 80)
        except (TypeError, ValueError):
            limit = 80
        rows = await self.store.group_messages(group_id, limit)
        names = self.settings.group_name_map
        for row in rows:
            gid = int(row.get("group_id") or 0)
            row["group_name"] = names.get(gid, f"群{gid}")
            row["is_bot"] = bool(row.get("is_bot"))
        return web.json_response(
            {
                "ok": True,
                "group_id": group_id,
                "messages": rows,
                "server_time": int(time.time()),
            }
        )

    async def _control_private_history(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
            user_id = int(body.get("user_id"))
        except Exception:  # noqa: BLE001 - malformed JSON or missing id
            return self._error(400, "user_id 必须是数字")
        try:
            limit = int(body.get("limit") or 100)
        except (TypeError, ValueError):
            limit = 100
        rows = await self.store.private_conversation_messages(user_id, limit)
        for row in rows:
            row["is_bot"] = bool(row.get("is_bot"))
        return web.json_response(
            {"ok": True, "user_id": user_id, "messages": rows}
        )

    async def _control_private_action(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
            op = str(body.get("op") or "").strip().lower()
            try:
                uid = int(body.get("user_id"))
            except (TypeError, ValueError):
                uid = 0
            if op == "block" and uid in self.settings.owner_set:
                return self._error(400, "主人不能被拉黑")
            result = await run_private_action(
                self.store,
                op,
                body.get("user_id"),
                reason=str(body.get("reason") or ""),
                remark=str(body.get("remark") or ""),
                nickname=str(body.get("nickname") or ""),
                mode=str(body.get("mode") or ""),
            )
        except ValueError as exc:
            return self._error(400, str(exc))
        log.info(
            "control private op=%s user=%s",
            result.get("op"),
            result.get("user_id"),
        )
        return web.json_response(result)

    async def _control_memory(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
        except ValueError as exc:
            return self._error(400, str(exc))
        section = str(body.get("section") or "overview").strip().lower()
        if section == "overview":
            data = await collect_memory_overview(
                settings=self.settings, store=self.store, bot=self.bot
            )
            return web.json_response(data)
        if section == "profiles":
            try:
                limit = int(body.get("limit") or 80)
            except (TypeError, ValueError):
                limit = 80
            profiles = await self.store.memory_profile_list(
                str(body.get("q") or ""), limit
            )
            owners = self.settings.owner_set
            for item in profiles:
                item["is_owner"] = int(item.get("user_id") or 0) in owners
            return web.json_response({"ok": True, "profiles": profiles})
        if section == "profile":
            try:
                user_id = int(body.get("user_id"))
            except (TypeError, ValueError):
                return self._error(400, "user_id 必须是数字")
            profile = await self.store.memory_profile_detail(user_id)
            if profile is None:
                return self._error(404, "没有找到这个人的档案")
            names = self.settings.group_name_map
            profile["group_names"] = [
                names.get(int(gid), f"群{gid}") for gid in profile.get("group_ids") or []
            ]
            profile["is_owner"] = int(profile.get("user_id") or 0) in self.settings.owner_set
            return web.json_response({"ok": True, "profile": profile})
        if section == "notes":
            try:
                limit = int(body.get("limit") or 60)
            except (TypeError, ValueError):
                limit = 60
            notes = await self.store.memory_notes(limit)
            names = self.settings.group_name_map
            for row in notes:
                gid = int(row.get("group_id") or 0)
                row["group_name"] = names.get(gid, f"群{gid}")
            return web.json_response({"ok": True, "notes": notes})
        if section == "episodes":
            try:
                limit = int(body.get("limit") or 60)
            except (TypeError, ValueError):
                limit = 60
            episodes = await self.store.memory_episodes(limit)
            names = self.settings.group_name_map
            owners = self.settings.owner_set
            for row in episodes:
                gid = int(row.get("group_id") or 0)
                row["group_name"] = names.get(gid, f"群{gid}")
                row["is_owner"] = int(row.get("user_id") or 0) in owners
            return web.json_response({"ok": True, "episodes": episodes})
        if section == "threads":
            try:
                limit = int(body.get("limit") or 60)
            except (TypeError, ValueError):
                limit = 60
            threads = await collect_memory_threads(
                self.store,
                self.settings,
                query=str(body.get("q") or ""),
                status=str(body.get("status") or ""),
                limit=limit,
            )
            return web.json_response({"ok": True, "threads": threads})
        if section == "thread":
            try:
                thread_id = int(body.get("thread_id"))
            except (TypeError, ValueError):
                return self._error(400, "thread_id 必须是数字")
            thread = await collect_memory_thread(self.store, self.settings, thread_id)
            if thread is None:
                return self._error(404, "没有找到这条事件主线")
            return web.json_response({"ok": True, "thread": thread})
        if section == "reviews":
            try:
                limit = int(body.get("limit") or 50)
            except (TypeError, ValueError):
                limit = 50
            data = await collect_memory_reviews(self.store, self.settings, limit=limit)
            return web.json_response(data)
        return self._error(400, "unknown memory section")

    async def _control_extract(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        if self.bot is None or not hasattr(self.bot, "_run_memory_job"):
            return self._error(503, "记忆任务不可用")
        if self.bot._memory_job_lock.locked():
            return web.json_response({"ok": True, "running": True, "already": True})
        asyncio.create_task(self.bot._run_memory_job())
        log.info("control memory extract started")
        return web.json_response({"ok": True, "running": True})

    async def _control_providers_get(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            snapshot = providers_snapshot(self.settings)
        except Exception as exc:  # noqa: BLE001
            return self._error(500, str(exc))
        return web.json_response(
            {
                "ok": True,
                "chat": snapshot["chat"],
                "extract": snapshot["extract"],
                "review": snapshot["review"],
                "providers": snapshot["providers"],
                "overridden": snapshot["overridden"],
                "secrets_saved": snapshot["secrets_saved"],
            }
        )

    async def _control_providers_save(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        try:
            body = await self._json_body(request)
            snapshot = save_providers(self.settings, body)
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            log.exception("save providers failed")
            return self._error(500, str(exc))
        log.info(
            "control providers saved routes chat=%s extract=%s review=%s",
            snapshot["chat"],
            snapshot["extract"],
            snapshot["review"],
        )
        return web.json_response(
            {
                "ok": True,
                "chat": snapshot["chat"],
                "extract": snapshot["extract"],
                "review": snapshot["review"],
                "providers": snapshot["providers"],
                "overridden": snapshot["overridden"],
                "secrets_saved": snapshot["secrets_saved"],
                "restart_required": True,
            }
        )

    async def _control_restart(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._error(403, "forbidden")
        loop = asyncio.get_running_loop()
        # PID 1 in a container ignores a default SIGTERM; exit directly so
        # A supervisor or restart policy brings the bot back.
        loop.call_later(0.5, os._exit, 0)
        log.info("control restart requested")
        return web.json_response({"ok": True, "restarting": True})

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
