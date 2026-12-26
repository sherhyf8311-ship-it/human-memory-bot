from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import aiohttp

from .memory.db import Store

log = logging.getLogger(__name__)


class OneBotError(Exception):
    """OneBot action failed or connection is unavailable."""


class OneBotNotConnected(OneBotError):
    pass


# Segments we do not read directly but still want in the transcript.
SEGMENT_PLACEHOLDERS = {
    "record": "[语音]",
    "video": "[视频]",
    "file": "[文件]",
    "json": "[卡片]",
    "xml": "[卡片]",
    "forward": "[聊天记录]",
    "node": "[聊天记录]",
    "dice": "[骰子]",
    "rps": "[猜拳]",
    "poke": "[戳一戳]",
    "shake": "[窗口抖动]",
    "contact": "[名片]",
    "music": "[音乐]",
    "markdown": "[消息]",
    "keyboard": "[按钮]",
    "flash_file": "[闪传文件]",
}


@dataclass
class IncomingMessage:
    db_id: int | None
    message_id: int | None
    group_id: int
    user_id: int
    nickname: str
    text: str
    ts: int
    is_at_bot: bool
    is_reply_to_bot: bool
    is_bot: bool
    raw: dict[str, Any]
    images: list[str] = field(default_factory=list)
    reply_id: int | None = None
    # The two names behind one QQ number: the group card (what the group
    # shows) and the account's own nickname. `nickname` above is the display
    # name (card when present).
    card: str = ""
    qq_nickname: str = ""
    # The sender's role in this group: owner / admin / member.
    role: str = ""


@dataclass
class JoinRequest:
    """Someone asking to join a group (OneBot 11 request / group / add).

    invitor_id is set when a member pulled them in instead of them asking by
    themselves. doubt means QQ's own list of risky requests. seq is QQ's
    number for the request: the same in the event and in QQ's list.
    """

    group_id: int
    user_id: int
    flag: str
    comment: str
    ts: int
    raw: dict[str, Any]
    invitor_id: int = 0
    doubt: bool = False
    nickname: str = ""

    @property
    def seq(self) -> int:
        return join_request_seq(self.flag)


def join_request_seq(flag: str) -> int:
    """The request's number inside a join-request flag. LLBot's flag is
    "<group>|<seq>|<type>|<doubt>"; a bare number is the seq itself."""
    text = str(flag or "")
    part = text.split("|")[1] if "|" in text else text
    try:
        return int(part)
    except (TypeError, ValueError):
        return 0


@dataclass
class FriendRequest:
    user_id: int
    flag: str
    comment: str
    via: str
    ts: int
    raw: dict[str, Any]


@dataclass
class PokeEvent:
    group_id: int
    user_id: int
    target_id: int
    ts: int
    raw: dict[str, Any]


class OneBotClient:
    """OneBot 11 forward-WebSocket client with automatic reconnect."""

    def __init__(
        self,
        url: str,
        token: str,
        on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ):
        self.url = url
        self.token = token
        self.on_event = on_event
        self.self_id = 0
        self.self_name = ""

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._last_ws_activity = 0.0

    @property
    def connected(self) -> bool:
        return self._ws is not None and not self._ws.closed

    @property
    def idle_seconds(self) -> float:
        """Seconds since the last frame arrived (LLBot heartbeats every ~30 s)."""
        if not self._last_ws_activity:
            return 0.0
        return round(time.monotonic() - self._last_ws_activity, 1)

    async def run(self) -> None:
        backoff = 1.0
        while not self._closed:
            try:
                headers = {}
                if self.token:
                    headers["Authorization"] = f"Bearer {self.token}"
                timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.ws_connect(
                        self.url,
                        headers=headers,
                        heartbeat=30,
                        max_msg_size=4 * 1024 * 1024,
                    ) as ws:
                        self._ws = ws
                        self._last_ws_activity = time.monotonic()
                        backoff = 1.0
                        log.info("connected to OneBot at %s", self.url)
                        # The reader loop must run while get_login_info waits
                        # for its response, otherwise call() deadlocks.
                        login_task = asyncio.create_task(self._after_connect())
                        watchdog = asyncio.create_task(self._watchdog(ws))
                        try:
                            async for msg in ws:
                                self._last_ws_activity = time.monotonic()
                                if msg.type == aiohttp.WSMsgType.TEXT:
                                    self._handle_raw(msg.data)
                                elif msg.type in (
                                    aiohttp.WSMsgType.CLOSED,
                                    aiohttp.WSMsgType.ERROR,
                                ):
                                    break
                        finally:
                            watchdog.cancel()
                            login_task.cancel()
                            await asyncio.gather(
                                watchdog, login_task, return_exceptions=True
                            )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reconnect loop
                log.warning("OneBot connection error: %s", exc)
            finally:
                self._ws = None
                self._fail_pending(OneBotNotConnected("disconnected"))
            if not self._closed:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _watchdog(
        self,
        ws: aiohttp.ClientWebSocketResponse,
        *,
        idle_limit: float = 90.0,
        interval: float = 15.0,
    ) -> None:
        """Close a half-dead socket so the reconnect loop can take over.

        A TCP connection can die without either side noticing: no FIN arrives,
        so the reader simply never yields again. LLBot still logs the events it
        "reports", while the bot never sees them. LLBot sends meta events every
        ~30 s, so a minute of silence means the socket is gone.
        """
        try:
            while True:
                await asyncio.sleep(interval)
                idle = time.monotonic() - self._last_ws_activity
                if idle > idle_limit:
                    log.warning("OneBot socket idle for %.0fs, reconnecting", idle)
                    await ws.close()
                    return
        except asyncio.CancelledError:
            return

    async def close(self) -> None:
        self._closed = True
        ws = self._ws
        self._ws = None
        if ws is not None and not ws.closed:
            await ws.close()
        self._fail_pending(OneBotNotConnected("closed"))

    async def _after_connect(self) -> None:
        try:
            info = await self.call("get_login_info", {}, timeout=10)
            if isinstance(info, dict):
                self.self_id = int(info.get("user_id") or self.self_id)
                self.self_name = str(info.get("nickname") or self.self_name)
                log.info("OneBot account: %s (%s)", self.self_name, self.self_id)
        except Exception as exc:  # noqa: BLE001 - keep connection alive
            log.warning("get_login_info failed: %s", exc)

    def _handle_raw(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            log.warning("received invalid OneBot JSON")
            return
        if not isinstance(data, dict):
            return

        if "echo" in data:
            future = self._pending.pop(str(data["echo"]), None)
            if future is not None and not future.done():
                future.set_result(data)
            return

        if "post_type" in data:
            asyncio.create_task(self._dispatch(data))

    async def _dispatch(self, data: dict[str, Any]) -> None:
        if self.on_event is None:
            return
        try:
            await self.on_event(data)
        except Exception:  # noqa: BLE001 - never kill the reader loop
            log.exception("event handler failed")

    async def call(
        self,
        action: str,
        params: dict[str, Any],
        *,
        timeout: float = 10.0,
    ) -> Any:
        ws = self._ws
        if ws is None or ws.closed:
            raise OneBotNotConnected("not connected")

        echo = f"{action}-{time.time_ns()}"
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending[echo] = future
        try:
            async with self._send_lock:
                await ws.send_json({"action": action, "params": params, "echo": echo})
            response = await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._pending.pop(echo, None)

        status = response.get("status")
        retcode = response.get("retcode", 0)
        if status == "failed" or (retcode not in (0, "0") and status != "async"):
            raise OneBotError(f"{action} failed: {response}")
        if action.startswith(("set_group_", "_send_group_", "_delete_group_")) and (
            status != "ok" or response.get("retcode") not in (0, "0")
        ):
            raise OneBotNotConnected("management outcome not confirmed")
        return response.get("data")

    async def get_msg(self, message_id: int) -> Any:
        return await self.call("get_msg", {"message_id": message_id}, timeout=10)

    async def get_forward_msg(self, forward_id: str | int) -> Any:
        """Expand a merged-forward (聊天记录) pseudo-message into its nodes.

        LLBot expects message_id = the forward segment's id; the result's
        "messages" list holds each node as a mini message.
        """
        return await self.call(
            "get_forward_msg",
            {"message_id": forward_id},
            timeout=15.0,
        )

    async def send_group_msg(
        self,
        group_id: int,
        text: str,
        *,
        reply_to: int | None = None,
    ) -> int | None:
        return await self.send_group_segments(
            group_id,
            [{"type": "text", "data": {"text": text}}],
            reply_to=reply_to,
        )

    async def send_group_segments(
        self,
        group_id: int,
        segments: list[dict[str, Any]],
        *,
        reply_to: int | None = None,
    ) -> int | None:
        """Send an already-built segment list (text, images, ...) in order.

        The generous timeout covers image uploads: LLBot uploads the picture
        before it answers the action.
        """
        message: list[dict[str, Any]] = []
        if reply_to is not None:
            message.append({"type": "reply", "data": {"id": str(reply_to)}})
        message.extend(segments)
        data = await self.call(
            "send_group_msg",
            {"group_id": group_id, "message": message},
            timeout=45,
        )
        if isinstance(data, dict):
            try:
                return int(data.get("message_id"))
            except (TypeError, ValueError):
                return None
        return None

    async def send_private_segments(
        self, user_id: int, segments: list[dict[str, Any]]
    ) -> int | None:
        data = await self.call(
            "send_private_msg",
            {"user_id": int(user_id), "message": segments},
            timeout=45,
        )
        if isinstance(data, dict):
            try:
                return int(data.get("message_id"))
            except (TypeError, ValueError):
                return None
        return None

    async def send_private_text(self, user_id: int, text: str) -> int | None:
        return await self.send_private_segments(
            user_id, [{"type": "text", "data": {"text": text}}]
        )

    async def set_friend_add_request(
        self, flag: str, approve: bool, remark: str = ""
    ) -> str | None:
        """Accept or refuse a friend request. Returns an error text or None."""
        try:
            await self.call(
                "set_friend_add_request",
                {
                    "flag": str(flag),
                    "approve": bool(approve),
                    "remark": str(remark)[:40],
                },
                timeout=15,
            )
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("set_friend_add_request failed: %s", str(exc)[:200])
            return str(exc)[:200]

    async def friend_list(self) -> list[dict[str, Any]] | None:
        try:
            data = await self.call("get_friend_list", {}, timeout=15)
        except Exception as exc:  # noqa: BLE001
            log.warning("get_friend_list failed: %s", str(exc)[:200])
            return None
        return data if isinstance(data, list) else None

    async def delete_friend(self, user_id: int) -> str | None:
        """Delete a QQ friend (LLBot's go-cqhttp `delete_friend`).
        Returns an error text or None."""
        try:
            await self.call("delete_friend", {"user_id": int(user_id)}, timeout=15)
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("delete_friend failed: %s", str(exc)[:200])
            return str(exc)[:200]

    async def group_poke(self, group_id: int, user_id: int) -> bool:
        """Poke a group member herself (LLBot's `group_poke` extension)."""
        try:
            await self.call(
                "group_poke",
                {"group_id": group_id, "user_id": user_id},
                timeout=10,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - a failed poke is harmless
            log.warning("group_poke failed: %s", str(exc)[:200])
            return False

    async def group_manage(self, action: str, params: dict[str, Any]) -> str | None:
        """Run one group-management action (set_group_ban, set_group_kick,
        set_group_admin, set_group_card, set_group_name, set_group_whole_ban,
        _send_group_notice, _delete_group_notice).
        Returns an error text, or None when it went through."""
        try:
            await self.call(action, params, timeout=15)
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("%s failed: %s", action, type(exc).__name__)
            return str(exc)[:200] or type(exc).__name__

    async def leave_group(self, group_id: int) -> str | None:
        """Leave one group at the bot's own will (never dismiss it).
        Returns an error text, or None when it went through."""
        try:
            await self.call(
                "set_group_leave",
                {"group_id": int(group_id), "is_dismiss": False},
                timeout=15,
            )
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "set_group_leave failed group=%s: %s", group_id, str(exc)[:200]
            )
            return str(exc)[:200] or type(exc).__name__

    async def group_member_list(self, group_id: int) -> list[dict[str, Any]] | None:
        """The group's current members as LLBot reports them, or None."""
        try:
            data = await self.call(
                "get_group_member_list",
                {"group_id": group_id, "no_cache": True},
                timeout=15,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("get_group_member_list failed: %s", str(exc)[:200])
            return None
        return data if isinstance(data, list) else None

    async def group_member_info(
        self, group_id: int, user_id: int
    ) -> dict[str, Any] | None:
        """One member as QQ reports them, or None when not in the group / unknown."""
        try:
            data = await self.call(
                "get_group_member_info",
                {
                    "group_id": int(group_id),
                    "user_id": int(user_id),
                    "no_cache": True,
                },
                timeout=10,
            )
        except Exception as exc:  # noqa: BLE001 - non-members answer with an error
            log.info(
                "get_group_member_info group=%s user=%s: %s",
                group_id,
                user_id,
                str(exc)[:120],
            )
            return None
        return data if isinstance(data, dict) else None

    async def stranger_info(self, user_id: int) -> dict[str, Any] | None:
        """QQ account info for someone who is not necessarily in the group."""
        try:
            data = await self.call(
                "get_stranger_info",
                {"user_id": int(user_id), "no_cache": True},
                timeout=10,
            )
        except Exception as exc:  # noqa: BLE001 - level lookup is best effort
            log.info(
                "get_stranger_info user=%s: %s", user_id, str(exc)[:120]
            )
            return None
        return data if isinstance(data, dict) else None

    async def user_level(self, user_id: int) -> int | None:
        """QQ account level (QQ等级), or None when QQ did not tell us."""
        info = await self.stranger_info(user_id)
        if not info:
            return None
        for key in ("level", "qq_level"):
            raw = info.get(key)
            if raw is None:
                continue
            text = str(raw).strip()
            if text.isdigit():
                return int(text)
        return None

    async def group_add_request(
        self, flag: str, approve: bool, reason: str = ""
    ) -> str | None:
        """Let someone into a group, or turn them down. Returns an error
        text, or None when QQ accepted the decision."""
        return await self.group_manage(
            "set_group_add_request",
            {
                "flag": str(flag),
                "sub_type": "add",
                "approve": bool(approve),
                "reason": str(reason or "")[:60],
            },
        )

    async def pending_join_requests(self) -> list[dict[str, Any]] | None:
        """Join requests still waiting, every group, as LLBot lists them (seq
        is what set_group_add_request takes as flag), or None when QQ did
        not answer. The list does not say which requests QQ finds risky."""
        try:
            data = await self.call("get_group_system_msg", {}, timeout=15)
        except Exception as exc:  # noqa: BLE001
            log.warning("get_group_system_msg failed: %s", str(exc)[:200])
            return None
        if not isinstance(data, dict):
            return None
        waiting: list[dict[str, Any]] = []
        for item in data.get("join_requests") or []:
            if not isinstance(item, dict) or item.get("checked"):
                continue
            try:
                seq = int(item.get("request_id") or 0)
                user_id = int(item.get("requester_uin") or 0)
                group_id = int(item.get("group_id") or 0)
            except (TypeError, ValueError):
                continue
            waiting.append(
                {
                    "group_id": group_id,
                    "seq": seq,
                    "user_id": user_id,
                    "nickname": str(item.get("requester_nick") or ""),
                    "comment": str(item.get("message") or ""),
                }
            )
        return waiting

    async def group_notice_list(self, group_id: int) -> list[dict[str, Any]] | None:
        """The group's announcements as LLBot reports them (notice_id,
        sender_id, publish_time, message, settings), or None."""
        try:
            data = await self.call(
                "_get_group_notice", {"group_id": group_id}, timeout=15
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("_get_group_notice failed: %s", str(exc)[:200])
            return None
        return data if isinstance(data, list) else None

    def _fail_pending(self, exc: Exception) -> None:
        for future in self._pending.values():
            if not future.done():
                future.set_exception(exc)
        self._pending.clear()


def parse_join_request(event: dict[str, Any]) -> JoinRequest | None:
    """Parse OneBot 11 join requests (request / group / add).

    "invite" is someone inviting the bot into a group — reported, but not a
    request for her to decide; friend requests are never auto-handled.
    """
    if event.get("post_type") != "request":
        return None
    if event.get("request_type") != "group" or event.get("sub_type") != "add":
        return None
    try:
        group_id = int(event.get("group_id") or 0)
        user_id = int(event.get("user_id") or 0)
    except (TypeError, ValueError):
        return None
    flag = str(event.get("flag") or "")
    seq = join_request_seq(flag)
    if not group_id or not user_id or not seq:
        return None
    try:
        ts = int(event.get("time") or 0)
        invitor_id = int(event.get("invitor_id") or 0)
    except (TypeError, ValueError):
        ts, invitor_id = 0, 0
    parts = flag.split("|")
    return JoinRequest(
        group_id=group_id,
        user_id=user_id,
        flag=flag,
        comment=str(event.get("comment") or "").strip()[:200],
        ts=ts,
        raw=event,
        invitor_id=invitor_id if invitor_id != user_id else 0,
        doubt=len(parts) > 3 and parts[3].strip() == "1",
    )


def parse_friend_request(event: dict[str, Any]) -> FriendRequest | None:
    """OneBot 11 friend requests: request / friend."""
    if event.get("post_type") != "request":
        return None
    if event.get("request_type") != "friend":
        return None
    try:
        user_id = int(event.get("user_id") or 0)
        ts = int(event.get("time") or 0)
    except (TypeError, ValueError):
        return None
    flag = str(event.get("flag") or "")
    if not user_id or not flag:
        return None
    return FriendRequest(
        user_id=user_id,
        flag=flag,
        comment=str(event.get("comment") or "").strip()[:200],
        via=str(event.get("via") or "")[:40],
        ts=ts,
        raw=event,
    )


def parse_private_message(event: dict[str, Any]) -> dict[str, Any] | None:
    """A private message as plain data: sender, nickname, text, time."""
    if event.get("post_type") not in ("message", "message_sent"):
        return None
    if event.get("message_type") != "private":
        return None
    try:
        user_id = int(event.get("user_id") or 0)
        ts = int(event.get("time") or 0)
    except (TypeError, ValueError):
        return None
    if not user_id:
        return None
    sender = event.get("sender") or {}
    nickname = str(sender.get("nickname") or sender.get("card") or str(user_id))[:40]
    segments = event.get("message")
    parts: list[str] = []
    if isinstance(segments, str):
        parts.append(segments)
    elif isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            kind = segment.get("type")
            data = segment.get("data") or {}
            if kind == "text":
                parts.append(str(data.get("text") or ""))
            elif kind == "image":
                parts.append("[图片]")
            elif kind == "mface":
                parts.append("[表情包]")
            elif kind == "face":
                parts.append("[表情]")
            elif kind == "record":
                parts.append("[语音]")
    return {
        "user_id": user_id,
        "nickname": nickname,
        "text": "".join(parts).strip()[:500],
        "ts": ts or int(time.time()),
        "is_bot": event.get("post_type") == "message_sent",
    }


def parse_poke_event(event: dict[str, Any]) -> PokeEvent | None:
    """Parse OneBot 11 poke notices (notify/poke or poke)."""
    if event.get("post_type") != "notice":
        return None
    notice_type = event.get("notice_type")
    sub_type = event.get("sub_type")
    if not ((notice_type == "notify" and sub_type == "poke") or notice_type == "poke"):
        return None

    try:
        group_id = int(event.get("group_id") or 0)
        user_id = int(event.get("user_id") or 0)
        target_id = int(event.get("target_id"))
    except (TypeError, ValueError):
        return None
    if not group_id or not user_id:
        return None

    try:
        ts = int(event.get("time") or time.time())
    except (TypeError, ValueError):
        ts = int(time.time())

    return PokeEvent(
        group_id=group_id,
        user_id=user_id,
        target_id=target_id,
        ts=ts,
        raw=event,
    )


def image_urls_from_segments(segments: Any, limit: int = 3) -> list[str]:
    """HTTP URLs of the image and sticker segments, in order."""
    urls: list[str] = []
    if not isinstance(segments, list):
        return urls
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        if segment.get("type") not in ("image", "mface"):
            continue
        data = segment.get("data") or {}
        for candidate in (data.get("url"), data.get("file")):
            if isinstance(candidate, str):
                cleaned = html.unescape(candidate.strip())
                if cleaned.startswith(("http://", "https://")):
                    if cleaned not in urls:
                        urls.append(cleaned)
                    break
        if len(urls) >= limit:
            break
    return urls


def image_items_from_segments(
    segments: Any, limit: int = 9
) -> list[dict[str, str]]:
    """Image/sticker segments as {url, file, subType} items, in order.

    Keeps both the HTTP URL and the local file name: the URL can expire (or be
    missing), while LLBot's get_image can refresh a URL from the file name as
    long as the message is still in its cache.
    """
    items: list[dict[str, str]] = []
    if not isinstance(segments, list):
        return items
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        if segment.get("type") not in ("image", "mface"):
            continue
        data = segment.get("data") or {}
        raw_url = data.get("url")
        url = html.unescape(raw_url.strip()) if isinstance(raw_url, str) else ""
        if not url.startswith(("http://", "https://")):
            url = ""
        raw_file = data.get("file")
        file_name = raw_file.strip() if isinstance(raw_file, str) else ""
        if not url and file_name.startswith(("http://", "https://")):
            url = html.unescape(file_name)
        if not url and not file_name:
            continue
        items.append(
            {
                "url": url,
                "file": file_name,
                "subType": str(data.get("subType") or "0"),
            }
        )
        if len(items) >= limit:
            break
    return items


def message_text_from_segments(segments: Any) -> str:
    """Readable text of a message as the transcript writes it.

    Used by the recall watcher to keep a short-lived copy of every incoming
    message (text plus placeholders for non-text parts), so a recall notice
    can forward the original content to the owner.
    """
    if isinstance(segments, str):
        raw = html.unescape(segments)
        raw = re.sub(r"\[CQ:mface[^\]]*\]", "[表情包]", raw)
        raw = re.sub(r"\[CQ:image[^\]]*\]", "[图片]", raw)
        raw = re.sub(r"\[CQ:face[^\]]*\]", "[表情]", raw)
        raw = re.sub(r"\[CQ:record[^\]]*\]", "[语音]", raw)
        raw = re.sub(r"\[CQ:video[^\]]*\]", "[视频]", raw)
        raw = re.sub(r"\[CQ:[^\]]+\]", "", raw)
        return raw.strip()
    if not isinstance(segments, list):
        return ""
    parts: list[str] = []
    for segment in segments:
        if not isinstance(segment, dict):
            continue
        seg_type = segment.get("type")
        data = segment.get("data") or {}
        if seg_type == "text":
            parts.append(str(data.get("text") or ""))
        elif seg_type == "at":
            qq = str(data.get("qq") or "")
            name = str(data.get("name") or "").strip()
            if qq or name:
                parts.append(f"@{name or qq}")
        elif seg_type == "reply":
            continue
        elif seg_type == "image":
            if str(data.get("subType") or "0") != "0":
                parts.append("[表情包]")
            else:
                parts.append("[图片]")
        elif seg_type == "mface":
            summary = str(data.get("summary") or "").strip()
            if summary:
                parts.append(f"[表情包:{summary[:20]}]")
            else:
                parts.append("[表情包]")
        elif seg_type == "face":
            parts.append("[表情]")
        elif seg_type in SEGMENT_PLACEHOLDERS:
            parts.append(SEGMENT_PLACEHOLDERS[seg_type])
        else:
            parts.append("[消息]")
    return "".join(parts).strip()


# Caps for expanding merged-forward (聊天记录) into readable text: a group
# member dumping a huge history should not eat the whole prompt.
FORWARD_NODE_CAP = 50
FORWARD_TEXT_CAP = 4000
FORWARD_DEPTH_CAP = 2


def _node_name(node: dict[str, Any]) -> str:
    """Sender label for one forward node."""
    sender = node.get("sender") or {}
    name = str(
        sender.get("card")
        or sender.get("nickname")
        or sender.get("user_id")
        or node.get("user_id")
        or "群友"
    ).strip()
    return name[:40] or "群友"


async def _node_text(client: OneBotClient | None, content: Any, depth: int) -> str:
    """Text of one forward node, expanding nested 聊天记录 down to the depth cap."""
    if isinstance(content, str):
        return message_text_from_segments(content)
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for segment in content:
        if not isinstance(segment, dict):
            continue
        seg_type = segment.get("type")
        data = segment.get("data") or {}
        if seg_type == "forward" and client is not None and depth < FORWARD_DEPTH_CAP - 1:
            sub = await expand_forward(client, str(data.get("id") or ""), depth + 1)
            if sub:
                parts.append("\n" + "\n".join("  " + line for line in sub.splitlines()))
            else:
                parts.append("[聊天记录]")
        else:
            parts.append(message_text_from_segments([segment]))
    return "".join(parts).strip()


async def expand_forward(
    client: OneBotClient | None,
    forward_id: str,
    depth: int = 0,
) -> str | None:
    """Readable transcript of a merged-forward (聊天记录) for the prompt.

    Caps: FORWARD_NODE_CAP nodes, FORWARD_TEXT_CAP chars, FORWARD_DEPTH_CAP
    levels; failures return None and the caller falls back to "[聊天记录]".
    """
    if client is None or not forward_id:
        return None
    if depth >= FORWARD_DEPTH_CAP:
        return None
    try:
        data = await client.get_forward_msg(forward_id)
    except (OneBotError, OneBotNotConnected, TimeoutError) as e:
        log.info("forward %s expansion failed: %s", forward_id, e)
        return None
    nodes: list[Any] = []
    if isinstance(data, dict):
        nodes = data.get("messages") or data.get("nodes") or []
    if not isinstance(nodes, list) or not nodes:
        return None
    lines: list[str] = []
    for node in nodes[:FORWARD_NODE_CAP]:
        if not isinstance(node, dict):
            continue
        node_text = await _node_text(client, node.get("content"), depth)
        if not node_text:
            continue
        name = _node_name(node)
        hhmm = ""
        ts = node.get("time")
        try:
            if ts:
                hhmm = time.strftime("%H:%M", time.localtime(int(ts)))
        except (TypeError, ValueError):
            hhmm = ""
        prefix = f"[{hhmm}] " if hhmm else ""
        lines.append(f"- {prefix}{name}: {node_text}")
    if not lines:
        return None
    transcript = f"[聊天记录 {len(lines)}条]\n" + "\n".join(lines)
    if len(transcript) > FORWARD_TEXT_CAP:
        transcript = transcript[:FORWARD_TEXT_CAP] + "\n(...已截断)"
    return transcript


async def parse_group_message(
    event: dict[str, Any],
    self_id: int,
    store: Store,
    client: OneBotClient | None = None,
) -> IncomingMessage | None:
    post_type = event.get("post_type")
    if post_type not in ("message", "message_sent"):
        return None
    if event.get("message_type") != "group":
        return None

    try:
        group_id = int(event.get("group_id") or 0)
        user_id = int(event.get("user_id") or 0)
    except (TypeError, ValueError):
        return None
    if not group_id or not user_id:
        return None

    sender = event.get("sender") or {}
    card = str(sender.get("card") or "").strip()[:60]
    qq_nickname = str(sender.get("nickname") or "").strip()[:60]
    role = str(sender.get("role") or "").strip()
    nickname = (card or qq_nickname or str(user_id))[:60]

    text_parts: list[str] = []
    images: list[str] = []
    is_at_bot = False
    reply_id: int | None = None
    forward_ids: list[str] = []
    segments = event.get("message")

    if isinstance(segments, str):
        # Some OneBot implementations send CQ-coded strings instead of arrays.
        raw = segments
        if self_id:
            is_at_bot = f"[CQ:at,qq={self_id}]" in raw
        reply_match = re.search(r"\[CQ:reply,id=(-?\d+)\]", raw)
        if reply_match:
            reply_id = int(reply_match.group(1))
        forward_ids.extend(re.findall(r"\[CQ:forward,id=([^\]]+)\]", raw))
        raw = re.sub(r"\[CQ:mface[^\]]*\]", "[表情包]", raw)
        raw = re.sub(r"\[CQ:image[^\]]*\]", "[图片]", raw)
        raw = re.sub(r"\[CQ:face[^\]]*\]", "[表情]", raw)
        raw = re.sub(r"\[CQ:record[^\]]*\]", "[语音]", raw)
        raw = re.sub(r"\[CQ:video[^\]]*\]", "[视频]", raw)
        raw = re.sub(r"\[CQ:[^\]]+\]", "", raw)
        raw = (
            raw.replace("&amp;", "&")
            .replace("&#91;", "[")
            .replace("&#93;", "]")
            .replace("&#44;", ",")
        )
        text_parts.append(raw)
    elif isinstance(segments, list):
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            seg_type = segment.get("type")
            data = segment.get("data") or {}
            if seg_type == "text":
                text_parts.append(str(data.get("text") or ""))
            elif seg_type == "at":
                qq = str(data.get("qq") or "")
                if qq == str(self_id):
                    is_at_bot = True
                elif qq:
                    text_parts.append(f"@{qq}")
            elif seg_type == "reply":
                try:
                    reply_id = int(data.get("id"))
                except (TypeError, ValueError):
                    reply_id = None
            elif seg_type in ("image", "mface"):
                # Anything but subType 0 is a sticker, not a photo.
                if seg_type == "mface" and data.get("summary"):
                    # The sticker's own name tells the model what was sent.
                    text_parts.append(f"[表情包:{str(data['summary'])[:20]}]")
                elif seg_type == "mface" or str(data.get("subType") or "0") != "0":
                    text_parts.append("[表情包]")
                else:
                    text_parts.append("[图片]")
                images.extend(
                    url
                    for url in image_urls_from_segments([segment])
                    if url not in images
                )
            elif seg_type == "face":
                text_parts.append("[表情]")
            elif seg_type == "forward":
                forward_ids.append(str(data.get("id") or ""))
            elif seg_type in SEGMENT_PLACEHOLDERS:
                text_parts.append(SEGMENT_PLACEHOLDERS[seg_type])
            else:
                # Unknown segment types still deserve a readable placeholder;
                # "[非文本消息]" tells the model nothing.
                log.info("unknown message segment type=%s", seg_type)
                text_parts.append("[消息]")

    expanded_any = False
    for forward_id in forward_ids:
        transcript = await expand_forward(client, forward_id)
        if transcript:
            if text_parts:
                text_parts.append(" ")
            text_parts.append(transcript)
            expanded_any = True
    if forward_ids and not expanded_any:
        text_parts.append("[聊天记录]")

    text = "".join(text_parts).strip()
    if not text and not is_at_bot and reply_id is None:
        return None

    is_bot = post_type == "message_sent" or user_id == self_id
    is_reply_to_bot = False
    if reply_id is not None:
        replied = await store.get_message(group_id, reply_id)
        is_reply_to_bot = bool(replied and replied.user_id == self_id)

    try:
        message_id = (
            int(event.get("message_id"))
            if event.get("message_id") is not None
            else None
        )
    except (TypeError, ValueError):
        message_id = None
    try:
        ts = int(event.get("time") or time.time())
    except (TypeError, ValueError):
        ts = int(time.time())

    return IncomingMessage(
        db_id=None,
        message_id=message_id,
        group_id=group_id,
        user_id=user_id,
        nickname=nickname,
        text=text or "[非文本消息]",
        ts=ts,
        is_at_bot=is_at_bot,
        is_reply_to_bot=is_reply_to_bot,
        is_bot=is_bot,
        raw=event,
        images=images[:3],
        reply_id=reply_id,
        card=card,
        qq_nickname=qq_nickname,
        role=role,
    )
