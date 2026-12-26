"""Short-lived memory of incoming group messages, for recall forwarding.

LLBot keeps received messages in an in-memory cache for about 120 seconds.
This watcher keeps the text and image segments of incoming *group* messages
for the same window, keyed by (chat, peer, message_id), so a group recall
notice that arrives soon after can still be matched without relying on
get_msg. Private chats are deliberately excluded: their content is not
watched or archived by the recall forwarder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .onebot import image_items_from_segments, message_text_from_segments


@dataclass
class WatchedMessage:
    chat: str  # "group" or "private"
    peer_id: int  # group id, or the friend's user id in private chat
    message_id: int
    sender_id: int
    sender_name: str
    ts: int
    seen_at: float
    text: str = ""
    images: list[dict[str, str]] = field(default_factory=list)
    # The original OneBot segments, so the forwarder can carry over QQ faces,
    # market stickers and text order instead of sending text placeholders.
    segments: list[dict[str, Any]] = field(default_factory=list)


def recall_key(event: dict[str, Any]) -> tuple[str, int, int] | None:
    """Key a group_recall notice by chat, peer, message_id.

    Private recalls (friend_recall) are not part of this archive/forwarder
    and return None.
    """
    notice = str(event.get("notice_type") or "")
    if notice != "group_recall":
        return None
    try:
        peer_id = int(event.get("group_id") or 0)
        message_id = int(event.get("message_id") or 0)
    except (TypeError, ValueError):
        return None
    if not peer_id or not message_id:
        return None
    return "group", peer_id, message_id


class RecallWatcher:
    """Keep incoming messages briefly; pop them when their recall arrives."""

    def __init__(self, window_seconds: float = 120.0, max_entries: int = 1000):
        self.window = max(1.0, float(window_seconds))
        self.max_entries = max(10, int(max_entries))
        self._items: dict[tuple[str, int, int], WatchedMessage] = {}
        # Keys already acted on, so a duplicate recall notice cannot forward
        # the same message twice (or fall back to get_msg after it was popped).
        self._handled: dict[tuple[str, int, int], float] = {}

    def watch(
        self,
        event: dict[str, Any],
        *,
        self_id: int = 0,
        now: float | None = None,
    ) -> WatchedMessage | None:
        if event.get("post_type") != "message":
            return None
        chat = str(event.get("message_type") or "")
        if chat != "group":
            return None
        try:
            user_id = int(event.get("user_id") or 0)
            message_id = int(event.get("message_id") or 0)
            peer_id = int(event.get("group_id") or 0)
        except (TypeError, ValueError):
            return None
        if not user_id or not message_id or not peer_id:
            return None
        if self_id and user_id == self_id:
            return None
        segments = event.get("message")
        text = message_text_from_segments(segments)
        images = image_items_from_segments(segments)
        if not text and not images:
            return None
        raw_segments = (
            [dict(segment) for segment in segments if isinstance(segment, dict)]
            if isinstance(segments, list)
            else []
        )
        sender = event.get("sender") or {}
        sender_name = " ".join(
            str(sender.get("card") or sender.get("nickname") or user_id).split()
        )[:60]
        try:
            ts = int(event.get("time") or time.time())
        except (TypeError, ValueError):
            ts = int(time.time())
        stamp = time.time() if now is None else float(now)
        item = WatchedMessage(
            chat=chat,
            peer_id=peer_id,
            message_id=message_id,
            sender_id=user_id,
            sender_name=sender_name,
            ts=ts,
            seen_at=stamp,
            text=text,
            images=images,
            segments=raw_segments,
        )
        key = (chat, peer_id, message_id)
        self._items[key] = item
        self._prune(stamp)
        return item

    def take(
        self,
        key: tuple[str, int, int],
        *,
        now: float | None = None,
    ) -> WatchedMessage | None:
        stamp = time.time() if now is None else float(now)
        self._prune(stamp)
        item = self._items.pop(key, None)
        if item is None:
            return None
        sent_at = item.ts or item.seen_at
        if stamp - sent_at > self.window:
            return None
        if stamp - item.seen_at > self.window:
            return None
        return item

    def is_handled(
        self,
        key: tuple[str, int, int],
        *,
        now: float | None = None,
    ) -> bool:
        stamp = time.time() if now is None else float(now)
        self._prune(stamp)
        return key in self._handled

    def mark_handled(
        self,
        key: tuple[str, int, int],
        *,
        now: float | None = None,
    ) -> None:
        stamp = time.time() if now is None else float(now)
        self._handled[key] = stamp
        self._prune(stamp)

    def _prune(self, now: float) -> None:
        fresh_items = {
            key: item
            for key, item in self._items.items()
            if now - item.seen_at <= self.window
        }
        if len(fresh_items) > self.max_entries:
            ordered = sorted(fresh_items, key=lambda k: fresh_items[k].seen_at)
            for key in ordered[: len(fresh_items) - self.max_entries]:
                fresh_items.pop(key, None)
        self._items = fresh_items

        handled_ttl = max(self.window * 2, 600.0)
        self._handled = {
            key: stamp
            for key, stamp in self._handled.items()
            if now - stamp <= handled_ttl
        }
