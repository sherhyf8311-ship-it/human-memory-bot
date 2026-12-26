from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .onebot import IncomingMessage

log = logging.getLogger(__name__)


@dataclass
class Burst:
    """A short run of group messages, handled as one conversation turn."""

    messages: list[IncomingMessage] = field(default_factory=list)
    directed: bool = False

    @property
    def first(self) -> IncomingMessage:
        return self.messages[0]

    @property
    def last(self) -> IncomingMessage:
        return self.messages[-1]

    def texts(self) -> list[str]:
        return [msg.text for msg in self.messages if msg.text]

    def reply_target(self) -> int | None:
        """The message a reply bubble should quote, when one is addressed."""
        for msg in reversed(self.messages):
            if (msg.is_at_bot or msg.is_reply_to_bot) and msg.message_id is not None:
                return msg.message_id
        return None


@dataclass
class _Pending:
    messages: list[IncomingMessage]
    directed: bool
    started: float
    timer: asyncio.Task[None] | None = None


class GroupBatcher:
    """Collects each group's messages and flushes them as one burst.

    A burst ends when the group has been quiet for `debounce` seconds, when a
    message addressed to the bot arrives (shorter `direct_debounce`), when
    `max_wait` seconds have passed since the first message, or when the burst
    reaches `max_messages`.

    This is what makes the bot read a conversation instead of answering every
    single line.
    """

    def __init__(
        self,
        *,
        on_flush: Callable[[int, Burst], Awaitable[None]],
        is_directed: Callable[[IncomingMessage], bool],
        debounce: float = 6.0,
        direct_debounce: float = 1.5,
        max_wait: float = 20.0,
        max_messages: int = 12,
    ):
        self.on_flush = on_flush
        self.is_directed = is_directed
        self.debounce = max(0.0, debounce)
        self.direct_debounce = max(0.0, direct_debounce)
        # A ceiling from the first message: it may be shorter than debounce
        # when a config wants a hard turnaround limit.
        self.max_wait = max(0.0, max_wait)
        self.max_messages = max(1, max_messages)
        self._pending: dict[int, _Pending] = {}

    def pending_count(self, group_id: int) -> int:
        pending = self._pending.get(group_id)
        return len(pending.messages) if pending else 0

    async def add(self, msg: IncomingMessage) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        pending = self._pending.get(msg.group_id)
        if pending is None:
            pending = _Pending(messages=[], directed=False, started=now)
            self._pending[msg.group_id] = pending

        pending.messages.append(msg)
        pending.directed = pending.directed or self.is_directed(msg)

        delay = self.direct_debounce if pending.directed else self.debounce
        # Never hold a burst past max_wait, even if the group keeps talking.
        delay = min(delay, max(0.0, pending.started + self.max_wait - now))
        if len(pending.messages) >= self.max_messages:
            delay = 0.0

        if pending.timer is not None and not pending.timer.done():
            pending.timer.cancel()
        pending.timer = loop.create_task(self._wait_and_flush(msg.group_id, delay))

    async def _wait_and_flush(self, group_id: int, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        await self.flush(group_id)

    async def flush(self, group_id: int) -> None:
        pending = self._pending.pop(group_id, None)
        if pending is None or not pending.messages:
            return
        burst = Burst(messages=pending.messages, directed=pending.directed)
        try:
            await self.on_flush(group_id, burst)
        except Exception:  # noqa: BLE001 - one bad burst must not stop the bot
            log.exception("burst handling failed group=%s", group_id)

    async def close(self) -> None:
        for pending in self._pending.values():
            if pending.timer is not None and not pending.timer.done():
                pending.timer.cancel()
        self._pending.clear()
