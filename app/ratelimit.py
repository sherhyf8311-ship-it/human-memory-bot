from __future__ import annotations

import time
from collections import deque
from typing import Callable


class RateLimiter:
    """Global, per-user and hourly limits, reserved before generation."""

    def __init__(
        self,
        *,
        global_cooldown: float,
        per_user_cooldown: float,
        max_per_hour: int,
        max_direct_per_hour: int = 60,
        direct_checks_cooldowns: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.global_cooldown = max(0.0, global_cooldown)
        self.per_user_cooldown = max(0.0, per_user_cooldown)
        self.max_per_hour = max(1, max_per_hour)
        self.max_direct_per_hour = max(1, max_direct_per_hour)
        # Busy groups can switch this on so mentions are still rate-limited;
        # the default keeps the "a mention always gets an answer" promise.
        self.direct_checks_cooldowns = direct_checks_cooldowns
        self.clock = clock

        self._last_global = float("-inf")
        self._last_user: dict[int, float] = {}
        self._hourly: deque[float] = deque()
        self._direct_hourly: deque[float] = deque()

    def can_reserve(self, user_id: int, *, direct: bool = False) -> tuple[bool, str]:
        """Whether a slot is free right now, without taking it.

        The burst path asks the model before it knows whether the bot will
        talk at all, so it only checks here and calls try_reserve once the
        model has actually decided to speak.
        """
        return self._check(user_id, direct=direct, now=self.clock())

    def try_reserve(self, user_id: int, *, direct: bool = False) -> tuple[bool, str]:
        """Reserve a reply slot.

        direct=True is used for @ mentions and replies to the bot: those must
        always get a response, so they bypass global/per-user cooldowns. The
        hourly hard cap still applies to prevent abuse. A limiter built with
        direct_checks_cooldowns=True enforces the cooldowns here as well, which
        is how a too-busy group is calmed down without changing the others.
        """
        now = self.clock()
        allowed, reason = self._check(user_id, direct=direct, now=now)
        if not allowed:
            return allowed, reason

        if direct:
            self._direct_hourly.append(now)
        else:
            self._hourly.append(now)
        self._last_global = now
        self._last_user[user_id] = now
        return True, "ok"

    def _check(self, user_id: int, *, direct: bool, now: float) -> tuple[bool, str]:
        if direct:
            if self.direct_checks_cooldowns:
                if now - self._last_global < self.global_cooldown:
                    return False, "global_cooldown"
                if (
                    now - self._last_user.get(user_id, float("-inf"))
                    < self.per_user_cooldown
                ):
                    return False, "user_cooldown"
            while self._direct_hourly and now - self._direct_hourly[0] > 3600:
                self._direct_hourly.popleft()
            if len(self._direct_hourly) >= self.max_direct_per_hour:
                return False, "direct_hourly_limit"
            return True, "ok"

        if now - self._last_global < self.global_cooldown:
            return False, "global_cooldown"
        if now - self._last_user.get(user_id, float("-inf")) < self.per_user_cooldown:
            return False, "user_cooldown"

        while self._hourly and now - self._hourly[0] > 3600:
            self._hourly.popleft()
        if len(self._hourly) >= self.max_per_hour:
            return False, "hourly_limit"
        return True, "ok"
