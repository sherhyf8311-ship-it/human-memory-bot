from __future__ import annotations

from app.ratelimit import RateLimiter


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_direct_mention_bypasses_cooldowns():
    clock = FakeClock()
    limiter = RateLimiter(
        global_cooldown=5,
        per_user_cooldown=60,
        max_per_hour=2,
        max_direct_per_hour=2,
        clock=clock,
    )

    assert limiter.try_reserve(1, direct=True)[0] is True
    assert limiter.try_reserve(1, direct=True)[0] is True
    assert limiter.try_reserve(1, direct=True) == (False, "direct_hourly_limit")


def test_global_user_and_hourly_limits():
    clock = FakeClock()
    limiter = RateLimiter(
        global_cooldown=5,
        per_user_cooldown=60,
        max_per_hour=2,
        clock=clock,
    )

    assert limiter.try_reserve(1)[0] is True
    assert limiter.try_reserve(1) == (False, "global_cooldown")

    clock.advance(5.1)
    assert limiter.try_reserve(1) == (False, "user_cooldown")

    clock.advance(55)
    assert limiter.try_reserve(1)[0] is True

    clock.advance(5.1)
    assert limiter.try_reserve(2) == (False, "hourly_limit")

    clock.advance(3601)
    assert limiter.try_reserve(2)[0] is True


def test_can_reserve_never_takes_a_slot():
    clock = FakeClock()
    limiter = RateLimiter(
        global_cooldown=5,
        per_user_cooldown=60,
        max_per_hour=1,
        max_direct_per_hour=1,
        clock=clock,
    )

    # Looking is free: however often the burst path checks, nothing changes.
    for _ in range(20):
        assert limiter.can_reserve(1) == (True, "ok")
        assert limiter.can_reserve(1, direct=True) == (True, "ok")

    assert limiter.try_reserve(1) == (True, "ok")
    # The slot is gone only now, and only now does the cooldown start.
    assert limiter.can_reserve(2) == (False, "global_cooldown")
    clock.advance(5.1)
    assert limiter.can_reserve(2) == (False, "hourly_limit")
    clock.advance(3600)
    assert limiter.can_reserve(2) == (True, "ok")


def test_a_declined_reply_leaves_no_cooldown_behind():
    clock = FakeClock()
    limiter = RateLimiter(
        global_cooldown=20,
        per_user_cooldown=120,
        max_per_hour=10,
        clock=clock,
    )

    # Read the room, stay silent: the same person can be read again at once.
    assert limiter.can_reserve(7) == (True, "ok")
    clock.advance(0.5)
    assert limiter.can_reserve(7) == (True, "ok")

    # Only a message that is really sent starts the cooldown.
    assert limiter.try_reserve(7) == (True, "ok")
    assert limiter.can_reserve(8) == (False, "global_cooldown")
    clock.advance(20.5)
    assert limiter.can_reserve(8) == (True, "ok")
    assert limiter.can_reserve(7) == (False, "user_cooldown")
