"""Cross-room visibility.

Size-based isolation was removed by owner decision: every whitelisted room
shares ordinary memories, and
a room's real member count is no longer consulted. Privacy still comes from the
content rules (private topics, explicit secrecy, opt-out), not from room size.
"""

from __future__ import annotations


class RoomScope:
    """Kept as the single entry point the callers already use."""

    def __init__(self, client, store, settings):
        self.client = client
        self.store = store
        self.settings = settings

    def invalidate(self) -> None:
        return None

    def view(self, engine, sources):
        """No per-room filtering: the shared index is the view."""
        return engine

    async def sources(self, here: int) -> dict[int, int]:
        """Whitelisted rooms share ordinary memories, but silent observation
        rooms do not export their content to other rooms (they can still read
        the shared non-silent rooms themselves)."""
        allowed = self.settings.group_whitelist_set
        if allowed and here not in allowed:
            return {}
        silent = getattr(self.settings, "silent_group_set", set())
        rooms = {g: 0 for g in allowed if g not in silent or g == here}
        if here:
            rooms[here] = 0
        return rooms
