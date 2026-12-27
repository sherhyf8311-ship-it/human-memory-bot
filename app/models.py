"""Small data types shared by storage adapters and the realtime memory pipe."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class IncomingMessage:
    """Normalized incoming group message (transport-agnostic)."""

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
    voice_urls: list[str] = field(default_factory=list)
    reply_id: int | None = None
    card: str = ""
    qq_nickname: str = ""
    role: str = ""
