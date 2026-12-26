from __future__ import annotations

import random
from enum import Enum
from typing import Any

from .onebot import IncomingMessage
from .safety import has_keyword, is_blocked, is_question
from .stickers import is_sticker_only


class TriggerDecision(str, Enum):
    MENTION = "mention"
    REPLY = "reply"
    ALIAS = "alias"
    QUESTION = "question"
    KEYWORD = "keyword"
    RANDOM = "random"
    NONE = "none"


def decide(
    msg: IncomingMessage,
    settings: Any,
    *,
    now: float,
    last_bot_ts: int,
    rng: random.Random | None = None,
) -> TriggerDecision:
    if msg.is_bot:
        return TriggerDecision.NONE

    text = (msg.text or "").strip()
    if not text or text.startswith("/"):
        return TriggerDecision.NONE

    if is_blocked(text, settings.blocked_keyword_list):
        return TriggerDecision.NONE

    # Direct interactions always get a chance to reply.
    if msg.is_at_bot:
        return TriggerDecision.MENTION
    if msg.is_reply_to_bot:
        return TriggerDecision.REPLY
    if any(alias and alias in text for alias in settings.aliases):
        return TriggerDecision.ALIAS

    # A sticker on its own is not something to answer in words.
    if is_sticker_only(text):
        return TriggerDecision.NONE

    # For normal group chat, only consider messages worth joining.
    if len(text) < settings.min_random_message_chars:
        return TriggerDecision.NONE
    if "http://" in text.lower() or "https://" in text.lower():
        return TriggerDecision.NONE
    if now - last_bot_ts < settings.random_reply_min_gap_seconds:
        return TriggerDecision.NONE

    generator = rng or random
    if is_question(text) and generator.random() < settings.reply_question_prob:
        return TriggerDecision.QUESTION
    if has_keyword(text, settings.reply_keyword_list) and (
        generator.random() < settings.reply_keyword_prob
    ):
        return TriggerDecision.KEYWORD
    if generator.random() < settings.reply_random_prob:
        return TriggerDecision.RANDOM
    return TriggerDecision.NONE
