from __future__ import annotations

import re
from typing import Iterable

QUESTION_MARKERS = (
    "?",
    "？",
    "吗",
    "呢",
    "怎么",
    "为什么",
    "谁",
    "什么",
    "哪",
    "多少",
    "有没有",
    "是不是",
    "能不能",
    "可不可以",
    "如何",
    "几点",
)

# Placeholders parse_group_message writes for non-text segments.
_PLACEHOLDER = re.compile(
    r"\[(?:非文本消息|图片|表情包[^\]\n]{0,24}|表情|语音|视频|文件)\]"
)
_PUNCTUATION = re.compile(r"[\s\W_]+", re.UNICODE)


def has_meaningful_text(text: str) -> bool:
    """Whether a message carries real words rather than a bare @ or sticker.

    A mention with nothing in it ("@", "[图片]", "[表情包:滑稽]") is not a
    request for an answer, and busy groups use that to summon the bot for free.
    """
    value = _PLACEHOLDER.sub("", text or "")
    return bool(_PUNCTUATION.sub("", value))


def is_blocked(text: str, keywords: Iterable[str]) -> bool:
    value = (text or "").lower()
    if not value:
        return False
    return any(word.lower() in value for word in keywords if word)


def is_question(text: str) -> bool:
    value = (text or "").strip()
    if not value:
        return False
    return any(marker in value for marker in QUESTION_MARKERS)


def has_keyword(text: str, keywords: Iterable[str]) -> bool:
    value = (text or "").lower()
    if not value:
        return False
    return any(word.lower() in value for word in keywords if word)
