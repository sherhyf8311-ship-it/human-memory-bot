from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .llm.base import ChatClient
from .memory.db import StickerRow, Store

log = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 5 * 1024 * 1024
# What may be downloaded before normalizing; a 9 MB GIF becomes a small first
# frame, so the final payload stays under MAX_IMAGE_BYTES.
MAX_DOWNLOAD_IMAGE_BYTES = 15 * 1024 * 1024

_SIGNATURES = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)
EXTENSIONS = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/gif": "gif",
    "image/webp": "webp",
}


class StickerError(ValueError):
    """The image cannot be stored as a sticker."""


def sniff_image(data: bytes) -> str | None:
    """Return the MIME type for the raster formats QQ exchanges, else None."""
    for signature, content_type in _SIGNATURES:
        if data.startswith(signature):
            return content_type
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def normalize_image(data: bytes, content_type: str) -> tuple[bytes, str]:
    """Turn every QQ image into a static JPEG the vision model can read.

    GIF/WebP/animated stickers use their first frame; oversized photos are
    downscaled. Small PNG/JPEG pass through untouched. The model cannot watch
    an animation, so the first frame is the useful part, not a skipped message.
    """
    if not data:
        return data, content_type
    if content_type in ("image/jpeg", "image/png") and len(data) <= 2 * 1024 * 1024:
        return data, content_type
    try:
        from io import BytesIO

        from PIL import Image, ImageOps

        with Image.open(BytesIO(data)) as image:
            image.seek(0)
            frame = ImageOps.exif_transpose(image).convert("RGBA")
            background = Image.new("RGB", frame.size, (255, 255, 255))
            background.paste(frame, mask=frame.split()[-1])
            background.thumbnail((1280, 1280))
            out = BytesIO()
            background.save(out, "JPEG", quality=85, optimize=True)
            return out.getvalue(), "image/jpeg"
    except Exception:  # noqa: BLE001 - an unknown image is left to the model
        return data, content_type



# ---------- model output ----------

# The model asks for a sticker by copying a catalog marker, e.g. [表情包:3].
_MARKER = re.compile(r"[\[【]\s*表情(?:包)?\s*[:：#]{0,2}\s*(\d{1,4})\s*[\]】]")
# The same shape without a usable number, e.g. a name typed instead of an id.
_MARKER_LOOSE = re.compile(
    r"[\[【]\s*表情(?:包)?\s*[:：#]{0,2}[^\]】\n]{0,16}\s*[\]】]"
)
_EMPTY_WRAPPERS = re.compile(r"[（(]\s*[）)]")
# A message that is nothing but stickers, as parse_group_message writes it.
_STICKER_ONLY = re.compile(r"(?:\[表情包[^\]\n]{0,24}\])+")


def is_sticker_only(text: str) -> bool:
    return bool(_STICKER_ONLY.fullmatch((text or "").strip()))


@dataclass
class Reply:
    """What the bot is about to send: text and/or one sticker."""

    text: str = ""
    sticker: StickerRow | None = None
    sticker_first: bool = False

    @property
    def is_empty(self) -> bool:
        return not self.text and self.sticker is None


@dataclass
class MarkedReply:
    text: str
    sticker_id: int | None
    sticker_first: bool


def parse_sticker_marker(raw: str, *, strict: bool = False) -> MarkedReply:
    """Split a model reply into text and at most one sticker request.

    The first marker with a number wins and decides whether the sticker goes
    before or after the text. Every marker-shaped token is removed so none
    leaks into the chat; strict=True also drops markers without a number.
    """
    sticker_id: int | None = None
    prefix = ""

    def _take(match: re.Match[str]) -> str:
        nonlocal sticker_id, prefix
        if sticker_id is None:
            sticker_id = int(match.group(1))
            prefix = raw[: match.start()]
        return ""

    def _take_strict(match: re.Match[str]) -> str:
        nonlocal sticker_id, prefix
        number = _MARKER.fullmatch(match.group(0))
        if number and sticker_id is None:
            sticker_id = int(number.group(1))
            prefix = raw[: match.start()]
        return ""

    if strict:
        text = _MARKER_LOOSE.sub(_take_strict, raw)
    else:
        text = _MARKER.sub(_take, raw)

    text = _EMPTY_WRAPPERS.sub("", text)
    # "（[表情包:3]）好呀" still leads with the sticker.
    leads_with_sticker = not prefix.strip().strip("（）()").strip()
    return MarkedReply(
        text=text,
        sticker_id=sticker_id,
        sticker_first=sticker_id is not None and leads_with_sticker,
    )


def format_catalog(stickers: Sequence[StickerRow]) -> str:
    lines = []
    for sticker in stickers:
        tags = "、".join(sticker.tags[:3])
        lines.append(
            f"[表情包:{sticker.id}] {sticker.name}" + (f"（{tags}）" if tags else "")
        )
    return "\n".join(lines)


# ---------- describing a new sticker ----------


@dataclass
class StickerMeta:
    name: str
    tags: list[str]
    triggers: list[str]


def _clean_words(values: Any, *, limit: int, min_len: int, max_len: int) -> list[str]:
    if not isinstance(values, list):
        return []
    words: list[str] = []
    for value in values:
        word = re.sub(r"[\s，,。;；、/|（）()\[\]【\"]+", "", str(value or ""))
        if min_len <= len(word) <= max_len and word not in words:
            words.append(word)
        if len(words) >= limit:
            break
    return words


def parse_sticker_meta(text: str) -> StickerMeta | None:
    cleaned = (text or "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None

    name = re.sub(r"\s+", " ", str(data.get("name") or "")).strip()[:16]
    tags = _clean_words(data.get("tags"), limit=4, min_len=1, max_len=8)
    # Triggers are matched against whole short messages, so a single character
    # such as "好" or "哈" would fire far too often.
    triggers = _clean_words(data.get("triggers"), limit=3, min_len=2, max_len=8)
    if not name and not tags and not triggers:
        return None
    return StickerMeta(name=name, tags=tags, triggers=triggers)


def fallback_meta(hint: str) -> StickerMeta:
    """Used when the model cannot describe the image: trust the admin's hint."""
    hint = (hint or "").strip()
    triggers = [
        word for word in re.split(r"[\s，,。;；、/|]+", hint) if 2 <= len(word) <= 8
    ][:3]
    return StickerMeta(name=hint[:16], tags=[], triggers=triggers)


def build_sticker_messages(data_uri: str, hint: str) -> list[dict[str, Any]]:
    prompt = f"""这是一张 QQ 群表情包。请输出严格 JSON 描述它，供以后判断什么时候发它：
{{"name":"不超过12个字的名字","tags":["情绪或适用场合，2-4个"],"triggers":["群里说什么短句时适合直接回这张图，0-3个"]}}

要求：
1. name 写清画面和情绪，例如“笑到拍桌的鸽子”“困到睡着的小猫”。
2. tags 写情绪和场合，例如“开心”“被夸”“晚安”“无语”。
3. triggers 只写明确、具体的短句（例如“晚安”“早上好”“谢谢老板”），不要写“哈哈”“好”“是的”这种到处都有的词；想不到就留空。
4. 管理员的说明：{hint or "（无）"}。说明里写了名字、用途或触发词时，优先按说明来。
5. 不要输出 JSON 以外的任何文字。"""
    return [
        {
            "role": "system",
            "content": "你只输出严格 JSON，不要输出解释、Markdown 或额外文字。",
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]


# ---------- admin commands ----------


@dataclass
class StickerCommand:
    action: str  # add | add_batch | delete | list | end
    arg: str = ""


_ADD_RE = re.compile(
    r"^(?P<batch>批量)?\s*(?:存|保存|添加|学)(?:一下)?(?:一个|这张|这个)?(?:表情包|表情)"
    r"[，,。.!！~～：:\s]*(?P<hint>.*)$"
)
_DELETE_RE = re.compile(
    r"^(?:删|删除|移除|忘掉)(?:掉)?(?P<all>所有|全部)?(?:表情包|表情)"
    r"[，,。\s]*(?P<arg>\d+|all|全部)?$"
)
_LIST_RE = re.compile(
    r"^(?:表情包|表情)(?:列表|都有哪些|有哪些|大全)$"
    r"|^你(?:有|存了|收藏了)(?:哪些|什么|啥)(?:表情包|表情)"
)
_END_RE = re.compile(
    r"^(?:结束|停止|好了|完事|够了|不用了)(?:存|保存)?(?:表情包|表情)?[，,。.!！~～]*$"
)
_SENTENCE_PUNCT = re.compile(r"[，。！？；,!?;]")


def parse_sticker_command(text: str) -> StickerCommand | None:
    value = (text or "").strip()
    if not value or len(value) > 60:
        return None

    match = _DELETE_RE.fullmatch(value)
    if match:
        arg = match.group("arg") or ""
        return StickerCommand(
            "delete", "all" if match.group("all") or arg in ("all", "全部") else arg
        )

    if _LIST_RE.fullmatch(value):
        return StickerCommand("list")

    match = _ADD_RE.fullmatch(value)
    if match:
        hint = match.group("hint").strip()
        # A hint is a name or a use ("晚安", "被夸的时候用"). Anything longer
        # or sentence-like means this was an ordinary sentence, not a command.
        if len(hint) <= 12 and not _SENTENCE_PUNCT.search(hint):
            return StickerCommand("add_batch" if match.group("batch") else "add", hint)

    if _END_RE.fullmatch(value):
        return StickerCommand("end")
    return None


# ---------- stickers ----------


class WindowLimiter:
    """Minimum gap between sends plus an hourly cap."""

    def __init__(
        self,
        *,
        min_gap: float,
        max_per_hour: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.min_gap = max(0.0, min_gap)
        self.max_per_hour = max(1, max_per_hour)
        self.clock = clock
        self._last = float("-inf")
        self._hourly: deque[float] = deque()

    def blocked_reason(self) -> str | None:
        now = self.clock()
        while self._hourly and now - self._hourly[0] > 3600:
            self._hourly.popleft()
        if now - self._last < self.min_gap:
            return "gap"
        if len(self._hourly) >= self.max_per_hour:
            return "hourly_limit"
        return None

    def try_reserve(self) -> tuple[bool, str]:
        reason = self.blocked_reason()
        if reason:
            return False, reason
        now = self.clock()
        self._last = now
        self._hourly.append(now)
        return True, "ok"


class StickerManager:
    """Stores taught stickers and turns the model's marker into an image."""

    def __init__(
        self,
        *,
        store: Store,
        router: ChatClient,
        settings: Any,
        rng: random.Random | None = None,
    ):
        self.store = store
        self.router = router
        self.settings = settings
        self.rng = rng or random.Random()
        self._lock = asyncio.Lock()
        self._cache: list[StickerRow] | None = None
        self._limiter = WindowLimiter(
            min_gap=settings.sticker_min_gap_seconds,
            max_per_hour=settings.sticker_max_per_hour,
        )

    async def _all(self) -> list[StickerRow]:
        if self._cache is None:
            self._cache = await self.store.list_stickers()
        return self._cache

    def path_for(self, sticker: StickerRow) -> Path:
        return self.settings.sticker_folder / sticker.filename

    def available(self) -> bool:
        """Whether a sticker may be sent right now (no slot is reserved)."""
        return self._limiter.blocked_reason() is None

    def try_reserve(self) -> tuple[bool, str]:
        return self._limiter.try_reserve()

    async def catalog_for(self, texts: Sequence[str], limit: int) -> list[StickerRow]:
        """Stickers offered to the model, ones matching the chat first."""
        stickers = await self._all()
        if not stickers or limit <= 0:
            return []
        haystack = " ".join(texts).lower()
        ranked = []
        for sticker in stickers:
            words = [
                word.lower()
                for word in (*sticker.triggers, *sticker.tags)
                if len(word) >= 2
            ]
            hit = 1 if any(word in haystack for word in words) else 0
            ranked.append((hit, self.rng.random(), sticker))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    async def match_trigger(
        self, text: str, *, max_chars: int = 20
    ) -> StickerRow | None:
        """The sticker whose trigger phrase appears in a short message."""
        value = (text or "").strip().lower()
        if (
            not value
            or len(value) > max_chars
            or is_sticker_only(value)
            or value.startswith(("[图片]", "[表情", "/"))
            or "http" in value
        ):
            return None
        matches = [
            sticker
            for sticker in await self._all()
            if any(
                len(trigger) >= 2 and trigger.lower() in value
                for trigger in sticker.triggers
            )
        ]
        return self.rng.choice(matches) if matches else None

    async def save(
        self,
        data: bytes,
        *,
        source_user: int,
        hint: str = "",
    ) -> StickerRow:
        content_type = sniff_image(data)
        if not content_type:
            raise StickerError("not an image")
        if len(data) > self.settings.sticker_max_bytes:
            raise StickerError("too large")

        async with self._lock:
            next_id = max((sticker.id for sticker in await self._all()), default=0) + 1
            meta = await self._describe(data, content_type, hint)
            if not meta.name:
                meta.name = f"表情#{next_id}"

            filename = f"{next_id}.{EXTENSIONS[content_type]}"
            folder = self.settings.sticker_folder
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
            await asyncio.to_thread((folder / filename).write_bytes, data)
            row = await self.store.add_sticker(
                sticker_id=next_id,
                filename=filename,
                name=meta.name,
                tags=meta.tags,
                triggers=meta.triggers,
                content_type=content_type,
                size=len(data),
                source_user=source_user,
            )
            self._cache = None
            log.info(
                "sticker saved id=%s name=%s tags=%s triggers=%s",
                row.id,
                row.name,
                row.tags,
                row.triggers,
            )
            return row

    async def _describe(self, data: bytes, content_type: str, hint: str) -> StickerMeta:
        data_uri = "data:%s;base64,%s" % (
            content_type,
            base64.b64encode(data).decode(),
        )
        try:
            result = await self.router.chat(
                build_sticker_messages(data_uri, hint),
                mode="chat",
                max_tokens=200,
                temperature=0.3,
            )
            meta = parse_sticker_meta(result.text)
        except Exception as exc:  # noqa: BLE001 - the sticker is still usable
            log.warning("sticker description failed: %s", str(exc)[:200])
            meta = None
        if meta is None:
            log.info("sticker description unusable, falling back to hint")
            meta = fallback_meta(hint)
        return meta

    def read(self, sticker: StickerRow) -> bytes | None:
        try:
            return self.path_for(sticker).read_bytes()
        except OSError as exc:
            log.warning("sticker file unreadable id=%s: %s", sticker.id, exc)
            return None

    def segments_for(self, sticker: StickerRow) -> list[dict[str, Any]] | None:
        """OneBot image segments that send the sticker, or None if unreadable."""
        data = self.read(sticker)
        if not data:
            return None
        payload: dict[str, Any] = {
            "file": "base64://" + base64.b64encode(data).decode()
        }
        if self.settings.sticker_as_face:
            # subType 1 makes QQ show it as a sticker instead of a photo.
            payload["subType"] = 1
            payload["summary"] = (
                "[动画表情]" if sticker.content_type == "image/gif" else "[表情]"
            )
        return [{"type": "image", "data": payload}]

    async def mark_used(self, sticker: StickerRow) -> None:
        await self.store.mark_sticker_used(sticker.id, int(time.time()))

    async def delete(self, sticker_id: int) -> StickerRow | None:
        row = await self.store.delete_sticker(sticker_id)
        if row is not None:
            self._forget_file(row)
        return row

    async def delete_all(self) -> list[StickerRow]:
        rows = await self.store.delete_all_stickers()
        for row in rows:
            self._forget_file(row)
        return rows

    def _forget_file(self, row: StickerRow) -> None:
        self._cache = None
        try:
            self.path_for(row).unlink(missing_ok=True)
        except OSError as exc:
            log.warning("sticker file not removed id=%s: %s", row.id, exc)
