"""One conversation target for quoting, memory, media and follow-up actions."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .batch import Burst
from .onebot import IncomingMessage
from .safety import has_meaningful_text

_LOOK = re.compile(
    r"这[张幅个两几].{0,4}(?:图|表情|gif|GIF|动图)|上面那张|刚才那张|看[看下]?图|图[里中上]|这是什么|这是啥|这张|这道题|这题|截图|帮我看看|(?:这个|那个|这张|那张)?(?:gif|GIF|动图|表情包|贴图)"
)
_NO_VOICE = re.compile(
    r"(?:别|不要|不想|不用|不方便|不能|没法|不)[^，。！？\n]{0,12}语音|(?:只|改|换|用|发|回).{0,2}(?:文字|文本)|打字(?:吧|就|说|回|发)|语音.{0,4}(?:不要|别发|不方便|听不了|听不到|不想听)"
)
_WANT_VOICE = re.compile(
    r"(?:发|来|用|回|说|听|换成|想要|求|给我)[^，。！？,!?\n]{0,12}?语音(?!包|功能|模型|识别|合成)|语音(?:回|讲|说|发|来|聊|读|念|答|唱)|^语音[吧呢呀呗！!？?。]*$"
)
# "又发语音/老是发语音": annoyance at voice she already sent is a decline,
# not a request -- the person usually cannot or will not listen to it.
_COMPLAINT = re.compile(r"(?:又|老是|总是|天天|怎么还|还)发?语音")
# "能不能/要不要/可不可以..." are A-not-A questions, not refusals
# ("能不能发个语音" contains "不能"); the quoted name in
# "发“杂口，杂口”的语音" must not be split at its inner comma.
_ANOT_A = re.compile(
    r"能不能|要不要|可不可以|行不行|好不好|用不用|是不是|有没有|愿不愿意|肯不肯"
)
_ANOT_A_MAP = {
    "能不能": "能",
    "要不要": "要",
    "可不可以": "可以",
    "行不行": "行",
    "好不好": "好",
    "用不用": "用",
    "是不是": "是",
    "有没有": "有",
    "愿不愿意": "愿意",
    "肯不肯": "肯",
}
_QUOTED = re.compile(r"[“\"「『][^”\"」』]*[”\"」』]")


def _voice_norm(text: str) -> str:
    t = _QUOTED.sub("那个", str(text or ""))
    return _ANOT_A.sub(lambda m: _ANOT_A_MAP[m.group(0)], t)


def voice_intent(texts: Sequence[str]) -> str:
    """A refusal blocks random voice too. Merely mentioning voice is neutral."""
    for text in reversed(texts):
        for clause in reversed(re.split(r"[，。！？,!?；\n]", _voice_norm(text))):
            if _NO_VOICE.search(clause):
                return "text"
            if _WANT_VOICE.search(clause.strip()):
                return "voice"
    return "auto"


def voice_pref_signal(text: str) -> str | None:
    """One message's lasting voice preference: 'text' (cannot/will not
    listen, "别发语音") or 'voice' (asked for it). The last matching clause
    wins, so "发语音吧，算了打字吧" lands on text. A complaint about her
    voice ("又发语音") is also a decline, never a request."""
    signal: str | None = None
    for clause in re.split(r"[，。！？,!?；\n]", _voice_norm(text)):
        if _COMPLAINT.search(clause) or _NO_VOICE.search(clause):
            signal = "text"
        elif _WANT_VOICE.search(clause.strip()):
            signal = "voice"
    return signal


def asks_about_image(text: str) -> bool:
    return bool(_LOOK.search(text))


@dataclass(frozen=True)
class Turn:
    focus: IncomingMessage
    thread: tuple[IncomingMessage, ...]
    position: int
    calls: tuple[int, ...]

    @property
    def reply_to(self) -> int | None:
        return self.focus.message_id if self.calls else None

    @property
    def texts(self) -> list[str]:
        return [m.text for m in self.thread if m.text]

    @property
    def voice(self) -> str:
        if any(
            "[语音]" in m.text or getattr(m, "is_voice", False) for m in self.thread
        ):
            return "text"
        return voice_intent(self.texts)

    def picture_source(self) -> IncomingMessage | None:
        """Never borrow an unquoted bystander's image, even if it arrived first."""
        if self.focus.images or self.focus.reply_id is not None:
            return self.focus
        for other in reversed(self.thread):
            if other.images and (
                asks_about_image(self.focus.text)
                or not has_meaningful_text(self.focus.text)
                or not has_meaningful_text(other.text)
            ):
                return other
        return None

    def hint(self, burst: Burst, source: IncomingMessage | None) -> str:
        if len(burst.messages) == 1:
            return ""
        hint = (
            f"主要回应第{self.position}条及同一人的补充，别把其他人的话算在这人头上。"
        )
        if len(self.calls) > 1:
            numbers = "、".join(map(str, self.calls))
            hint += f"第{numbers}条都在叫你；如有不同问题，分清对象一起回应。"
        if source and source.images:
            i = next(i for i, msg in enumerate(burst.messages, 1) if msg is source)
            hint += f"附图来自第{i}条或其引用。"
        return hint


def select_turn(
    burst: Burst,
    is_directed: Callable[[IncomingMessage], bool],
    keyword: Callable[[IncomingMessage], bool],
) -> Turn:
    messages = burst.messages
    calls = tuple(
        i for i, m in enumerate(messages, 1) if m.is_at_bot or m.is_reply_to_bot
    )
    position = len(messages)
    if calls:
        position = calls[-1]
    else:
        for matches in (is_directed, keyword):
            found = next(
                (i for i in range(len(messages), 0, -1) if matches(messages[i - 1])),
                None,
            )
            if found:
                position = found
                break
    focus = messages[position - 1]
    thread = tuple(m for m in messages if m.user_id == focus.user_id)
    return Turn(focus, thread, position, calls)
