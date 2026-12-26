"""Meeting people halfway: deterministic spellings and one-typo lookups.

Someone who says "6.3" is usually talking about GPT-6.3, and "gpy" is a
typing slip for "gpt". The graph should read those cues the way people do,
without a model call: candidates come from names the chat itself used, and
an ambiguous cue resolves to nothing rather than guessing wrong.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from collections.abc import Iterable

_SEPARATORS = re.compile(r"[.\-_\s/]+")
_VERSION = re.compile(r"\d+(?:\.\d+)+")
_ASCII_WORD = re.compile(r"[a-z0-9_]+")


def norm(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).casefold().strip()


@lru_cache(maxsize=4096)
def spellings(name: str) -> tuple[str, ...]:
    """Other spellings people use for this exact name.

    "GPT-6.3" is also "gpt63" (the dot gets dropped) and "6.3" (people name
    the part that matters). Deterministic only; nothing invented.
    """
    value = norm(name)
    out: set[str] = set()
    compact = _SEPARATORS.sub("", value)
    if compact != value and len(compact) >= 3:
        out.add(compact)
    out.update(v for v in _VERSION.findall(value) if len(v) >= 3)
    out.discard(value)
    return tuple(sorted(out))


def merge_key(name: str) -> str:
    """Identity of a name once case, spaces and punctuation are ignored.

    "GPT-6.3" and "gpt 6.3" are the same thing; "GPT 6.3" and "GPT Pro" are not.
    """
    return _SEPARATORS.sub("", norm(name))


def name_map(names: dict[str, int]) -> dict[str, int]:
    """Canonical names plus their unambiguous spellings.

    An alias claimed by two entities is ambiguous and is dropped; an alias
    equal to another entity's canonical name is dropped too, so a lookup can
    never silently merge two different things.
    """
    canonical = {norm(k): int(v) for k, v in names.items() if norm(k)}
    owners: dict[str, set[int]] = {}
    for key, eid in canonical.items():
        for alias in spellings(key):
            owners.setdefault(alias, set()).add(eid)
    out = {str(k): int(v) for k, v in names.items() if norm(k)}
    for alias, ids in owners.items():
        if len(ids) == 1 and alias not in canonical:
            out[alias] = next(iter(ids))
    return out


def _word_char(ch: str) -> bool:
    """ASCII letters/digits join words; Chinese characters end them, so
    "6.3好用" and "AI很好" still read as separate tokens."""
    return bool(ch) and ch.isascii() and (ch.isalnum() or ch == "_")


def bounded(needle: str, haystack: str) -> bool:
    """`needle` appears with no ASCII word character on either side."""
    start = 0
    while True:
        at = haystack.find(needle, start)
        if at < 0:
            return False
        left = haystack[at - 1] if at else ""
        right = haystack[at + len(needle)] if at + len(needle) < len(haystack) else ""
        if not _word_char(left) and not _word_char(right):
            return True
        start = at + 1


def _one_edit(a: str, b: str) -> bool:
    """One substitution, insertion or deletion apart."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif skipped:
            return False
        else:
            skipped = True
            j += 1
    return True


def close_word(a: str, b: str) -> bool:
    """One typo apart in the way people actually misspell names."""
    a, b = norm(a), norm(b)
    if a == b:
        return True
    if a.isascii() != b.isascii():
        return False
    if a.isascii():
        if not (a.isalnum() and b.isalnum()):
            return False
        return min(len(a), len(b)) >= 3 and _one_edit(a, b)
    # Chinese: one wrong character is readable only in longer names; two- or
    # three-character names differ too easily ("小明"/"小红") to guess.
    return len(a) == len(b) and len(a) >= 4 and sum(x != y for x, y in zip(a, b)) == 1


def resolve(token: str, vocab: Iterable[str]) -> str | None:
    """The single known word this unknown ASCII token is a typo of."""
    key = norm(token)
    if len(key) < 3 or not key.isascii() or not key.isalnum():
        return None
    hits = [
        word
        for word in vocab
        if word != key and word.isascii() and word.isalnum() and _one_edit(key, word)
    ]
    return hits[0] if len(hits) == 1 else None


def near_name(text: str, name: str) -> bool:
    """`name` is present in `text`, allowing one typo."""
    q, n = norm(text), norm(name)
    if not n or n in q:
        return False
    if n.isascii():
        parts = [p for p in _ASCII_WORD.findall(n) if len(p) >= 3 and p.isalnum()]
        if not parts:
            return False
        return any(close_word(w, p) for w in _ASCII_WORD.findall(q) for p in parts)
    if len(n) < 4 or len(q) < len(n):
        return False
    size = len(n)
    return any(close_word(q[i : i + size], n) for i in range(len(q) - size + 1))


class TextCue:
    """One piece of text scored against any number of names."""

    __slots__ = ("text", "words")

    def __init__(self, text: str):
        self.text = norm(text)
        self.words = set(_ASCII_WORD.findall(self.text))

    def score(self, name: str) -> float:
        """3.x exact name, 2.x a deterministic spelling, 1.x one typo; 0 none."""
        n = norm(name)
        if len(n) < 2 or not self.text:
            return 0.0
        if n.isascii():
            if bounded(n, self.text):
                return 3.0 + min(len(n), 12) / 100
        elif n in self.text:
            return 3.0 + min(len(n), 12) / 100
        for alias in spellings(n):
            if bounded(alias, self.text) if alias.isascii() else alias in self.text:
                return 2.0 + min(len(alias), 12) / 100
        if self._typo(n):
            return 1.0
        return 0.0

    def _typo(self, n: str) -> bool:
        if n.isascii():
            parts = [p for p in _ASCII_WORD.findall(n) if len(p) >= 3 and p.isalnum()]
            return any(close_word(w, p) for w in self.words for p in parts)
        if len(n) < 4 or len(self.text) < len(n):
            return False
        size = len(n)
        return any(
            close_word(self.text[i : i + size], n)
            for i in range(len(self.text) - size + 1)
        )
