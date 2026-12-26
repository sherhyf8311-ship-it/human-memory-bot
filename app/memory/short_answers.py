"""Recover short, directly addressed answers from visible rooms, not guesses."""

from __future__ import annotations

import json
import re
import time

from ..safety import is_blocked
from .episodes import verified_excerpt
from .recall import clean, permitted

# Match the requested attribute on both sides. A location is not a major,
# a person's preference is not proof of what they ultimately decided to do.
_ATTRIBUTES = (
    ("报考去向", re.compile(r"考哪|报哪|报了哪|志愿.*哪|报考哪|考研.*哪|考的哪里")),
    ("兴趣", re.compile(r"喜欢什么|爱好是什么|有啥爱好|喜欢啥")),
    ("常玩游戏", re.compile(r"玩什么游戏|玩啥游戏|常玩什么")),
    ("使用工具", re.compile(r"用什么工具|用啥工具|用哪个工具")),
)


async def short_answer(bot, engine, uid, question, sources, before):
    if re.search(r"科目|专业|方向|分数|成绩|哪年|何时|考上|录取|上岸", question):
        return None
    attr = next(
        ((name, pattern) for name, pattern in _ATTRIBUTES if pattern.search(question)),
        None,
    )
    if not attr:
        return None
    label, pattern = attr
    aliases = getattr(engine, "aliases", {})
    # A name has to belong to the respondent, in that room, at that time.
    # No global profile or guessed identity is enough to join a Q/A pair.
    names = {}
    for (room, alias), (ts, _) in aliases.get(uid, {}).items():
        if room not in sources or not sources[room] < ts < before:
            continue
        for segment in re.findall(r"[a-z0-9_]+|[一-鿿]+", clean(alias)):
            if (
                len(segment) < 2
                or segment.isdigit()
                or segment in ("主人", "群主", "管理员", "同学", "朋友", "老师")
            ):
                continue
            names[room, segment] = min(names.get((room, segment), ts), ts)
    if not names:
        return None
    rows = await bot.store.db.execute_fetchall(
        """
        WITH rooms(g, floor) AS (SELECT CAST(key AS INTEGER),value FROM json_each(?))
        SELECT a.group_id,a.ts,a.content,q.content,q.ts FROM rooms
        JOIN messages a ON a.group_id=g AND a.user_id=? AND a.ts>floor AND a.ts<?
        JOIN messages q ON q.id=(SELECT p.id FROM messages p WHERE p.group_id=g
            AND (p.ts,p.id)<(a.ts,a.id) AND p.ts>=a.ts-15 ORDER BY p.ts DESC,p.id DESC LIMIT 1)
        WHERE q.ts>floor AND q.user_id!=a.user_id AND NOT q.is_bot AND NOT a.is_bot
          AND length(a.content) BETWEEN 2 AND 18 AND length(q.content)<=50
          AND NOT EXISTS (SELECT 1 FROM optouts WHERE user_id IN (q.user_id,a.user_id))
          AND q.ts>COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key='forgotten_before:'||q.user_id),0)
          AND a.ts>COALESCE((SELECT CAST(value AS INTEGER) FROM meta WHERE key='forgotten_before:'||a.user_id),0)
          AND NOT EXISTS (SELECT 1 FROM episodes WHERE source_id IN (a.id,q.id) AND superseded=1)
          AND NOT EXISTS (SELECT 1 FROM edge_events WHERE group_id=g AND message_id=a.message_id
                          AND kind='reply' AND dst_user!=q.user_id)
        ORDER BY a.ts DESC,a.id DESC LIMIT 400
    """,
        (json.dumps(sources), uid, before),
    )
    for room, ts, answer, asked, asked_at in rows:
        if not pattern.search(asked) or re.search(
            r"专业|科目|方向|如果|假如|打算|想考|考上|考哪里人|别人|他|她", asked
        ):
            continue
        if not all(
            permitted(v) and not is_blocked(v, bot.settings.blocked_keyword_list)
            for v in (asked, answer)
        ):
            continue
        if not verified_excerpt(answer, answer) or not re.fullmatch(
            r"[\w+.# -]{2,18}", answer
        ):
            continue
        if re.search(
            "不知道|没想好|不确定|不清楚|可能|也许|猜|大概|没定|不说|不告诉|算了|哈哈|不考|还没|保密|随便|你|他|她",
            answer,
        ):
            continue
        matched = [
            n
            for (g, n), first in names.items()
            if g == room
            and first <= asked_at
            and re.search(
                r"(?<![a-z0-9_])" + re.escape(n) + r"(?![a-z0-9_])", clean(asked)
            )
        ]
        if not matched:
            continue
        name = max(matched, key=len)
        if any(
            other != uid
            and any(
                g == room
                and first <= asked_at
                and name in re.findall(r"[a-z0-9_]+|[一-鿿]+", clean(n))
                for (g, n), (first, _) in values.items()
            )
            for other, values in aliases.items()
        ):
            continue
        day = time.strftime("%Y-%m-%d", time.gmtime(ts + 8 * 3600))
        return {"key": f"{day} 被问{label}时的相邻短答（非最终结果）", "value": answer}
    return None
