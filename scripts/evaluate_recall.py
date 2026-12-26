"""Measure the model-requested recall path on real stored turns.

Reads a copy of the live DB, samples real human messages, and runs
``_plan_turn`` (no QQ sends, no writes to the production DB). Prints one JSON
line per sample plus a summary: how often she asks to remember, whether the
evidence block was produced, and how many tokens the extra round cost.

Run from the repository root with the candidate app:

    RECALL_APP=/tmp/newapp python scripts/evaluate_recall.py --samples 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sqlite3
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = os.environ.get("RECALL_APP", "/tmp/newapp")
sys.path.insert(0, ROOT)

import aiohttp  # noqa: E402

from app.batch import Burst  # noqa: E402
from app.bot import QQBot  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm.router import LLMRouter, load_providers  # noqa: E402
from app.memory.db import Store  # noqa: E402
from app.onebot import IncomingMessage  # noqa: E402
from app.prompts import parse_speak_answer  # noqa: E402

QUESTION = re.compile(
    "记得|是谁|哪位|上次|之前|哪天|什么时候|什么情况|为什么|怎么样|去过|说过|"
    "认识|哪个群|哪里|干什么|聊过|提过|想起|印象|关系"
)
_JSON = re.compile(r"\{.*\}", re.S)


class Capture:
    """Wrap the router so the evaluator sees each raw answer and its usage."""

    def __init__(self, inner):
        self.inner = inner
        self.answers: list[dict] = []

    async def chat(self, messages, **kwargs):
        result = await self.inner.chat(messages, **kwargs)
        first = messages[0].get("content") if messages else ""
        last = messages[-1].get("content") if messages else ""
        self.answers.append(
            {
                "text": result.text,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "system": first if isinstance(first, str) else "",
                "prompt": last if isinstance(last, str) else "",
            }
        )
        return result

    def reset(self) -> None:
        self.answers = []


def parse(answer: str, bot_name: str):
    return parse_speak_answer(answer, bot_name=bot_name, max_chars=200)


def evidence_of(prompt: str) -> str:
    marker = "【你查到的记忆】"
    at = prompt.find(marker)
    if at < 0:
        return ""
    return prompt[at : at + 1200]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="./data/bot.db")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--since-hours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1214)
    parser.add_argument("--out", default="/tmp/recall-eval.jsonl")
    args = parser.parse_args()

    settings = Settings()
    settings.memory_associative = True
    settings.memory_recall_enabled = True
    settings.memory_recall_scope = "all"
    settings.memory_live_enabled = False
    settings.sticker_enabled = False
    settings.sticker_offer_prob = 0.0
    settings.sticker_trigger_prob = 0.0

    copy = "/tmp/recall-eval.db"
    for stale in (copy, copy + "-wal", copy + "-shm"):
        if os.path.exists(stale):
            os.remove(stale)
    src = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    dst = sqlite3.connect(copy)
    src.backup(dst)
    dst.close()
    src.close()

    store = Store(copy)
    await store.init()
    since = int(time.time()) - args.since_hours * 3600
    allowed = settings.group_whitelist_set
    rows = await store.db.execute_fetchall(
        """SELECT m.group_id,m.user_id,m.message_id,m.nickname,m.content,m.ts
           FROM messages m
           WHERE m.is_bot=0 AND m.ts>=? AND length(m.content) BETWEEN 4 AND 140
             AND EXISTS (SELECT 1 FROM messages b
                 WHERE b.group_id=m.group_id AND b.is_bot=1
                   AND b.ts>=m.ts AND b.ts<=m.ts+60)
           ORDER BY m.ts DESC LIMIT 8000""",
        (since,),
    )
    pool = [
        row
        for row in rows
        if (not allowed or int(row[0]) in allowed)
        and not str(row[4]).startswith(("/", "[图片]", "[语音]", "[表情包"))
    ]
    questions = [row for row in pool if QUESTION.search(str(row[4]))]
    ordinary = [row for row in pool if not QUESTION.search(str(row[4]))]
    rng = random.Random(args.seed)
    half = max(1, args.samples // 2)
    chosen = rng.sample(questions, min(half, len(questions)))
    chosen += rng.sample(ordinary, min(args.samples - len(chosen), len(ordinary)))
    rng.shuffle(chosen)

    session = aiohttp.ClientSession()
    router = LLMRouter(load_providers(settings.providers_file), session)
    capture = Capture(router)
    client = SimpleNamespace(
        self_id=settings.bot_qq,
        self_name=settings.bot_name,
        send_group_segments=None,
        group_poke=None,
        get_group_member_list=None,
    )
    bot = QQBot(
        settings=settings,
        store=store,
        client=client,
        router=capture,
        extractor=None,
        tz=ZoneInfo(settings.group_timezone),
    )
    if bot.recall is not None:
        await bot.recall.refresh()

    out = open(args.out, "w", encoding="utf-8")
    requested = evidence = errors = spoke = directed_count = 0
    tin = tout = 0
    try:
        for index, (gid, uid, mid, nick, text, ts) in enumerate(chosen, 1):
            capture.reset()
            directed = f"@{settings.bot_qq}" in str(text)
            msg = IncomingMessage(
                None,
                mid,
                int(gid),
                int(uid),
                str(nick),
                str(text),
                int(ts),
                directed,
                False,
                False,
                {},
                role="member",
            )
            try:
                (
                    bodies,
                    _sticker,
                    reason,
                    _follow,
                    _manage,
                    _voice,
                ) = await bot._plan_turn(
                    burst=Burst([msg], directed=directed),
                    allow_vision=False,
                    directed=directed,
                    manage_turn=False,
                )
            except Exception as exc:  # noqa: BLE001 - one bad turn must not stop the run
                errors += 1
                out.write(
                    json.dumps(
                        {"i": index, "group": gid, "error": type(exc).__name__},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            first = (
                parse(capture.answers[0]["text"], settings.bot_name)
                if capture.answers
                else None
            )
            asked = bool(first and first.recall)
            ev = ""
            if len(capture.answers) > 1:
                ev = evidence_of(capture.answers[-1]["prompt"])
            if asked:
                requested += 1
            if ev:
                evidence += 1
            if bodies:
                spoke += 1
            if directed:
                directed_count += 1
            tin += sum(item["prompt_tokens"] for item in capture.answers)
            tout += sum(item["completion_tokens"] for item in capture.answers)
            out.write(
                json.dumps(
                    {
                        "i": index,
                        "group": gid,
                        "user": uid,
                        "text": str(text)[:60],
                        "directed": directed,
                        "speak": bool(bodies),
                        "reason": reason,
                        "recall": first.recall if first else [],
                        "evidence": ev[:600],
                        "note": bool(
                            capture.answers
                            and "【想不起具体的事时】" in capture.answers[0]["system"]
                        ),
                        "calls": len(capture.answers),
                        "in": sum(x["prompt_tokens"] for x in capture.answers),
                        "out": sum(x["completion_tokens"] for x in capture.answers),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            out.flush()
            await asyncio.sleep(0.2)
    finally:
        out.close()
        if bot.recall is not None:
            await bot.recall.close()
        await session.close()
        await store.close()
    print(
        json.dumps(
            {
                "samples": len(chosen),
                "directed": directed_count,
                "spoke": spoke,
                "requested": requested,
                "request_rate": round(requested / max(1, len(chosen)), 3),
                "request_rate_spoken": round(requested / max(1, spoke), 3),
                "evidence": evidence,
                "errors": errors,
                "prompt_tokens": tin,
                "completion_tokens": tout,
                "out": args.out,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
