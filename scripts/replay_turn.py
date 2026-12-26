"""Replay one stored turn against the real chat route and show the raw answers.

For "why didn't she do X": production does not log what the model answered,
and a guess is usually wrong (2026-12-12: two plausible causes, both refuted
by this). It rebuilds the prompt exactly as that turn built it — same store
rows before the message, live member list, same provider route — and prints
every model answer of every sample, plus what the parser made of it.

Nothing is sent to QQ: only two read-only OneBot calls are made (login info
and the member list, so the roster matches what the model saw live), the
store is a copy of the database, and only _plan_turn (prompt building + the
model call) runs. Each sample is one chat call of the live bot's size
(about 5k input tokens); samples are independent draws at the route's
temperature, so "3 of 8 forgot the action" is the kind of answer it gives.

Run from the repository root:

    python scripts/replay_turn.py \
        <start_ts> <end_ts> <samples> <at|noat> <tag> <group_id> < owner_qq

The message is the owner's stored message of that group whose ts falls in
[start_ts, end_ts] (epoch seconds, as in the messages table). "at" when it
@-ed her. REPLAY_APP=/some/other/app replays with another copy of the code,
e.g. a candidate in /tmp/newapp, before it is deployed.

The prompt of the first sample is written to /tmp/replay-<tag>-prompt.txt in
the container; delete it afterwards, it holds the group's chat and QQ numbers.
"""

import asyncio
import json
import os
import random
import sqlite3
import sys
import time
from zoneinfo import ZoneInfo

import aiohttp

sys.path.insert(0, os.environ.get("REPLAY_APP", "/app"))

OWNER = int(sys.argv[7]) if len(sys.argv) > 7 else 100000
START_TS = int(sys.argv[1])
END_TS = int(sys.argv[2])
SAMPLES = int(sys.argv[3])
AT_BOT = sys.argv[4] == "at"
TAG = sys.argv[5]
GROUP = int(sys.argv[6])
COPY = f"/tmp/replay-{TAG}.db"

for stale in (COPY, COPY + "-wal", COPY + "-shm"):
    if os.path.exists(stale):
        os.remove(stale)
src = sqlite3.connect("file:./data/bot.db?mode=ro", uri=True)
dst = sqlite3.connect(COPY)
src.backup(dst)
dst.close()
src.close()

from app.batch import Burst  # noqa: E402
from app.bot import QQBot  # noqa: E402
from app.config import Settings  # noqa: E402
from app.llm.router import LLMRouter, load_providers  # noqa: E402
from app.memory.db import Store  # noqa: E402
from app.memory.extractor import MemoryExtractor  # noqa: E402
from app.onebot import IncomingMessage, OneBotClient  # noqa: E402


class Capture:
    def __init__(self, inner):
        self.inner = inner
        self.messages = None
        self.last = None
        self.answers = []
        self.prompts = []

    async def chat(self, messages, **kwargs):
        self.messages = messages
        self.last = await self.inner.chat(messages, **kwargs)
        self.answers.append(self.last.text or "")
        if getattr(self, "prompts", None) is not None:
            self.prompts.append(messages)
        return self.last

    def status(self):
        return self.inner.status()

    def stats(self):
        return self.inner.stats()


async def read_only(settings, calls):
    """One short read-only WebSocket session: {echo: reply data}."""
    out = {}
    headers = {}
    if settings.onebot_access_token:
        headers["Authorization"] = f"Bearer {settings.onebot_access_token}"
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(settings.onebot_ws_url, headers=headers) as ws:
            for echo, (action, params) in calls.items():
                await ws.send_json({"action": action, "params": params, "echo": echo})
            deadline = time.monotonic() + 12
            while len(out) < len(calls) and time.monotonic() < deadline:
                msg = await asyncio.wait_for(ws.receive(), 6)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                data = json.loads(msg.data)
                if data.get("echo") in calls:
                    out[data["echo"]] = data.get("data")
    return out


async def main():
    settings = Settings()
    store = Store(COPY)
    await store.init()
    row = await store.db.execute_fetchall(
        "SELECT id, ts, message_id, nickname, content FROM messages "
        "WHERE group_id=? AND user_id=? AND ts BETWEEN ? AND ? ORDER BY id DESC LIMIT 1",
        (GROUP, OWNER, START_TS, END_TS),
    )
    if not row:
        # Without close() the sqlite thread keeps the process alive forever.
        await store.close()
        print("message not found")
        return
    db_id, ts, message_id, nickname, NEEDLE = row[0]
    print(
        f"replaying group={GROUP} id={db_id} ts={ts} nickname={nickname} "
        f"content={NEEDLE} at_bot={AT_BOT}"
    )

    answers = await read_only(
        settings,
        {
            "login": ("get_login_info", {}),
            "members": ("get_group_member_list", {"group_id": GROUP}),
        },
    )
    members = answers.get("members") or []
    roles = {}
    owner_role = ""
    for item in members:
        if isinstance(item, dict) and item.get("user_id"):
            roles[int(item["user_id"])] = str(item.get("role") or "member")
            if int(item["user_id"]) == OWNER:
                owner_role = str(item.get("role") or "member")
    login = answers.get("login") or {}
    self_id = int(login.get("user_id") or 0) if isinstance(login, dict) else 0
    print(
        f"live members={len(roles)} owner_role={owner_role} self_id_set={bool(self_id)}"
    )

    msg = IncomingMessage(
        db_id=db_id,
        message_id=message_id,
        group_id=GROUP,
        user_id=OWNER,
        nickname=nickname,
        text=NEEDLE,
        ts=ts,
        is_at_bot=AT_BOT,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
        card=nickname,
        role=owner_role,
    )
    burst = Burst(messages=[msg], directed=AT_BOT)

    session = aiohttp.ClientSession()
    router = Capture(LLMRouter(load_providers(settings.providers_file), session))
    client = OneBotClient(settings.onebot_ws_url, "", on_event=None)
    client.self_id = self_id
    client.self_name = settings.bot_name
    tz = ZoneInfo(settings.group_timezone)
    bot = QQBot(
        settings=settings,
        store=store,
        router=router,
        client=client,
        extractor=MemoryExtractor(store, router, settings, tz),
        tz=tz,
        rng=random.Random(7),
    )
    if roles:
        bot.manager._members[GROUP] = (time.monotonic(), roles, True)
    roster = await bot.manager.roster(GROUP)
    print(f"mode={bot.manager.mode(GROUP)} roster_lines={len(roster.splitlines())}")
    for line in roster.splitlines():
        shown = line.split("【")[0]
        if any(
            key in line for key in ("示例A", "示例B")
        ) or shown.strip("- ").strip() in ("", "."):
            print("  roster:", line[:80])

    call_start = 0
    for index in range(SAMPLES):
        started = time.monotonic()
        router.prompts = []
        bodies, sticker, reason, followup, manage, _voice = await bot._plan_turn(
            burst=burst,
            allow_vision=False,
            directed=AT_BOT,
            manage_turn=True,
            owner_text=NEEDLE,
        )
        result = router.last
        calls = len(router.answers) - call_start
        call_start = len(router.answers)
        if index == 0:
            with open(f"/tmp/replay-{TAG}-prompt.txt", "w", encoding="utf-8") as handle:
                for number, prompt in enumerate(router.prompts):
                    handle.write(f"######## CALL {number}\n")
                    for part in prompt:
                        content = part["content"]
                        if not isinstance(content, str):
                            content = json.dumps(content, ensure_ascii=False)
                        handle.write(
                            f"===== {part['role']} ({len(content)} chars) =====\n"
                        )
                        handle.write(content + "\n")
        print(
            f"--- sample {index} calls={calls} provider={result.provider} "
            f"in={result.prompt_tokens} out={result.completion_tokens} "
            f"{time.monotonic() - started:.1f}s"
        )
        for number, text in enumerate(router.answers[call_start - calls : call_start]):
            print(f"RAW#{number}:", text[:420].replace("\n", "⏎"))
        print(
            "PARSED manage:",
            json.dumps(manage, ensure_ascii=False),
            "| reason:",
            reason,
            "| bodies:",
            bodies,
            "| sticker:",
            bool(sticker),
        )

    print("stats:", router.stats())
    await store.close()
    await session.close()


try:
    asyncio.run(main())
finally:
    # The sqlite thread outlives an exception; never leave a process behind.
    sys.stdout.flush()
    sys.stderr.flush()
    for stale in (COPY, COPY + "-wal", COPY + "-shm"):
        try:
            os.remove(stale)
        except OSError:
            pass
    os._exit(0)
