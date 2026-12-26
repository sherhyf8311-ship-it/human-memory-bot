"""Owner private-chat commands: /model /configure /order."""

from __future__ import annotations

import asyncio
import json

from app.memory.db import Store
from tests.fakes import (
    FakeOneBotServer,
    FakeRouter,
    e2e_settings,
    private_event,
    running_bot,
    text_of,
)

OWNER = 100000

PROVIDERS = {
    "chat": ["alpha", "beta", "gamma"],
    "extract": ["alpha"],
    "review": ["gamma"],
    "providers": {
        "alpha": {"base_url": "http://127.0.0.1:9/v1", "model": "m-alpha"},
        "beta": {"base_url": "http://127.0.0.1:9/v1", "model": "m-beta"},
        "gamma": {"base_url": "http://127.0.0.1:9/v1", "model": "m-gamma"},
        "delta": {"base_url": "http://127.0.0.1:9/v1", "model": "m-delta"},
    },
}


def write_providers(tmp_path):
    path = tmp_path / "providers.json"
    path.write_text(json.dumps(PROVIDERS), encoding="utf-8")
    return path


async def wait_private(fake, count):
    for _ in range(200):
        if len(fake.private_sent) >= count:
            break
        await asyncio.sleep(0.05)
    assert len(fake.private_sent) >= count, "bot did not send enough private messages"
    return fake.private_sent


async def make_store(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    return store


async def test_model_lists_routes(tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    store = await make_store(tmp_path)
    settings = e2e_settings(
        fake,
        owner_qqs=str(OWNER),
        providers_file=str(write_providers(tmp_path)),
        db_path=str(tmp_path / "bot.db"),
    )
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(private_event(OWNER, "/model", nickname="主人"))
            sent = await wait_private(fake, 1)
            text = text_of(sent[0])
            assert "聊天链路" in text
            assert "1. alpha · m-alpha" in text
            assert "2. beta · m-beta" in text
            assert "整理链路" in text and "e1." in text
            # 非主人得不到任何回复；主人的普通聊天走模型
            await fake.send_event(private_event(555, "/model"))
            await fake.send_event(private_event(OWNER, "在吗", nickname="主人"))
            await wait_private(fake, 2)
            assert sent[0]["user_id"] == OWNER
            assert len(fake.private_sent) == 2
            assert "聊天链路" not in text_of(fake.private_sent[1])
    finally:
        await fake.close()
        await store.close()


async def test_order_permutes_chat_route(tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    store = await make_store(tmp_path)
    providers_path = write_providers(tmp_path)
    settings = e2e_settings(
        fake,
        owner_qqs=str(OWNER),
        providers_file=str(providers_path),
        db_path=str(tmp_path / "bot.db"),
    )
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(private_event(OWNER, "/order 321", nickname="主人"))
            sent = await wait_private(fake, 1)
            assert "新顺序" in text_of(sent[0])
            data = json.loads(
                providers_path.with_name("provider_overrides.json").read_text(
                    encoding="utf-8"
                )
            )
            assert data["chat"] == ["gamma", "beta", "alpha"]
            n = len(fake.private_sent)
            await fake.send_event(private_event(OWNER, "/order 32", nickname="主人"))
            await wait_private(fake, n + 1)
            assert "顺序不对" in text_of(fake.private_sent[-1])
    finally:
        await fake.close()
        await store.close()


async def test_configure_swaps_one_position(tmp_path):
    fake = FakeOneBotServer()
    await fake.start()
    store = await make_store(tmp_path)
    providers_path = write_providers(tmp_path)
    settings = e2e_settings(
        fake,
        owner_qqs=str(OWNER),
        providers_file=str(providers_path),
        db_path=str(tmp_path / "bot.db"),
    )
    router = FakeRouter("嗯")
    try:
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                private_event(OWNER, "/configure 2", nickname="主人")
            )
            sent = await wait_private(fake, 1)
            prompt = text_of(sent[0])
            assert "第 2 位" in prompt and "delta" in prompt
            await fake.send_event(private_event(OWNER, "4", nickname="主人"))
            await wait_private(fake, 2)
            assert "新顺序" in text_of(fake.private_sent[-1])
            data = json.loads(
                providers_path.with_name("provider_overrides.json").read_text(
                    encoding="utf-8"
                )
            )
            assert data["chat"] == ["alpha", "delta", "gamma"]
            # pending 已消费，普通聊天不再被吞
            await fake.send_event(
                private_event(OWNER, "今天天气怎么样", nickname="主人")
            )
            await wait_private(fake, 3)
            assert "新顺序" not in text_of(fake.private_sent[-1])
    finally:
        await fake.close()
        await store.close()
