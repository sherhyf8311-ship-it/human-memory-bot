"""Private chat and friend requests: owner always, accepted friends after that."""

from __future__ import annotations

import asyncio
import time

from tests.fakes import (
    FakeOneBotServer,
    group_event,
    FakeRouter,
    e2e_settings,
    friend_request_event,
    private_event,
    running_bot,
)


async def wait_private(fake, count=1):
    for _ in range(200):
        if len(fake.private_sent) >= count:
            break
        await asyncio.sleep(0.05)
    assert len(fake.private_sent) >= count, "bot did not send a private message"
    return list(fake.private_sent)


OWNER = 999
STRANGER = 4242
FRIEND = 5151


def settings_for(fake, **overrides):
    values = dict(
        owner_qqs=str(OWNER),
        friend_request_policy="known",
        friend_auto_whitelist=True,
        private_chat_enabled=True,
        private_reply_cooldown_seconds=0.0,
        private_max_replies_per_hour=60,
    )
    values.update(overrides)
    return e2e_settings(fake, **values)


async def test_owner_can_private_chat_and_history_is_kept(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在的。", "刚说过啦。")
    try:
        async with running_bot(fake, settings_for(fake), store, router) as bot:
            await fake.send_event(private_event(OWNER, "在吗", nickname="主人"))
            sent = await wait_private(fake, 1)
            assert "在的" in str(sent)
            assert fake.private_sent and fake.private_sent[0]["user_id"] == OWNER
            history = await store.private_history(OWNER)
            assert [row["content"] for row in history] == ["在吗", "在的。"]
            assert "私聊" in router.calls[0][0]["content"]
            assert "主人" in router.calls[0][0]["content"]
            await fake.send_event(private_event(OWNER, "刚才说什么", nickname="主人"))
            await wait_private(fake, 2)
            assert (
                "在吗" in router.calls[1][1]["content"]
                or "在的" in router.calls[1][1]["content"]
            )
            assert len(fake.private_sent) == 2
            # No group message was produced by any of this.
            assert fake.received == []
    finally:
        await fake.close()


async def test_private_chat_reads_the_shared_brain(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("示例老师啊，少儿编程群那个示例词？")
    now = int(time.time())
    await store.upsert_profile(
        user_id=100018,
        group_id=777,
        nickname="示例词  (´・ω・)ﾉ",
        facts=[{"key": "职业", "value": "上班族", "confidence": 0.9}],
        summary="",
        last_extracted_ts=now,
        aliases=["示例词"],
    )
    await store.upsert_member_role(777, 100018, "admin")
    await store.upsert_profile(
        user_id=100030,
        group_id=777,
        nickname="这tm是我们教练",
        facts=[
            {"key": "常用称呼", "value": "被群友称为「示例老师」", "confidence": 0.6},
            {"key": "CF水平", "value": "最高分约2400", "confidence": 0.9},
        ],
        summary="",
        last_extracted_ts=now,
        aliases=[],
    )
    try:
        async with running_bot(
            fake, settings_for(fake, group_whitelist="777"), store, router
        ):
            await fake.send_event(
                private_event(OWNER, "示例老师 示例词 教信奥的", nickname="主人")
            )
            await wait_private(fake, 1)
            prompt = router.calls[0][1]["content"]
            assert "你记得的群里的" in prompt
            assert "示例老师" in prompt and "示例词" in prompt
            assert "管理员" in prompt
            assert "100030" not in prompt and "100018" not in prompt
            assert "我也不太想搬出来说" not in router.calls[0][0]["content"]
    finally:
        await fake.close()


async def test_private_media_is_not_read(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("嗯，你说。")
    try:
        async with running_bot(
            fake, settings_for(fake, group_whitelist="777"), store, router
        ):
            only_media = private_event(OWNER, "", nickname="主人")
            only_media["message"] = [
                {"type": "image", "data": {"url": "https://example.invalid/a.gif"}}
            ]
            await fake.send_event(only_media)
            await asyncio.sleep(0.4)
            assert fake.private_sent == [] and router.calls == []
            caption = private_event(OWNER, "看看这个", nickname="主人")
            caption["message"] = [
                {"type": "text", "data": {"text": "看看这个"}},
                {"type": "image", "data": {"url": "https://example.invalid/a.gif"}},
            ]
            await fake.send_event(caption)
            await wait_private(fake, 1)
            assert "私聊里不读图" in router.calls[0][0]["content"]
    finally:
        await fake.close()


async def test_a_stranger_is_ignored_until_whitelisted(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("不该出现")
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(private_event(STRANGER, "能认识一下吗"))
            await asyncio.sleep(0.4)
            assert fake.private_sent == [] and router.calls == []
            await store.allow_private(FRIEND, source="test")
            await fake.send_event(private_event(FRIEND, "你好"))
            await wait_private(fake, 1)
            assert fake.private_sent[0]["user_id"] == FRIEND
    finally:
        await fake.close()


async def test_known_friend_request_is_approved_and_whitelisted(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("你好呀")
    now = int(time.time())
    for i in range(3):
        await store.add_message(
            message_id=700 + i,
            group_id=777,
            user_id=FRIEND,
            nickname="群友",
            content=f"第{i}句",
            ts=now - 100 + i,
        )
    try:
        settings = settings_for(fake, group_whitelist="777")
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                friend_request_event(FRIEND, comment="想在群里问问你", flag="f-known")
            )
            for _ in range(50):
                if fake.friend_actions:
                    break
                await asyncio.sleep(0.05)
            assert fake.friend_actions == [
                {"flag": "f-known", "approve": True, "remark": "群友"}
            ]
            assert await store.is_private_allowed(FRIEND)
            # And the new friend can now talk privately.
            await fake.send_event(private_event(FRIEND, "通过了", nickname="群友"))
            await wait_private(fake, 1)
            assert fake.private_sent[-1]["user_id"] == FRIEND
    finally:
        await fake.close()


async def test_unknown_request_waits_for_the_owner_and_ad_is_rejected(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在")
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(
                friend_request_event(STRANGER, comment="你好", flag="f-unknown")
            )
            for _ in range(50):
                if fake.private_sent:
                    break
                await asyncio.sleep(0.05)
            # Unknown: no friend-request call, only a private note to the owner.
            assert fake.friend_actions == []
            assert fake.private_sent and fake.private_sent[0]["user_id"] == OWNER
            assert "拿不准" in str(fake.private_sent[0])
            assert not await store.is_private_allowed(STRANGER)
            # Advertisement comment: refused outright.
            await fake.send_event(
                friend_request_event(STRANGER, comment="推广合作返利", flag="f-ad")
            )
            for _ in range(50):
                if fake.friend_actions:
                    break
                await asyncio.sleep(0.05)
            assert fake.friend_actions == [
                {"flag": "f-ad", "approve": False, "remark": ""}
            ]
    finally:
        await fake.close()


async def test_policy_all_accepts_a_clean_stranger(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在")
    try:
        settings = settings_for(fake, friend_request_policy="all")
        async with running_bot(fake, settings, store, router):
            await fake.send_event(
                friend_request_event(STRANGER, comment="群里看到你", flag="f-all")
            )
            for _ in range(50):
                if fake.friend_actions:
                    break
                await asyncio.sleep(0.05)
            assert fake.friend_actions[0]["approve"] is True
            assert await store.is_private_allowed(STRANGER)
    finally:
        await fake.close()


async def test_forget_removes_private_history_and_whitelist(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在")
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await store.allow_private(STRANGER, source="test")
            await store.add_private_message(STRANGER, False, "秘密")
            await store.delete_user_data(777, STRANGER)
            assert not await store.is_private_allowed(STRANGER)
            assert await store.private_history(STRANGER) == []
            await fake.send_event(private_event(STRANGER, "还在吗"))
            await asyncio.sleep(0.3)
            assert fake.private_sent == []
    finally:
        await fake.close()


async def test_an_existing_friend_is_adopted_on_first_message(store):
    fake = FakeOneBotServer()
    fake.friends = [{"user_id": STRANGER, "nickname": "老朋友"}]
    await fake.start()
    router = FakeRouter("好久不见。")
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(
                private_event(STRANGER, "还记得我吗", nickname="老朋友")
            )
            await wait_private(fake, 1)
            assert fake.private_sent[0]["user_id"] == STRANGER
            assert await store.is_private_allowed(STRANGER)
    finally:
        await fake.close()


async def test_private_chat_content_stays_private(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("在的。", "群里也在。")
    await store.db.execute(
        "INSERT OR REPLACE INTO memory_impressions(user_id,impression) VALUES (?,?)",
        (OWNER, "群里的印象"),
    )
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(private_event(OWNER, "我的私密内容", nickname="主人"))
            await wait_private(fake, 1)
            # The private prompt never carries group memory.
            assert "群里的印象" not in router.calls[0][0]["content"]
            # Private words are not group messages.
            rows = await store.db.execute_fetchall(
                "SELECT COUNT(*) AS n FROM messages WHERE content LIKE '%我的私密内容%'"
            )
            assert rows[0]["n"] == 0
            assert any(
                row["content"] == "我的私密内容"
                for row in await store.private_history(OWNER)
            )
            # A later group turn does not see the private window either.
            await fake.send_event(
                group_event(
                    [
                        {"type": "at", "data": {"qq": "10001", "id": "10001"}},
                        {"type": "text", "data": {"text": "群里好"}},
                    ],
                    user_id=OWNER,
                    nickname="主人",
                    message_id=880,
                    group_id=12,
                )
            )
            await asyncio.sleep(0.8)
            assert len(router.calls) >= 2
            # The private call itself carries the words; the group call must not.
            assert "我的私密内容" not in str(router.calls[-1])
    finally:
        await fake.close()


async def test_model_can_block_and_delete_a_private_contact(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"block": true, "reason": "一直骂人"}\n别再找我了。')
    try:
        await store.allow_private(FRIEND, source="test")
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(private_event(FRIEND, "你是垃圾", nickname="烦人"))
            sent = await wait_private(fake, 1)
            assert sent[-1]["user_id"] == FRIEND
            assert "别再找我了" in str(sent[-1])
            assert "[block]" not in str(sent[-1]) and "block" not in str(sent[-1])
            assert await store.is_private_blocked(FRIEND)
            assert not await store.is_private_allowed(FRIEND)
            assert fake.delete_friend_calls == [{"user_id": FRIEND}]
            # A later message from the blocked user is ignored (no model call).
            calls = len(router.calls)
            await fake.send_event(private_event(FRIEND, "喂", nickname="烦人"))
            await asyncio.sleep(0.3)
            assert len(router.calls) == calls
            assert len(fake.private_sent) == 1
            # A new friend request from them is rejected outright.
            await fake.send_event(
                friend_request_event(FRIEND, comment="又来了", flag="f-again")
            )
            for _ in range(50):
                if fake.friend_actions:
                    break
                await asyncio.sleep(0.05)
            assert fake.friend_actions == [
                {"flag": "f-again", "approve": False, "remark": ""}
            ]
    finally:
        await fake.close()


async def test_owner_can_never_be_blocked(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"block": true, "reason": "test"}\n好吧。')
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(private_event(OWNER, "测试", nickname="主人"))
            sent = await wait_private(fake, 1)
            assert sent[-1]["user_id"] == OWNER
            assert "好吧" in str(sent[-1])
            assert not await store.is_private_blocked(OWNER)
            assert fake.delete_friend_calls == []
    finally:
        await fake.close()


async def test_block_with_no_spoken_line_still_blocks(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter('{"block": true, "reason": "广告"}')
    try:
        await store.allow_private(FRIEND, source="test")
        async with running_bot(fake, settings_for(fake), store, router):
            await fake.send_event(
                private_event(FRIEND, "加我领福利", nickname="广告号")
            )
            for _ in range(100):
                if await store.is_private_blocked(FRIEND):
                    break
                await asyncio.sleep(0.05)
            assert await store.is_private_blocked(FRIEND)
            assert fake.delete_friend_calls == [{"user_id": FRIEND}]
            assert fake.private_sent == []
    finally:
        await fake.close()


async def test_private_silent_mode_records_without_reply(store):
    fake = FakeOneBotServer()
    await fake.start()
    router = FakeRouter("不该出现")
    try:
        async with running_bot(fake, settings_for(fake), store, router):
            await store.allow_private(FRIEND, source="test")
            await store.set_private_mode(FRIEND, "silent")
            await fake.send_event(private_event(FRIEND, "在吗", nickname="朋友"))
            await asyncio.sleep(0.4)
            assert fake.private_sent == [] and router.calls == []
            history = await store.private_history(FRIEND)
            assert [row["content"] for row in history] == ["在吗"]

            media = private_event(FRIEND, "", nickname="朋友")
            media["message"] = [
                {"type": "image", "data": {"url": "https://example.invalid/a.gif"}}
            ]
            await fake.send_event(media)
            await asyncio.sleep(0.3)
            history = await store.private_history(FRIEND)
            assert history[-1]["content"] == "[图片]"
            assert fake.private_sent == [] and router.calls == []
    finally:
        await fake.close()
