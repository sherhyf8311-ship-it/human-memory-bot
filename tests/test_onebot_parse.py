from __future__ import annotations

from app.onebot import OneBotError, parse_group_message, parse_poke_event


def event(message) -> dict:
    return {
        "post_type": "message",
        "message_type": "group",
        "sub_type": "normal",
        "time": 1760000000,
        "self_id": 10001,
        "message_id": 10001,
        "group_id": 123456,
        "user_id": 10002,
        "sender": {"user_id": 10002, "nickname": "张三", "card": ""},
        "message": message,
        "raw_message": "ignored",
    }


async def test_parse_cq_string_event(store):
    msg = await parse_group_message(
        event("[CQ:reply,id=555][CQ:at,qq=10001] 你好"), 10001, store
    )
    assert msg is not None
    assert msg.is_at_bot is True
    assert msg.text == "你好"
    assert msg.is_reply_to_bot is False


async def test_parse_cq_at_all_is_not_bot(store):
    msg = await parse_group_message(event("[CQ:at,qq=all] 大家好"), 10001, store)
    assert msg is not None
    assert msg.is_at_bot is False
    assert msg.text == "大家好"


def test_parse_poke_notify():
    poke = parse_poke_event(
        {
            "post_type": "notice",
            "notice_type": "notify",
            "sub_type": "poke",
            "group_id": 1,
            "user_id": 2,
            "target_id": 3,
            "time": 100,
        }
    )
    assert poke is not None
    assert (poke.group_id, poke.user_id, poke.target_id) == (1, 2, 3)


def test_parse_poke_direct_type():
    poke = parse_poke_event(
        {
            "post_type": "notice",
            "notice_type": "poke",
            "group_id": 1,
            "user_id": 2,
            "target_id": 3,
            "time": 100,
        }
    )
    assert poke is not None
    assert poke.target_id == 3


def test_parse_poke_ignores_other_notices():
    assert (
        parse_poke_event(
            {
                "post_type": "notice",
                "notice_type": "notify",
                "sub_type": "lucky_king",
                "group_id": 1,
                "user_id": 2,
                "target_id": 3,
            }
        )
        is None
    )
    assert (
        parse_poke_event(
            {
                "post_type": "notice",
                "notice_type": "notify",
                "sub_type": "poke",
                "group_id": 1,
                "user_id": 2,
            }
        )
        is None
    )


async def test_parse_array_with_image_url(store):
    msg = await parse_group_message(
        event(
            [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 看图"}},
                {
                    "type": "image",
                    "data": {"file": "a.png", "url": "https://example.com/a.png"},
                },
            ]
        ),
        10001,
        store,
    )
    assert msg is not None
    assert msg.images == ["https://example.com/a.png"]


async def test_parse_array_with_image(store):
    msg = await parse_group_message(
        event(
            [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " 看图"}},
                {"type": "image", "data": {"file": "a.png"}},
            ]
        ),
        10001,
        store,
    )
    assert msg is not None
    assert msg.is_at_bot is True
    assert msg.text == "看图[图片]"


async def test_parse_keeps_card_and_account_nickname_separately(store):
    evt = event([{"type": "text", "data": {"text": "在吗"}}])
    evt["sender"] = {"user_id": 10002, "nickname": "阿三", "card": "三号选手"}
    msg = await parse_group_message(evt, 10001, store)
    assert msg is not None
    # The card is what the group sees…
    assert msg.nickname == "三号选手"
    assert msg.card == "三号选手"
    # …but the account nickname behind the same QQ number is kept too.
    assert msg.qq_nickname == "阿三"


async def test_parse_without_card_uses_the_account_nickname(store):
    msg = await parse_group_message(
        event([{"type": "text", "data": {"text": "在吗"}}]), 10001, store
    )
    assert msg is not None
    assert msg.nickname == "张三"
    assert msg.card == ""
    assert msg.qq_nickname == "张三"


class FakeForwardClient:
    def __init__(self, data: dict):
        self.data = data

    async def get_forward_msg(self, forward_id):
        item = self.data.get(str(forward_id))
        if item is None:
            raise OneBotError("no such forward")
        return item


def forward_event() -> dict:
    return event([{"type": "forward", "data": {"id": "abc"}}])


async def test_forward_expands_via_api(store):
    client = FakeForwardClient(
        {
            "abc": {
                "messages": [
                    {
                        "content": [{"type": "text", "data": {"text": "早上好"}}],
                        "sender": {"user_id": 2001, "nickname": "李四"},
                        "time": 1760000000,
                    },
                    {
                        "content": [{"type": "text", "data": {"text": "晚上好"}}],
                        "sender": {"user_id": 2002, "nickname": "王五"},
                    },
                ]
            }
        }
    )
    msg = await parse_group_message(
        forward_event(), 10001, store, client=client
    )
    assert msg is not None
    for piece in ("李四", "早上好", "王五", "晚上好", "[聊天记录 2条]"):
        assert piece in msg.text


async def test_forward_no_client_placeholder(store):
    msg = await parse_group_message(forward_event(), 10001, store)
    assert msg is not None
    assert msg.text == "[聊天记录]"


async def test_forward_api_failure_placeholder(store):
    client = FakeForwardClient({})
    msg = await parse_group_message(
        forward_event(), 10001, store, client=client
    )
    assert msg is not None
    assert msg.text == "[聊天记录]"


async def test_forward_cq_string_path(store):
    client = FakeForwardClient(
        {
            "abc": {
                "messages": [
                    {
                        "content": [{"type": "text", "data": {"text": "早上好"}}],
                        "sender": {"user_id": 2001, "nickname": "李四"},
                    }
                ]
            }
        }
    )
    msg = await parse_group_message(
        event("[CQ:forward,id=abc]"), 10001, store, client=client
    )
    assert msg is not None
    assert "李四" in msg.text


async def test_forward_nested(store):
    client = FakeForwardClient(
        {
            "abc": {
                "messages": [
                    {
                        "content": [{"type": "forward", "data": {"id": "inner"}}],
                        "sender": {"user_id": 2001, "nickname": "李四"},
                    }
                ]
            },
            "inner": {
                "messages": [
                    {
                        "content": [{"type": "text", "data": {"text": "深层内容"}}],
                        "sender": {"user_id": 2003, "nickname": "赵六"},
                    }
                ]
            },
        }
    )
    msg = await parse_group_message(
        forward_event(), 10001, store, client=client
    )
    assert msg is not None
    assert "赵六" in msg.text
    assert "深层内容" in msg.text
