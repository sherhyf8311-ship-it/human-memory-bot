from __future__ import annotations

import random

from app.onebot import IncomingMessage
from app.trigger import TriggerDecision, decide
from tests.helpers import make_settings


def make_message(**overrides) -> IncomingMessage:
    base = dict(
        db_id=1,
        message_id=1,
        group_id=123,
        user_id=1001,
        nickname="张三",
        text="你好呀今天天气不错",
        ts=1000,
        is_at_bot=False,
        is_reply_to_bot=False,
        is_bot=False,
        raw={},
    )
    base.update(overrides)
    return IncomingMessage(**base)


def test_mention_wins(settings):
    msg = make_message(is_at_bot=True)
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.MENTION


def test_reply_to_bot(settings):
    msg = make_message(is_reply_to_bot=True)
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.REPLY


def test_alias(settings):
    msg = make_message(text="小助手在吗")
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.ALIAS


def test_commands_are_not_chat(settings):
    msg = make_message(text="/help")
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.NONE


def test_random_respects_gap(settings):
    tuned = make_settings(reply_random_prob=1.0, random_reply_min_gap_seconds=120)
    msg = make_message()
    assert (
        decide(msg, tuned, now=1000.0, last_bot_ts=950, rng=random.Random(1))
        == TriggerDecision.NONE
    )


def test_random_chime_in(settings):
    tuned = make_settings(reply_random_prob=1.0, random_reply_min_gap_seconds=0)
    msg = make_message()
    assert (
        decide(msg, tuned, now=1000.0, last_bot_ts=0, rng=random.Random(1))
        == TriggerDecision.RANDOM
    )


def test_short_message_not_random(settings):
    tuned = make_settings(reply_random_prob=1.0, random_reply_min_gap_seconds=0)
    msg = make_message(text="哈哈")
    assert (
        decide(msg, tuned, now=1000.0, last_bot_ts=0, rng=random.Random(1))
        == TriggerDecision.NONE
    )


def test_bot_message_ignored(settings):
    msg = make_message(is_bot=True, is_at_bot=True)
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.NONE


def test_question_gets_higher_priority(settings):
    tuned = make_settings(
        reply_question_prob=1.0,
        reply_keyword_prob=0.0,
        reply_random_prob=0.0,
        random_reply_min_gap_seconds=0,
    )
    msg = make_message(text="你今天怎么这么晚睡？")
    assert (
        decide(msg, tuned, now=1000.0, last_bot_ts=0, rng=random.Random(1))
        == TriggerDecision.QUESTION
    )


def test_keyword_gets_selective_reply(settings):
    tuned = make_settings(
        reply_question_prob=0.0,
        reply_keyword_prob=1.0,
        reply_random_prob=0.0,
        random_reply_min_gap_seconds=0,
        reply_keywords="测试词",
    )
    msg = make_message(text="测试词真好看")
    assert (
        decide(msg, tuned, now=1000.0, last_bot_ts=0, rng=random.Random(1))
        == TriggerDecision.KEYWORD
    )


def test_blocked_content_never_replies(settings):
    msg = make_message(text="开盒他的真实身份", is_at_bot=True)
    assert decide(msg, settings, now=1000.0, last_bot_ts=0) == TriggerDecision.NONE
