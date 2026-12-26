from __future__ import annotations

import asyncio
import json
import time

from app.prompts import parse_speak_answer


def parse(raw: str, *, max_chars: int = 80):
    return parse_speak_answer(raw, bot_name="小助手", max_chars=max_chars)


def test_json_decision_then_lines():
    answer = parse('{"speak": true, "reason": "有人问我"}\n在呢。\n月亮刚出来。')
    assert answer.speak is True
    assert answer.reason == "有人问我"
    assert answer.bodies == ["在呢。", "月亮刚出来。"]


def test_declining_costs_nothing():
    answer = parse('{"speak": false, "reason": "别人在私聊"}')
    assert answer.speak is False
    assert answer.bodies == []


def test_decline_with_stray_text_still_declines():
    answer = parse('{"speak": false, "reason": "在发通知"}\n（心里想着，不用插嘴）')
    assert answer.speak is False


def test_answer_in_a_code_fence():
    answer = parse('```\n{"speak": true}\n好呀\n```')
    assert answer.speak is True
    assert answer.bodies == ["好呀"]


def test_json_and_text_on_one_line():
    answer = parse('{"speak": true} 好呀，那我也去。')
    assert answer.speak is True
    assert answer.bodies == ["好呀，那我也去。"]


def test_plain_prose_is_treated_as_speech():
    # Older models and the retry path answer without the JSON header.
    answer = parse("嗯……听起来不错。\n算我一个。")
    assert answer.speak is True
    assert answer.bodies == ["嗯……听起来不错。", "算我一个。"]


def test_long_lines_are_trimmed_to_bubble_size():
    answer = parse('{"speak": true}\n' + "很长的一句话" * 40, max_chars=30)
    assert answer.speak is True
    assert len(answer.bodies) == 1
    assert len(answer.bodies[0]) <= 30


def test_bad_phrases_are_dropped_per_line():
    answer = parse('{"speak": true}\n作为AI，我不能回答。\n月亮很好看。')
    assert answer.bodies == ["月亮很好看。"]


def test_empty_answer_does_not_speak():
    assert parse("").speak is False
    assert parse('{"speak": true}').bodies == []
    assert parse('{"speak": true}').speak is True


# ---------- follow-up detection (reply_to_me) ----------


def test_parse_speak_answer_reads_reply_to_me():
    from app.prompts import parse_speak_answer

    answer = parse_speak_answer(
        '{"speak": false, "reply_to_me": true, "reason": "在回应我"}\n不说了',
        bot_name="小助手",
        max_chars=80,
    )
    assert answer.speak is False
    assert answer.reply_to_me is True

    answer = parse_speak_answer(
        '{"speak": true, "reason": "接话"}\n好呀。',
        bot_name="小助手",
        max_chars=80,
    )
    assert answer.reply_to_me is False

    answer = parse_speak_answer(
        '{"speak": false, "reply_to_me": "true", "reason": "标记为字符串"}',
        bot_name="小助手",
        max_chars=80,
    )
    assert answer.reply_to_me is True


def test_decision_rules_ask_for_the_followup_flag():
    from app.prompts import DECISION_RULES

    assert "reply_to_me" in DECISION_RULES
    assert "回应你刚才说的话" in DECISION_RULES


def test_relationship_rule_is_in_the_rules():
    from app.prompts import DECISION_RULES

    assert "X 和 Y 是什么关系" in DECISION_RULES
    assert "同一个人" in DECISION_RULES


def test_voice_marker_is_read_and_stripped():
    answer = parse('{"speak": true}\n[语音] 杂口杂口……这样？')
    assert answer.voice is True
    assert answer.bodies == ["杂口杂口……这样？"]
    plain = parse('{"speak": true}\n杂口杂口。')
    assert plain.voice is False
    assert plain.bodies == ["杂口杂口。"]
    # A marker-only line leaves nothing to say in text.
    lone = parse('{"speak": true}\n[语音]')
    assert lone.bodies == []


def test_private_reply_block_header():
    from app.prompts import parse_private_reply

    got = parse_private_reply('{"block": true, "reason": "骂人"}\n别再来了。')
    assert got.block is True and got.reason == "骂人" and got.text == "别再来了。"
    got = parse_private_reply('{"block": true}')
    assert got.block is True and got.text == ""
    plain = parse_private_reply("在的。")
    assert plain.block is False and plain.text == "在的。"
    # Not a block decision: left alone as plain text.
    other = parse_private_reply('{"block": false}\n在的。')
    assert other.block is False
