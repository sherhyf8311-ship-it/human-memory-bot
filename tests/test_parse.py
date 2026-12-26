from __future__ import annotations

from app.memory.parse import (
    merge_facts,
    parse_json_object,
    sanitize_facts,
)
from app.prompts import clean_reply, has_bad_phrase


def test_parse_json_with_fence_and_prose():
    text = """好的，结果如下：
```json
{"facts":[{"key":"职业","value":"大学生","confidence":0.9}],"summary":"一名大学生"}
```"""
    parsed = parse_json_object(text)
    assert parsed is not None
    facts, summary = parsed
    assert facts[0]["key"] == "职业"
    assert summary == "一名大学生"


def test_parse_invalid_json():
    assert parse_json_object("今天天气不错") is None
    assert parse_json_object('{"facts": [') is None


def test_merge_facts_prefers_newer_confidence():
    merged = merge_facts(
        [{"key": "职业", "value": "高中生", "confidence": 0.8}],
        [
            {"key": "职业", "value": "大学生", "confidence": 0.9},
            {"key": "爱好", "value": "篮球", "confidence": 0.7},
        ],
        max_facts=10,
    )
    by_key = {item["key"]: item["value"] for item in merged}
    assert by_key["职业"] == "大学生"
    assert by_key["爱好"] == "篮球"


def test_merge_facts_respects_limit():
    merged = merge_facts(
        [],
        [
            {"key": f"k{i}", "value": f"v{i}", "confidence": 0.5 + i / 100}
            for i in range(5)
        ],
        max_facts=2,
    )
    assert len(merged) == 2


def test_sanitize_drops_sensitive_data():
    facts = [
        {"key": "职业", "value": "大学生", "confidence": 0.9},
        {"key": "手机号", "value": "13800138000", "confidence": 0.9},
        {"key": "备注", "value": "电话 13900139000", "confidence": 0.9},
    ]
    cleaned = sanitize_facts(facts)
    assert [item["key"] for item in cleaned] == ["职业"]


def test_clean_reply():
    assert clean_reply("小助手：**你好**", 100, "小助手") == "你好"
    assert clean_reply("```\n回复：今天不错\n```", 100, "小助手") == "今天不错"
    long = "一" * 50 + "。" + "二" * 50
    cleaned = clean_reply(long, 30, "小助手")
    assert len(cleaned) <= 30


def test_bad_phrase_detection():
    assert has_bad_phrase("作为AI，我不能回答") is True
    assert has_bad_phrase("今天去吃火锅") is False
