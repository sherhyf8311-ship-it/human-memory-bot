"""Social decision layer: floor, interaction state, risk, feedback, parser."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.memory.db import Store
from app.prompts import build_speak_messages, parse_speak_answer
from app.social import (
    Floor,
    InteractionState,
    RiskFeatures,
    action_utility,
    deterministic_wait_ms,
    feedback_probability,
    infer_floor,
    nightly_feedback_update,
    risk_features,
    risk_route,
    risk_score,
    tokens,
    updated_action_bias,
)
from tests.helpers import make_settings


def msg(uid: int, text: str, *, ts: int = 1000, at: bool = False, reply_bot: bool = False, nickname: str = ""):
    return SimpleNamespace(
        user_id=uid,
        nickname=nickname or f"u{uid}",
        text=text,
        ts=ts,
        db_id=uid,
        message_id=uid,
        is_at_bot=at,
        is_reply_to_bot=reply_bot,
        is_bot=False,
        reply_id=None,
    )


def test_floor_at_reply_and_topic_shift():
    now = 2000
    msgs = [
        msg(1, "今天天气不错", ts=1990),
        msg(2, "明天去爬山吗", ts=1995),
        msg(2, "明天去爬山吗？", ts=1995, at=True, nickname="甲"),
    ]
    floor = infer_floor(msgs, now=now, bot_id=99, bot_names=["小助手"])
    assert floor.addressee == "bot"
    assert floor.bot_role == "addressed"
    assert floor.speaker == "甲"
    assert floor.confidence >= 0.5
    assert floor.open_question is True
    assert "甲" in floor.active_participants
    # A completely different topic is far away from the previous one.
    prev = tokens("今天天气不错")
    cur = tokens("明天去爬山吗")
    assert tokens("明天去爬山吗") != prev
    # Reply-to-bot also resolves the bot as addressee.
    f2 = infer_floor(
        [msg(1, "好的", ts=100, reply_bot=True)],
        now=200,
        bot_id=99,
        bot_names=["小助手"],
    )
    assert f2.addressee == "bot" and f2.bot_role == "replied"
    # No signal -> unknown addressee, observer role.
    f3 = infer_floor([msg(1, "随便说说", ts=100)], now=200)
    assert f3.addressee == "unknown" and f3.bot_role == "observer"
    # Speaker known gives at least 0.5 confidence per spec.
    assert f3.confidence >= 0.5


async def test_interaction_state_leaky_update_and_prompt(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        from app.social import load_interaction_state, update_interaction_state

        state = await update_interaction_state(
            store, 111, [msg(1, "小助手在吗", at=True, ts=1000)], now=1000, bot_names=["小助手"]
        )
        assert isinstance(state, InteractionState)
        assert state.engagement == 1.0
        assert state.updated_at == 1000
        loaded = await load_interaction_state(store, 111, 1000)
        assert loaded.engagement == 1.0
        # Half a half-life later with zero engagement: value halves.
        state2 = await update_interaction_state(
            store, 111, [msg(1, "普通聊天", ts=1300)], now=1300, bot_names=["小助手"]
        )
        assert 0.4 < state2.engagement < 0.6
        text = state2.prompt_text()
        assert "engagement=" in text and "建议语气=" in text
    finally:
        await store.close()


def test_leaky_formula_clamps():
    from app.social import update_leaky

    assert update_leaky(0.8, 0.0, 300, 300) == pytest.approx(0.4)
    assert update_leaky(2.0, 5.0, 0, 300) == 1.0
    assert update_leaky(-1.0, -3.0, 100, 0) == 0.0


async def test_risk_score_and_budget_route(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        floor = Floor(confidence=0.5, addressee="unknown")
        state = InteractionState(engagement=0.5, tension=0.2, energy=0.5)
        feats = risk_features(floor, state, "我的密码是多少")
        assert feats.ambiguity == pytest.approx(0.5)
        assert feats.sensitive == 1.0
        assert feats.target_ambiguous == 1.0
        expected = 0.18 * 0.5 + 0.16 * 0 + 0.16 * 1 + 0.14 * 0 + 0.14 * 0 + 0.12 * 0.2 + 0.10 * 1
        assert risk_score(feats) == pytest.approx(expected)
        # Budget: 5% of turns can get a strong-model check.
        allowed = []
        for i in range(30):
            ok = await risk_route(store, 0.9, now=1000 + i)
            allowed.append(ok)
        # turns=30 -> floor(0.05*30)=1 allowed in the first 30 turns
        assert sum(allowed) == 1
        assert allowed[19] is True
        # Low risk never consumes budget.
        low = await risk_route(store, 0.1, now=2000)
        assert low is False
    finally:
        await store.close()


def test_wait_utility_and_feedback_math():
    assert 600 <= deterministic_wait_ms("candidate-1") <= 8000
    assert deterministic_wait_ms("candidate-1") == deterministic_wait_ms("candidate-1")
    assert action_utility(1.0, 0.0, 0.0, 0.0) == 1.0
    assert action_utility(0.2, 1.0, 1.0, 1.0) == pytest.approx(-1.6)
    assert feedback_probability(0, 0) == 0.5
    assert updated_action_bias(0.0, 0, 0) == 0.0
    assert updated_action_bias(0.0, 100, 100) == pytest.approx(0.0096, abs=1e-4)
    assert updated_action_bias(0.0, 1000, 0) == pytest.approx(-0.00996, abs=1e-4)
    assert updated_action_bias(0.095, 1000, 1000) == pytest.approx(0.10)
    assert updated_action_bias(-0.095, 1000, 0) == pytest.approx(-0.10)


async def test_nightly_feedback_update(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        now = 123456
        rows = [
            ("m1", "1", "answer", 1, 0, 0, 0, 0),
            ("m2", "1", "answer", 1, 0, 1, 0, 0),
            ("m3", "1", "answer", 0, 1, 0, 0, 0),
            ("m4", "1", "ack", 1, 0, 0, 1, 0),
        ]
        for r in rows:
            await store.db.execute(
                "INSERT INTO feedback_events(message_id,group_id,action,reply,ignored,corrected,negative,emoji,observed_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (*r, now),
            )
        await store.db.commit()
        n = await nightly_feedback_update(store)
        assert n == 2
        got = await store.db.execute_fetchall(
            "SELECT action,n,y,b FROM action_feedback WHERE group_id='1' ORDER BY action"
        )
        by = {row[0]: (row[1], row[2], row[3]) for row in got}
        assert by["answer"][0] == 3 and by["answer"][1] == 1
        assert by["ack"][0] == 1 and by["ack"][1] == 0
    finally:
        await store.close()


def test_parse_social_decision_fields():
    raw = (
        '{"speak": true, "timing": "wait", "act": "ack", "target": "张三", '
        '"stance": "agree", "face_risk": 0.2, "confidence": 0.8}\n好的。'
    )
    answer = parse_speak_answer(raw, bot_name="小助手", max_chars=100)
    assert answer.speak and answer.timing == "wait" and answer.act == "ack"
    assert answer.target == "张三" and answer.stance == "agree"
    assert answer.face_risk == pytest.approx(0.2)
    assert answer.confidence == pytest.approx(0.8)
    assert answer.bodies == ["好的。"]
    # Old header without the new fields falls back to safe defaults.
    old = parse_speak_answer('{"speak": true}\n好呀。', bot_name="小助手", max_chars=100)
    assert old.timing == "now" and old.act == "answer" and old.stance == "neutral"
    # Invalid enum/numbers are sanitized, never raise.
    bad = parse_speak_answer(
        '{"speak": true, "timing": "later", "act": "dance", "stance": "maybe", '
        '"face_risk": "x", "confidence": 9}\n嗯。',
        bot_name="小助手",
        max_chars=100,
    )
    assert bad.timing == "now" and bad.act == "answer" and bad.stance == "neutral"
    assert bad.face_risk == 0.0 and bad.confidence == 1.0


def test_build_speak_messages_includes_social_blocks():
    from zoneinfo import ZoneInfo

    messages = build_speak_messages(
        persona="你是群友。",
        settings=make_settings(),
        group_id=1,
        burst_text="a: 在吗",
        directed=True,
        profile_facts=[],
        profile_summary="",
        speaker="a",
        group_notes=[],
        recent=[],
        tz=ZoneInfo("Asia/Shanghai"),
        social_floor="【会话地板】x",
        social_state="【互动状态】y",
        social_risk="【高社交风险回合】z",
    )
    joined = "\n".join(str(m.get("content") or "") for m in messages)
    assert "【会话地板】x" in joined
    assert "【互动状态】y" in joined
    assert "【高社交风险回合】z" in joined
    assert '"timing"' in messages[0]["content"]




def test_memory_boundary_score_fuzzy_time_and_metrics():
    from app.social import (
        decision_metrics,
        fuzzy_time,
        mcnemar_p_value,
        memory_allowed,
        memory_score,
        reconsolidate,
    )
    rec = {"source_scope": "group", "disclosure_scope": "group", "origin_group_id": 7, "witnessed_by": [42]}
    assert memory_allowed(rec, requester_id=42, group_id=7) is True
    assert memory_allowed(rec, requester_id=43, group_id=7) is False
    assert memory_allowed(rec, requester_id=42, group_id=8) is False
    assert memory_allowed({"source_scope": "public", "disclosure_scope": "public"}, requester_id=9, group_id=8) is True
    assert memory_allowed({"source_scope": "private", "disclosure_scope": "owner"}, requester_id=9, group_id=8, owner_ids=[1]) is False
    assert memory_allowed({"source_scope": "private", "disclosure_scope": "owner"}, requester_id=1, group_id=8, owner_ids=[1]) is True
    assert memory_score(vector=1, keyword=1, graph=1, salience=1, person=1, relation=1, age_seconds=0) == pytest.approx(1.0)
    assert memory_score(vector=0, keyword=0, graph=0, salience=0, person=0, relation=0, age_seconds=0) == pytest.approx(0.20)
    assert fuzzy_time(100, 0.9, 1797000000).count("-") == 2
    assert fuzzy_time(100, 0.7, 1797000000).count("-") == 1
    assert fuzzy_time(100, 0.5, 1797000000) == ""
    assert reconsolidate(0.98, 0.8) == pytest.approx(1.0)
    assert reconsolidate(0.5, 0.8) == pytest.approx(0.524)
    rows = [
        {"gold": {"should_speak": False, "invited": False}, "pred": {"should_speak": True, "target_ok": True, "boundary_ok": True, "cost_tokens": 10}},
        {"gold": {"should_speak": True, "invited": True, "repair": True}, "pred": {"should_speak": False, "repaired": False}},
        {"gold": {"should_speak": True, "invited": True}, "pred": {"should_speak": True, "target_ok": False, "expired": True, "boundary_ok": False, "cost_tokens": 20}},
    ]
    m = decision_metrics(rows)
    assert m["wrong_interrupt_rate"] == pytest.approx(0.5)
    assert m["missed_invite_rate"] == pytest.approx(0.5)
    assert m["target_error_rate"] == pytest.approx(0.5)
    assert m["expired_reply_rate"] == pytest.approx(0.5)
    assert m["repair_success_rate"] == 0.0
    assert m["memory_boundary_violation_rate"] == pytest.approx(0.5)
    assert m["cost_per_1k_messages"] == pytest.approx(10000.0)
    assert mcnemar_p_value(0, 0) == 1.0
    assert 0 <= mcnemar_p_value(3, 1) <= 1
