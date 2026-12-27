"""Deterministic social decision layer (floor, interaction state, risk, feedback).

Implements the fixed specification: every quantity is deterministic and
computable from observable state, with no model call of its own.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

FLOOR_WINDOW_SECONDS = 30
TOPIC_SHIFT_THRESHOLD = 0.70
CANDIDATE_TIMEOUT_SECONDS = 30
MEMORY_SCORE_THRESHOLD = 0.35
MEMORY_MAX_ITEMS = 8
MEMORY_MIN_CONFIDENCE = 0.65
ACTION_UTILITY_THRESHOLD = 0.15
RISK_THRESHOLD = 0.65
RISK_BUDGET_RATIO = 0.05
FEEDBACK_STEP = 0.02
FEEDBACK_BIAS_BOUND = 0.10
WAIT_MIN_MS = 600
WAIT_MAX_MS = 8000
ENGAGEMENT_HALF_LIFE = 300.0
TENSION_HALF_LIFE = 600.0
ENERGY_HALF_LIFE = 120.0
INITIAL_ENGAGEMENT = 0.5
INITIAL_TENSION = 0.2
INITIAL_ENERGY = 0.5

ACTIONS = ("pass", "ack", "support", "answer", "ask", "repair")
STANCES = ("agree", "neutral", "disagree", "uncertain")
TIMINGS = ("now", "wait", "cancel")

_QUESTION_RE = re.compile(
    r"[?？]|吗\s*$|呢\s*$|怎么|为什么|什么|哪|谁|多少|是不是|能不能|有没有|可不可以|要不要"
)
_NEGATIVE_RE = re.compile(
    r"滚|傻[逼比]|蠢|垃圾|废物|闭嘴|烦死|恶心|讨厌|恨|生气|气死|无语|胡说|放屁|"
    r"错[了的]?|不是的|更正|别乱说|别说了|不想听|吵死"
)
_SENSITIVE_RE = re.compile(
    r"密码|账号|身份证|住址|手机号|电话|真名|本名|开盒|隐私|保密|不许说|别告诉|"
    r"健康|病情|恋爱|暗恋|表白|工资|收入|转账|红包|家庭|家人|性取向"
)
_COMMITMENT_RE = re.compile(
    r"答应|承诺|约好|说好|记得提醒|提醒我|别忘了|回头我|等会我|待会我|改天我|"
    r"明天我|下周我|考完我|下次我"
)
_WORD_RE = re.compile(r"[a-z0-9_]{2,}|[\u3400-\u9fff]+")
_STOP = set("的了是在我你他她它们这那有和就都也很不没要会能想说道去来做看听给把被让着过吗呢吧啊呀嘛哦嗯")


@dataclass
class Floor:
    speaker: str = "unknown"
    addressee: str = "unknown"
    active_participants: list[str] = field(default_factory=list)
    bot_role: str = "observer"
    open_question: bool = False
    topic_shift: float = 0.0
    confidence: float = 0.0

    def prompt_text(self) -> str:
        return (
            "【会话地板】（规则推断，仅作参考）\n"
            f"发言者={self.speaker}；对象={self.addressee}；"
            f"活跃参与者={','.join(self.active_participants[:8]) or '无'}；"
            f"你的角色={self.bot_role}；开放问题={'是' if self.open_question else '否'}；"
            f"话题切换度={self.topic_shift:.2f}；置信度={self.confidence:.2f}"
        )


@dataclass
class InteractionState:
    engagement: float = INITIAL_ENGAGEMENT
    tension: float = INITIAL_TENSION
    energy: float = INITIAL_ENERGY
    unfinished: list[int] = field(default_factory=list)
    pending_repairs: list[str] = field(default_factory=list)
    updated_at: int = 0

    def prompt_text(self) -> str:
        if self.tension >= 0.7:
            tone = "calm"
            initiative = 0
        elif self.engagement >= 0.6:
            tone = "brief" if self.energy >= 0.7 else "normal"
            initiative = 1
        else:
            tone = "brief" if self.energy >= 0.7 else "normal"
            initiative = 0
        return (
            "【互动状态】（只作语气/分寸参考，不要直接说出来）\n"
            f"engagement={self.engagement:.2f}；tension={self.tension:.2f}；"
            f"energy={self.energy:.2f}；建议语气={tone}；主动性={initiative}"
            + (
                f"；待修复={','.join(self.pending_repairs[:3])}"
                if self.pending_repairs
                else ""
            )
        )


@dataclass
class RiskFeatures:
    ambiguity: float = 0.0
    conflict: float = 0.0
    sensitive: float = 0.0
    commitment: float = 0.0
    fact_conflict: float = 0.0
    group_pressure: float = 0.0
    target_ambiguous: float = 0.0


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = lo
    if not math.isfinite(number):
        number = lo
    return max(lo, min(hi, number))


def tokens(text: str) -> set[str]:
    """Words and Chinese bigrams, used for topic-shift Jaccard distance."""
    value = str(text or "").casefold()
    out: set[str] = set()
    for word in _WORD_RE.findall(value):
        if word.isascii():
            out.add(word)
        else:
            chars = [ch for ch in word if ch not in _STOP]
            if len(chars) == 1:
                out.add(chars[0])
            else:
                out.update("".join(chars[i : i + 2]) for i in range(len(chars) - 1))
    return out


def _jaccard_distance(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return _clamp(1.0 - len(a & b) / len(union))


def _message_ts(msg: Any) -> int:
    try:
        return int(getattr(msg, "ts", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _is_human(msg: Any) -> bool:
    return not bool(getattr(msg, "is_bot", False))


def _display_name(msg: Any) -> str:
    name = str(getattr(msg, "nickname", "") or "").strip()
    if name:
        return name[:30]
    return str(getattr(msg, "user_id", "") or "unknown")


def infer_floor(
    messages: Sequence[Any],
    *,
    now: int | None = None,
    bot_id: int = 0,
    bot_names: Iterable[str] = (),
) -> Floor:
    """Deterministic floor estimate from the burst (spec §2)."""
    human = sorted(
        (m for m in messages if _is_human(m)),
        key=lambda m: (_message_ts(m), int(getattr(m, "db_id", 0) or 0)),
    )
    if not human:
        return Floor()
    now_ts = int(now if now is not None else time.time())
    last = human[-1]
    speaker = _display_name(last)
    names = [str(name).strip() for name in bot_names if str(name or "").strip()]
    text = str(getattr(last, "text", "") or "")

    x1 = 1.0 if getattr(last, "is_at_bot", False) else 0.0
    x2 = 1.0 if getattr(last, "is_reply_to_bot", False) else 0.0
    mentioned = any(name and name in text for name in names)
    previous = human[-2] if len(human) > 1 else None
    x3 = 1.0 if _QUESTION_RE.search(text) and mentioned else 0.0
    x4 = (
        1.0
        if previous is not None
        and getattr(previous, "user_id", None) != getattr(last, "user_id", None)
        and now_ts - _message_ts(last) <= FLOOR_WINDOW_SECONDS
        else 0.0
    )
    if getattr(last, "reply_id", None) is not None and not x2:
        addressee = "unknown"
        confidence = 0.5
    elif x1 or x2 or mentioned:
        addressee = "bot"
        raw = 0.45 * x1 + 0.30 * x2 + 0.15 * x3 + 0.10 * x4
        confidence = max(raw, 0.5) if raw >= 0.30 else max(raw, 0.5)
        if 0.45 * x1 + 0.30 * x2 + 0.15 * x3 + 0.10 * x4 < 0.30:
            addressee = "unknown"
    else:
        addressee = "unknown"
        confidence = 0.5

    participants: list[str] = []
    for msg in reversed(human):
        if now_ts - _message_ts(msg) > FLOOR_WINDOW_SECONDS:
            continue
        label = _display_name(msg)
        if label not in participants:
            participants.append(label)
    participants.reverse()

    if x1:
        bot_role = "addressed"
    elif x2:
        bot_role = "replied"
    elif mentioned:
        bot_role = "named"
    else:
        bot_role = "observer"

    open_question = bool(_QUESTION_RE.search(text)) and not bool(
        getattr(last, "is_bot", False)
    )
    prev = human[-2] if len(human) > 1 else None
    topic_shift = (
        _jaccard_distance(tokens(text), tokens(str(getattr(prev, "text", "") or "")))
        if prev is not None
        else 0.0
    )
    return Floor(
        speaker=speaker,
        addressee=addressee,
        active_participants=participants,
        bot_role=bot_role,
        open_question=open_question,
        topic_shift=round(topic_shift, 4),
        confidence=round(_clamp(confidence), 4),
    )


def update_leaky(
    previous: float, observation: float, delta_seconds: float, half_life: float
) -> float:
    """x' = clip(2^(-Δ/h) * x + (1 - 2^(-Δ/h)) * r, 0, 1)."""
    if half_life <= 0:
        return _clamp(observation)
    decay = math.pow(2.0, -max(0.0, float(delta_seconds)) / float(half_life))
    return _clamp(decay * _clamp(previous) + (1.0 - decay) * _clamp(observation))


def _burst_observations(messages: Sequence[Any], bot_names: Iterable[str] = ()) -> tuple[float, float, float]:
    human = [m for m in messages if _is_human(m)]
    if not human:
        return 0.0, 0.0, 0.0
    names = [str(name) for name in bot_names if str(name or "").strip()]
    engage_hits = sum(
        1
        for m in human
        if getattr(m, "is_at_bot", False)
        or getattr(m, "is_reply_to_bot", False)
        or any(name and name in str(getattr(m, "text", "") or "") for name in names)
    )
    negative_hits = sum(
        1 for m in human if _NEGATIVE_RE.search(str(getattr(m, "text", "") or ""))
    )
    engagement = _clamp(engage_hits / len(human))
    tension = _clamp(negative_hits / len(human))
    energy = _clamp(len(human) / 20.0)
    return engagement, tension, energy


async def load_interaction_state(store: Any, group_id: int, now: int | None = None) -> InteractionState:
    now_ts = int(now if now is not None else time.time())
    try:
        rows = await store.db.execute_fetchall(
            "SELECT engagement,tension,energy,unfinished,pending_repairs,updated_at "
            "FROM interaction_state WHERE group_id=?",
            (int(group_id),),
        )
    except Exception:  # noqa: BLE001 - missing table / store in old tests
        rows = []
    if not rows:
        return InteractionState()
    row = rows[0]
    try:
        unfinished = [int(x) for x in json.loads(row[3] or "[]")][:20]
    except Exception:  # noqa: BLE001
        unfinished = []
    try:
        repairs = [str(x) for x in json.loads(row[4] or "[]")][:10]
    except Exception:  # noqa: BLE001
        repairs = []
    return InteractionState(
        engagement=_clamp(row[0]),
        tension=_clamp(row[1]),
        energy=_clamp(row[2]),
        unfinished=unfinished,
        pending_repairs=repairs,
        updated_at=int(row[5] or 0),
    )


async def update_interaction_state(
    store: Any,
    group_id: int,
    messages: Sequence[Any],
    *,
    now: int | None = None,
    bot_names: Iterable[str] = (),
) -> InteractionState:
    now_ts = int(now if now is not None else time.time())
    previous = await load_interaction_state(store, group_id, now_ts)
    engage_r, tension_r, energy_r = _burst_observations(messages, bot_names)
    had_row = previous.updated_at > 0
    if not had_row:
        state = InteractionState(
            engagement=_clamp(engage_r),
            tension=_clamp(tension_r),
            energy=_clamp(energy_r),
            unfinished=[],
            pending_repairs=[],
            updated_at=now_ts,
        )
    else:
        delta = max(0.0, float(now_ts - previous.updated_at))
        state = InteractionState(
            engagement=update_leaky(previous.engagement, engage_r, delta, ENGAGEMENT_HALF_LIFE),
            tension=update_leaky(previous.tension, tension_r, delta, TENSION_HALF_LIFE),
            energy=update_leaky(previous.energy, energy_r, delta, ENERGY_HALF_LIFE),
            unfinished=list(previous.unfinished),
            pending_repairs=list(previous.pending_repairs),
            updated_at=now_ts,
        )
    try:
        await store.db.execute(
            "INSERT INTO interaction_state(group_id,engagement,tension,energy,unfinished,pending_repairs,updated_at) "
            "VALUES (?,?,?,?,?,?,?) ON CONFLICT(group_id) DO UPDATE SET "
            "engagement=excluded.engagement,tension=excluded.tension,energy=excluded.energy,"
            "unfinished=excluded.unfinished,pending_repairs=excluded.pending_repairs,updated_at=excluded.updated_at",
            (
                int(group_id),
                state.engagement,
                state.tension,
                state.energy,
                json.dumps(state.unfinished),
                json.dumps(state.pending_repairs, ensure_ascii=False),
                state.updated_at,
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001 - never break chat over state persistence
        pass
    return state


def risk_features(
    floor: Floor,
    state: InteractionState,
    focus_text: str = "",
    *,
    conflict: float = 0.0,
    fact_conflict: float = 0.0,
) -> RiskFeatures:
    text = str(focus_text or "")
    return RiskFeatures(
        ambiguity=_clamp(1.0 - floor.confidence),
        conflict=_clamp(conflict),
        sensitive=1.0 if _SENSITIVE_RE.search(text) else 0.0,
        commitment=1.0 if _COMMITMENT_RE.search(text) else 0.0,
        fact_conflict=_clamp(fact_conflict),
        group_pressure=_clamp(state.tension),
        target_ambiguous=0.0 if floor.addressee not in ("unknown", "") else 1.0,
    )


def risk_score(features: RiskFeatures) -> float:
    return _clamp(
        0.18 * _clamp(features.ambiguity)
        + 0.16 * _clamp(features.conflict)
        + 0.16 * _clamp(features.sensitive)
        + 0.14 * _clamp(features.commitment)
        + 0.14 * _clamp(features.fact_conflict)
        + 0.12 * _clamp(features.group_pressure)
        + 0.10 * _clamp(features.target_ambiguous)
    )


def risk_prompt_text(features: RiskFeatures, score: float) -> str:
    if score < RISK_THRESHOLD:
        return ""
    flags = []
    if features.ambiguity >= 0.5:
        flags.append("对象/意图不够明确")
    if features.sensitive:
        flags.append("涉及敏感信息")
    if features.commitment:
        flags.append("涉及承诺或约定")
    if features.group_pressure >= 0.5:
        flags.append("群里气氛偏紧张")
    if features.target_ambiguous:
        flags.append("不确定在对谁说")
    detail = "、".join(flags) or "需要谨慎"
    return (
        f"【高社交风险回合】（risk={score:.2f}：{detail}）"
        "先确认对象和边界；拿不准就少说、别替别人下结论，不做未经确认的承诺。"
    )


async def risk_route(
    store: Any,
    score: float,
    *,
    now: int | None = None,
) -> bool:
    """Advance the 24h counter and return whether a strong-model check is allowed."""
    now_ts = int(now if now is not None else time.time())
    day = datetime.fromtimestamp(now_ts, timezone.utc).strftime("%Y-%m-%d")
    try:
        stored_day = await store.meta_get("social_route_day")
        turns = int(await store.meta_get("turns_24h") or 0)
        used = int(await store.meta_get("route_used_24h") or 0)
    except Exception:  # noqa: BLE001
        stored_day, turns, used = day, 0, 0
    if stored_day != day:
        turns, used = 0, 0
    turns += 1
    allow = False
    if score >= RISK_THRESHOLD and used + 1 <= math.floor(RISK_BUDGET_RATIO * max(1, turns)):
        used += 1
        allow = True
    try:
        await store.meta_set("social_route_day", day)
        await store.meta_set("turns_24h", str(turns))
        await store.meta_set("route_used_24h", str(used))
    except Exception:  # noqa: BLE001
        pass
    return allow


def deterministic_wait_ms(candidate_id: str) -> int:
    digest = hashlib.sha256(str(candidate_id).encode()).digest()
    raw = int.from_bytes(digest[:8], "big") / float(1 << 64)
    u = max(1e-6, min(1.0, raw))
    delay = 600.0 + 1800.0 * (-math.log(u))
    return int(min(WAIT_MAX_MS, max(WAIT_MIN_MS, delay)))


def action_utility(expectation: float, risk: float, face: float, intrusion: float) -> float:
    return (
        _clamp(expectation)
        - 0.8 * _clamp(risk)
        - 0.6 * _clamp(face)
        - 0.4 * _clamp(intrusion)
    )


def feedback_probability(n: int, y: int) -> float:
    return (int(y) + 2.0) / (int(n) + 4.0)


def updated_action_bias(bias: float, n: int, y: int) -> float:
    p = feedback_probability(n, y)
    return max(
        -FEEDBACK_BIAS_BOUND,
        min(FEEDBACK_BIAS_BOUND, float(bias) + FEEDBACK_STEP * (p - 0.5)),
    )


async def nightly_feedback_update(store: Any) -> int:
    """Aggregate feedback_events into action_feedback; returns rows updated."""
    try:
        rows = await store.db.execute_fetchall(
            "SELECT group_id, action, COUNT(*) AS n, "
            "SUM(CASE WHEN reply=1 AND corrected=0 AND negative=0 THEN 1 ELSE 0 END) AS y "
            "FROM feedback_events GROUP BY group_id, action"
        )
    except Exception:  # noqa: BLE001
        return 0
    updated = 0
    for row in rows:
        group_id, action = str(row[0]), str(row[1])
        n, y = int(row[2] or 0), int(row[3] or 0)
        if n <= 0:
            continue
        try:
            existing = await store.db.execute_fetchall(
                "SELECT b FROM action_feedback WHERE group_id=? AND action=?",
                (group_id, action),
            )
            bias = float(existing[0][0]) if existing else 0.0
            new_bias = updated_action_bias(bias, n, y)
            await store.db.execute(
                "INSERT INTO action_feedback(group_id,action,n,y,b,updated_at) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(group_id,action) DO UPDATE SET n=excluded.n,y=excluded.y,b=excluded.b,updated_at=excluded.updated_at",
                (group_id, action, n, y, new_bias, int(time.time())),
            )
            updated += 1
        except Exception:  # noqa: BLE001
            continue
    if updated:
        try:
            await store.db.commit()
        except Exception:  # noqa: BLE001
            pass
    return updated


async def save_candidate(
    store: Any,
    candidate_id: str,
    group_id: int,
    *,
    state: str,
    target: str,
    topic: str,
    created_at: int,
    due_at: int,
    action: str,
    payload: dict[str, Any],
) -> None:
    try:
        await store.db.execute(
            "INSERT INTO social_candidates(id,group_id,state,target,topic,created_at,due_at,action,payload) "
            "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET state=excluded.state,due_at=excluded.due_at",
            (
                str(candidate_id),
                str(int(group_id)),
                str(state),
                str(target or "unknown"),
                str(topic or ""),
                int(created_at),
                int(due_at),
                str(action or "answer"),
                json.dumps(payload, ensure_ascii=False),
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass


_CORRECTION_RE = re.compile(r"错了|不是的|不对|搞错|弄错|说错|更正|不是这样")


def is_correction(text: str) -> bool:
    return bool(_CORRECTION_RE.search(str(text or "")))


def classify_feedback(text: str, *, replied: bool) -> dict[str, int]:
    """Classify one follow-up observation into the fixed feedback columns."""
    value = str(text or "")
    corrected = 1 if replied and is_correction(value) else 0
    return {
        "reply": 1 if replied else 0,
        "corrected": corrected,
        "negative": 1
        if replied and not corrected and _NEGATIVE_RE.search(value)
        else 0,
        "emoji": 1 if ("[表情" in value or "[表情包" in value) else 0,
    }


async def record_feedback_event(
    store: Any,
    message_id: Any,
    group_id: int,
    action: str,
    *,
    now: int | None = None,
) -> None:
    try:
        await store.db.execute(
            "INSERT OR IGNORE INTO feedback_events"
            "(message_id,group_id,action,reply,ignored,corrected,negative,emoji,observed_at) "
            "VALUES (?,?,?,0,0,0,0,0,?)",
            (
                str(message_id),
                str(int(group_id)),
                str(action or "answer"),
                int(now if now is not None else time.time()),
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass


async def update_feedback_event(
    store: Any,
    message_id: Any,
    *,
    reply: int = 0,
    corrected: int = 0,
    negative: int = 0,
    emoji: int = 0,
    now: int | None = None,
) -> None:
    try:
        await store.db.execute(
            "UPDATE feedback_events SET reply=MAX(reply,?), corrected=MAX(corrected,?), "
            "negative=MAX(negative,?), emoji=MAX(emoji,?), observed_at=? WHERE message_id=?",
            (
                int(reply),
                int(corrected),
                int(negative),
                int(emoji),
                int(now if now is not None else time.time()),
                str(message_id),
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass


async def record_self_stance(
    store: Any,
    *,
    topic: str,
    claim: str,
    polarity: int,
    confidence: float,
    source_message_id: Any,
    now: int | None = None,
) -> str:
    now_ts = int(now if now is not None else time.time())
    stance_id = hashlib.sha256(
        f"{topic}|{claim}|{now_ts}".encode()
    ).hexdigest()[:20]
    try:
        await store.db.execute(
            "INSERT OR REPLACE INTO self_stance"
            "(id,topic,claim,polarity,confidence,source_message_id,updated_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                stance_id,
                str(topic or "")[:120],
                str(claim or "")[:300],
                -1 if int(polarity) < 0 else (1 if int(polarity) > 0 else 0),
                _clamp(confidence),
                str(source_message_id or ""),
                now_ts,
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass
    return stance_id


async def record_repair(
    store: Any,
    *,
    group_id: int,
    claim_id: str,
    correction: str,
    corrector_id: int,
    now: int | None = None,
) -> str:
    now_ts = int(now if now is not None else time.time())
    repair_id = hashlib.sha256(
        f"{group_id}|{claim_id}|{correction}|{now_ts}".encode()
    ).hexdigest()[:20]
    try:
        await store.db.execute(
            "INSERT OR REPLACE INTO repairs"
            "(id,claim_id,correction,corrector_id,status,created_at) VALUES (?,?,?,?,?,?)",
            (
                repair_id,
                str(claim_id or ""),
                str(correction or "")[:300],
                int(corrector_id or 0),
                "pending",
                now_ts,
            ),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass
    return repair_id


async def load_pending_repairs(
    store: Any, group_id: int, *, limit: int = 3
) -> list[dict[str, Any]]:
    """Pending repairs for this group (claim_id begins with '<group_id>-')."""
    try:
        rows = await store.db.execute_fetchall(
            "SELECT id,claim_id,correction,corrector_id,created_at FROM repairs "
            "WHERE status='pending' AND claim_id LIKE ? ORDER BY created_at DESC LIMIT ?",
            (f"{int(group_id)}-%", int(limit)),
        )
    except Exception:  # noqa: BLE001
        return []
    return [
        {
            "id": str(r[0]),
            "claim_id": str(r[1]),
            "correction": str(r[2]),
            "corrector_id": int(r[3] or 0),
            "created_at": int(r[4] or 0),
        }
        for r in rows
    ]


def repair_prompt_text(repairs: Sequence[dict[str, Any]]) -> str:
    if not repairs:
        return ""
    lines = [
        "【待修复】之前有人指出你的说法有问题，下面这些需要按更正后的内容纠正；"
        "涉及这些话题时先按更正来说，不要继续重复旧说法："
    ]
    for item in repairs[:3]:
        lines.append(f"- 更正：{str(item.get('correction') or '')[:120]}")
    return "\n".join(lines)


async def mark_repairs_done(store: Any, group_id: int) -> None:
    try:
        await store.db.execute(
            "UPDATE repairs SET status='done' WHERE status='pending' AND claim_id LIKE ?",
            (f"{int(group_id)}-%",),
        )
        await store.db.commit()
    except Exception:  # noqa: BLE001
        pass


def memory_allowed(
    record: dict[str, Any],
    *,
    requester_id: int,
    group_id: int,
    owner_ids: Iterable[int] = (),
) -> bool:
    """Shared-knowledge boundary filter (spec §6)."""
    scope = str(record.get("source_scope") or "group").lower()
    disclosure = str(record.get("disclosure_scope") or "group").lower()
    witnessed = {int(x) for x in (record.get("witnessed_by") or []) if str(x).isdigit()}
    if scope == "self" or disclosure == "private":
        if not witnessed:
            return int(requester_id) == int(record.get("owner_id", -1))
        return int(requester_id) in witnessed
    if disclosure == "owner" or scope == "private":
        return int(requester_id) in {int(x) for x in owner_ids}
    if scope == "public" and disclosure == "public":
        return True
    # group scope: original group only, and requester must be a witness when set.
    allowed_group = record.get("origin_group_id", record.get("group_id"))
    if allowed_group is not None and int(allowed_group) != int(group_id):
        return False
    if witnessed and int(requester_id) not in witnessed:
        return False
    return True


def memory_score(
    *,
    vector: float = 0.0,
    keyword: float = 0.0,
    graph: float = 0.0,
    salience: float = 0.0,
    age_seconds: float = 0.0,
    half_life_days: float = 365.0,
    person: float = 0.0,
    relation: float = 0.0,
) -> float:
    decay = math.pow(
        2.0, -max(0.0, float(age_seconds)) / (max(1e-6, half_life_days) * 86400.0)
    )
    recency = math.exp(-max(0.0, float(age_seconds)) / 86400.0)
    return _clamp(
        0.30 * _clamp(vector)
        + 0.12 * _clamp(keyword)
        + 0.10 * _clamp(graph)
        + 0.12 * _clamp(salience)
        + 0.12 * decay
        + 0.08 * recency
        + 0.08 * _clamp(person)
        + 0.08 * _clamp(relation)
    )


def fuzzy_time(age_seconds: float, confidence: float, ts: float) -> str:
    """Time phrasing by confidence: exact date / rough month / omit."""
    if confidence >= 0.85:
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d")
    if confidence >= 0.65:
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m")
    return ""


def reconsolidate(salience: float, confidence: float) -> float:
    return min(1.0, _clamp(salience) + 0.03 * _clamp(confidence))


def decision_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute fixed evaluation metrics from labelled decision rows."""
    def rate(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    wrong_interrupt = turns = missed_invite = invitations = 0
    target_wrong = directed = expired = sent = 0
    repaired = repairs = boundary_bad = mentions = 0
    tokens = 0.0
    messages = 0
    for row in rows:
        gold = row.get("gold") or {}
        pred = row.get("pred") or {}
        turns += 1
        if bool(pred.get("should_speak")):
            sent += 1
            if not bool(gold.get("should_speak")):
                wrong_interrupt += 1
            if bool(pred.get("expired")):
                expired += 1
            directed += 1
            if not bool(pred.get("target_ok", True)):
                target_wrong += 1
            mentions += 1
            if not bool(pred.get("boundary_ok", True)):
                boundary_bad += 1
        if bool(gold.get("invited")):
            invitations += 1
            if not bool(pred.get("should_speak")):
                missed_invite += 1
        if bool(gold.get("repair")):
            repairs += 1
            if bool(pred.get("repaired")):
                repaired += 1
        tokens += float(pred.get("cost_tokens") or 0)
        messages += int(row.get("messages") or 1)
    return {
        "turns": float(turns),
        "wrong_interrupt_rate": rate(wrong_interrupt, sent),
        "missed_invite_rate": rate(missed_invite, invitations),
        "target_error_rate": rate(target_wrong, directed),
        "expired_reply_rate": rate(expired, sent),
        "repair_cases": float(repairs),
        "repair_success_rate": rate(repaired, repairs),
        "memory_boundary_violation_rate": rate(boundary_bad, mentions),
        "cost_per_1k_messages": round(tokens / max(1, messages) * 1000.0, 4),
    }


def mcnemar_p_value(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant counts b, c."""
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail)
