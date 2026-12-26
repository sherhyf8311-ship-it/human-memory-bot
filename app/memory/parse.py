from __future__ import annotations

import json
import re
from typing import Any, NamedTuple

SENSITIVE_KEYWORDS = (
    # 本人的真名/学校/单位是"认识一个人"的一部分，允许记录（用户策略：
    # 像正常人一样记住身份）；证件号、住址、电话这类档案级隐私仍然过滤。
    "身份证",
    "银行卡",
    "密码",
    "手机号",
    "电话号码",
    "住址",
    "家庭地址",
    "工资",
    "收入",
    "存款",
    "病史",
    "疾病",
    "医院",
    "政治",
    "宗教",
    "性取向",
    "裸照",
)

PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")

# Group cards that imitate QQ system notices ("xxx撤回了一条消息", "[有人@你]…")
# or ads are not names. Profiles must never present them as who someone is.
_JUNK_NAME_MARKERS = (
    "撤回了一条消息",
    "有人@你",
    "加好友了解更多",
    "该群因",
    "该群",
    "加入了本群",
    "邀请",
    "拍了拍",
    "戳了戳",
    "红包",
    "转账",
    "空间动态",
    "闪照",
)


def usable_name(name: str) -> bool:
    """Whether a display name can stand for a person in prompts."""
    value = (name or "").strip()
    if not value:
        return False
    if any(marker in value for marker in _JUNK_NAME_MARKERS):
        return False
    return bool(re.search(r"[0-9A-Za-z\u4e00-\u9fff]", value))


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _payload_dict(text: str) -> dict[str, Any] | None:
    """The JSON object inside a model response, tolerating fences/prose."""
    cleaned = _strip_code_fence(text or "")
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


_ENTITY_KINDS = ("事件", "地点", "项目", "作品", "游戏", "工具", "活动", "组织")


def parse_entities(data: dict[str, Any]) -> list[dict[str, str]]:
    """Concrete things/events the target person mentioned (max 5)."""
    raw = data.get("entities") or []
    out: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return out
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()[:16]
        kind = str(item.get("kind") or "").strip()[:6]
        if len(name) < 2 or name in seen:
            continue
        if kind and kind not in _ENTITY_KINDS:
            kind = ""
        seen.add(name)
        out.append({"name": name, "kind": kind})
        if len(out) >= 5:
            break
    return out


_RELATION_LABELS = (
    "同学",
    "队友",
    "朋友",
    "同事",
    "室友",
    "亲属",
    "情侣",
    "对手",
    "合作",
)

# 模型常见变体 -> 规范标签（"高中同学" -> "同学" 等）。
_RELATION_SYNONYMS = (
    ("同学", "同学"),
    ("队友", "队友"),
    ("队伍", "队友"),
    ("朋友", "朋友"),
    ("好友", "朋友"),
    ("同事", "同事"),
    ("室友", "室友"),
    ("舍友", "室友"),
    ("亲属", "亲属"),
    ("亲戚", "亲属"),
    ("家人", "亲属"),
    ("兄弟", "亲属"),
    ("姐妹", "亲属"),
    ("父子", "亲属"),
    ("母女", "亲属"),
    ("情侣", "情侣"),
    ("恋人", "情侣"),
    ("男友", "情侣"),
    ("女友", "情侣"),
    ("对手", "对手"),
    ("竞争", "对手"),
    ("合作", "合作"),
    ("搭档", "合作"),
)


def normalize_relation_label(raw: str) -> str:
    text = str(raw or "").strip()
    for needle, label in _RELATION_SYNONYMS:
        if needle in text:
            return label
    return ""


def parse_relations(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Stable person-to-person relations from an extraction payload."""
    raw = data.get("relations") or []
    relations: list[dict[str, Any]] = []
    if not isinstance(raw, list):
        return relations
    for item in raw:
        if not isinstance(item, dict):
            continue
        src = str(item.get("from") or "").strip()[:40]
        dst = str(item.get("to") or "").strip()[:40]
        rel = normalize_relation_label(str(item.get("rel") or ""))[:6]
        if not src or not dst or src == dst or rel not in _RELATION_LABELS:
            continue
        try:
            confidence = float(item.get("confidence", 0.7))
        except (TypeError, ValueError):
            confidence = 0.7
        if confidence < 0.5:
            continue
        relations.append(
            {
                "from": src,
                "to": dst,
                "rel": rel,
                "confidence": max(0.0, min(1.0, confidence)),
            }
        )
        if len(relations) >= 3:
            break
    return relations


def parse_json_object(text: str) -> tuple[list[dict[str, Any]], str] | None:
    """Parse a model response into (facts, summary), tolerating fences/prose."""
    data = _payload_dict(text)
    if data is None:
        return None

    return _profile_fields(data)


def _profile_fields(data: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    raw_facts = data.get("facts") or []
    facts: list[dict[str, Any]] = []
    if isinstance(raw_facts, list):
        for item in raw_facts:
            if not isinstance(item, dict):
                continue
            key = str(item.get("key") or "").strip()[:30]
            value = str(item.get("value") or "").strip()[:200]
            if not key or not value:
                continue
            try:
                confidence = float(item.get("confidence", 0.7))
            except (TypeError, ValueError):
                confidence = 0.7
            confidence = max(0.0, min(1.0, confidence))
            fact = {"key": key, "value": value, "confidence": confidence}
            quote = str(item.get("quote") or item.get("evidence") or "").strip()[:120]
            if quote:
                fact["quote"] = quote
            # A model citation is a prompt-local line, never a messages.id.
            if "source_id" in item:
                line = item["source_id"]
                if type(line) is not int or line <= 0:
                    continue
                fact["source_line"] = line
                topic = item.get("topic")
                if isinstance(topic, str) and 2 <= len(topic) <= 16 and topic in value:
                    fact["topic"] = topic
            facts.append(fact)

    summary = str(data.get("summary") or "").strip()[:300]
    return facts, summary


class Extraction(NamedTuple):
    facts: list[dict[str, Any]]
    summary: str
    relations: list[dict[str, Any]]
    entities: list[dict[str, str]]
    episodes: list[dict[str, Any]]


def parse_extraction(text: str) -> Extraction | None:
    """Decode once. Invalid or absent additions must not trigger another call."""
    data = _payload_dict(text)
    if data is None:
        return None
    facts, summary = _profile_fields(data)
    raw = data.get("episodes")
    # Only allow model-owned fields; e.g. explicit database correction ids are
    # reserved for trusted importers. Grounding is shared with write_episodes.
    episodes = []
    if isinstance(raw, list):
        keys = ("line", "kind", "text", "topic", "days")
        for item in raw:
            if isinstance(item, dict):
                episodes.append({k: item[k] for k in keys if k in item})
                if len(episodes) == 6:
                    break
    return Extraction(
        facts, summary, parse_relations(data), parse_entities(data), episodes
    )


def parse_extract_result(
    text: str,
) -> (
    tuple[list[dict[str, Any]], str, list[dict[str, Any]], list[dict[str, str]]] | None
):
    """Preserve the original four-field API for existing callers."""
    parsed = parse_extraction(text)
    return parsed[:4] if parsed is not None else None


def is_sensitive(text: str) -> bool:
    value = text or ""
    if any(word in value for word in SENSITIVE_KEYWORDS):
        return True
    return bool(PHONE_RE.search(value) or ID_CARD_RE.search(value))


def sanitize_facts(
    facts: list[dict[str, Any]], *, enabled: bool = True
) -> list[dict[str, Any]]:
    if not enabled:
        return facts
    result: list[dict[str, Any]] = []
    for fact in facts:
        key = str(fact.get("key") or "")
        value = str(fact.get("value") or "")
        if is_sensitive(key) or is_sensitive(value):
            continue
        result.append(fact)
    return result


def sanitize_summary(summary: str, *, enabled: bool = True) -> str:
    if not summary:
        return ""
    if enabled and is_sensitive(summary):
        return ""
    return summary


def _evidence_order(fact: dict[str, Any]) -> tuple[int, int]:
    if all(
        type(fact.get(k)) is int and fact[k] > 0
        for k in ("source_ts", "source_id", "group_id")
    ):
        return fact["source_ts"], fact["source_id"]
    return 0, 0


def merge_facts(
    existing: list[dict[str, Any]],
    new_facts: list[dict[str, Any]],
    *,
    max_facts: int = 20,
) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for fact in (*existing, *new_facts):
        if not isinstance(fact, dict):
            continue
        key = str(fact.get("key") or "").strip()
        value = str(fact.get("value") or "").strip()
        if not key or not value:
            continue
        try:
            confidence = max(0.0, min(1.0, float(fact.get("confidence", 0.7))))
        except (TypeError, ValueError):
            confidence = 0.7
        candidate = {**fact, "key": key, "value": value, "confidence": confidence}
        normalized = key.casefold()
        current = by_key.get(normalized)
        if current is not None:
            # Across groups extraction order is unrelated to evidence time.
            # Legacy/uncited facts still compete on confidence with each other.
            old, new = _evidence_order(current), _evidence_order(candidate)
            if new < old or (new == old and confidence < current["confidence"]):
                continue
            if new > old and old[0] and current["value"] != value:
                candidate["corrects_source_id"] = current["source_id"]
        by_key[normalized] = candidate

    ordered = sorted(
        by_key.values(),
        key=lambda f: (bool(_evidence_order(f)[0]), f["confidence"]),
        reverse=True,
    )
    return ordered[: max(1, max_facts)]
