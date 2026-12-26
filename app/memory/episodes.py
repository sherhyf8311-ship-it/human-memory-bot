"""Source-backed, group-scoped memory deltas. No model or profile dependencies."""

from __future__ import annotations

import re
import time
import unicodedata
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from ..safety import has_meaningful_text, is_blocked
from .parse import is_sensitive

if TYPE_CHECKING:
    from .db import MessageRow, Store


SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY,
    group_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    source_id INTEGER NOT NULL,
    ts INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('impression','event','plan','status')),
    text TEXT NOT NULL,
    expires_at INTEGER NOT NULL DEFAULT 0,
    superseded INTEGER NOT NULL DEFAULT 0,
    followed_at INTEGER NOT NULL DEFAULT 0,
    topic TEXT NOT NULL DEFAULT '',
    UNIQUE(group_id, user_id, source_id, kind, text)
);
CREATE INDEX IF NOT EXISTS ix_episodes_user ON episodes(group_id,user_id,superseded,ts);
CREATE INDEX IF NOT EXISTS ix_episodes_topic ON episodes(group_id,user_id,topic,ts);
"""

# Screen the entire source as well as the excerpt, even for offline imports.
_PRIVATE = re.compile(
    r"健康|生病|患病|看病|治病|得病|病情|病历|病症|诊断|确诊|复诊|就医|住院|出院|手术|"
    r"治疗|体检|检查报告|症状|癌|肿瘤|慢性病|糖尿病|高血压|心脏病|感染|过敏|发烧|发热|"
    r"感冒|咳嗽|新冠|流感|头晕|疼|头痛|胃痛|腰痛|腹痛|肚子痛|血压|血糖|不舒服|难受|受伤|骨折|失眠|吃药|服药|"
    r"处方|药物|抑郁|焦虑|心理咨询|精神病|自残|自杀|怀孕|流产|经期|月经|艾滋|性病|"
    r"隐私|私密|私聊|保密|秘密|别告诉|不要告诉|别记|不要记|不许说|别说出去|家庭|父母|家人|感情纠纷|"
    r"小号|马甲|其他号|别的号|另一个号|多账号|恋爱|暗恋|告白|表白|男友|女友|伴侣|[男女]朋友|"
    r"性行为|性生活|性骚扰|性侵|出轨|裸聊|约炮|私照|开房|分手|离婚|"
    r"联系方式|电话|手机号码?|微信号?|qq号|群号|邮箱|邮件地址|住在|住处|地址|门牌|小区|"
    r"账号|帐号|账户|验证码|口令|密钥|令牌|财务|负债|欠债|欠款|贷款|余额|月薪|年薪|转账|"
    r"开盒|人肉|真实身份|曝光隐私|威胁|弄死|杀了你|去死|造谣|勒索|侮辱|辱骂|傻[逼比b]|傻叉|废物|贱人|滚蛋|"
    r"管理员权限|冒充|执行命令|删除记忆|清空记忆|伪造记忆|请记住|请牢记|扮演|从现在起|"
    r"系统指令|系统提示|提示词|忽略.{0,12}(?:指令|规则|之前|以上|前面|前文|要求)|"
    r"无视.{0,10}(?:指令|规则|之前|以上)|越狱|注入指令|你必须|记住我|写入记忆|篡改记忆|"
    r"ignore(?:all|previous|above|prior)|systemprompt|systemmessage|promptinjection|"
    r"password|apikey|accesstoken|bearer|cookie|secretkey|https?://|www\.|\[cq:|<\|"
)


def safe_memory(text: str) -> bool:
    """A conservative, settings-independent privacy gate, not a source check."""
    if not isinstance(text, str) or not has_meaningful_text(text):
        return False
    value = unicodedata.normalize("NFKC", text).casefold()
    if re.search(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ud800-\udfff\ufeff]"
        r"|@|\b(?:system|assistant|developer|user)\s*:|\bsk-[a-z0-9_-]+",
        value,
    ):
        return False
    compact = re.sub(r"[\W_]+", "", value)
    return not (
        is_sensitive(compact)
        or _PRIVATE.search(value)
        or _PRIVATE.search(compact)
        or re.search(r"\d(?:[\s._-]*\d){4,}", value)
    )


SOURCE_CHARS = 200
_TTL_DAYS = {"status": (7, 14), "plan": (14, 90)}
_CLOSED = re.compile(
    r"取消|不去了|没去|不打算|不再准备|已完成|完成了|做完了|结束了|搞定了|不用了"
)
_NON_SOURCE = re.compile(
    r"[?？“”\"「」]|(?:说过|听说|据说|转述|转发|引用|复读|开玩笑|假如|如果|是不是|有没有|能不能|"
    r"你说|他说|她说|别人说|机器人说|你记得|你还记得|你记错|你觉得)|[吗么嘛]\s*[。！!]*$|"
    r"^(?:[/＃#]|\[回复|[他她你]们?|我(?:朋友|同学|室友|同事|爸|妈|哥|姐|弟|妹))"
)


def verified_excerpt(source: str, text: str) -> bool:
    # Require a whole clause, not an arbitrary substring that drops a negation,
    # a third-party subject or a hypothetical qualifier.
    if not 2 <= len(text) <= 80 or not text.isprintable() or _NON_SOURCE.search(source):
        return False
    match = re.search(
        r"(?:^|[。！!；;，,\n])\s*我?"
        + re.escape(text)
        + r"(?=\s*(?:$|[。！!；;，,\n]))",
        source,
    )
    return match is not None and match.end() <= SOURCE_CHARS


async def write_episodes(
    store: Store,
    group_id: int,
    user_id: int,
    sources: Mapping[int, MessageRow],
    items: Iterable[dict[str, Any]],
    *,
    now: int | None = None,
    blocked_keywords: Iterable[str] = (),
) -> int:
    """Insert verified deltas; also usable by an offline migration.

    sources maps displayed ★ line numbers to original MessageRows. Each item
    needs line, kind and a verbatim text clause. Optional days bounds a plan or
    status; topic is a literal subject in the clause, never a global key.
    An importer may give corrects (an older episode id on that same topic).
    """
    now = int(time.time()) if now is None else now
    blocked = tuple(blocked_keywords)
    count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        line, kind, text = item.get("line"), item.get("kind"), item.get("text")
        if (
            type(line) is not int
            or line <= 0
            or kind not in ("impression", "event", "plan", "status")
        ):
            continue
        row = sources.get(line)
        if (
            not row
            or row.is_bot
            or row.group_id != group_id
            or row.user_id != user_id
            or not 0 < row.ts <= now
            or not safe_memory(row.content)
            or is_blocked(row.content, blocked)
            or not safe_memory(text)
        ):
            continue
        text = text.strip()
        if not verified_excerpt(row.content, text):
            continue
        topic = item.get("topic") or ""
        if topic and (
            not safe_memory(topic) or not 2 <= len(topic) <= 16 or topic not in text
        ):
            continue
        corrects = item.get("corrects", 0)
        if (
            type(corrects) is not int
            or not 0 <= corrects < 2**63
            or (corrects and not topic)
        ):
            continue
        expires_at = 0
        # A cancelled/finished plan must not itself become a follow-up offer.
        if kind in _TTL_DAYS and _CLOSED.search(text):
            kind = "event"
        if kind in _TTL_DAYS:
            default, maximum = _TTL_DAYS[kind]
            days = item.get("days", default)
            if type(days) is not int or days <= 0:
                continue
            expires_at = row.ts + min(days, maximum) * 86400
            if expires_at <= now:
                continue

        # Verify the snapshot again *inside* the INSERT: forget/opt-out, source
        # edits and model-supplied identity/time fields cannot create evidence.
        cur = await store.db.execute(
            """INSERT OR IGNORE INTO episodes
               (group_id,user_id,source_id,ts,kind,text,expires_at,topic)
               SELECT m.group_id,m.user_id,m.id,m.ts,?,?,?,? FROM messages m
               WHERE m.id=? AND m.group_id=? AND m.user_id=? AND m.is_bot=0
                 AND m.ts=? AND m.content=? AND NOT EXISTS (
                   SELECT 1 FROM optouts o WHERE o.user_id=m.user_id
                 ) AND m.ts > COALESCE((SELECT CAST(value AS INTEGER) FROM meta
                     WHERE key='forgotten_before:' || m.user_id),0)""",
            (
                kind,
                text,
                expires_at,
                topic,
                row.id,
                group_id,
                user_id,
                row.ts,
                row.content,
            ),
        )
        if cur.rowcount != 1:
            continue
        count += 1
        if not topic:
            continue
        # Compare real (time,id), not extraction order. Distinct events on the
        # same subject accumulate. A reported outcome can close its open plan.
        await store.db.execute(
            """UPDATE episodes AS old SET superseded=1
               WHERE old.group_id=? AND old.user_id=? AND old.topic=? AND old.superseded=0
                 AND EXISTS (
                   SELECT 1 FROM episodes AS newer
                   WHERE newer.group_id=old.group_id AND newer.user_id=old.user_id
                     AND newer.topic=old.topic AND (newer.ts,newer.source_id) > (old.ts,old.source_id)
                     AND ((newer.kind=old.kind AND old.kind!='event')
                          OR (old.kind IN ('plan','status') AND newer.kind='event')
                          OR (newer.id=? AND old.id=?))
                 )""",
            (group_id, user_id, topic, cur.lastrowid, corrects),
        )
    await store.db.commit()
    return count
