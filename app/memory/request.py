"""Raw-memory lookups requested by the model itself.

The model may pause before answering and ask for specific memories. This
module answers only from stored rows: messages, episodes, profiles and roles.
It never generates a memory, and it applies the same visibility, opt-out,
forgetting and privacy gates as ordinary recall.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone, timedelta

from ..safety import is_blocked
from .parse import usable_name
from .identity import get_identity_index
from .policy import effective_salience, fact_visibility, memory_expired
from .recall import clean, permitted

# @QQ号 is how chat stores a mention; it must never reach the model or a
# spoken line. Replace the whole mention instead of leaving the digits.
_AT_QQ = re.compile(r"@\d{5,12}")
_GENERIC = {
    "群主",
    "管理员",
    "管理",
    "主人",
    "大佬",
    "老师",
    "同学",
    "朋友",
    "粉丝",
    "主播",
    "博主",
    "官方",
}
_TZ = timezone(timedelta(hours=8))
_KIND = {
    "event": "原话",
    "plan": "当时计划（未证实完成）",
    "status": "当时状态",
    "impression": "印象",
}


def parse_requests(value, *, max_queries: int = 2) -> list[dict[str, str]]:
    """Accept the model's recall list, dropping malformed entries."""
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip().lower()
        if op == "search":
            query = _AT_QQ.sub(" ", str(item.get("query") or "")).strip()
            if 1 <= len(query) <= 60:
                out.append({"op": "search", "query": query})
        elif op == "person":
            name = str(item.get("name") or "").strip()
            if 1 <= len(name) <= 40:
                out.append({"op": "person", "name": name})
        elif op in ("event", "counter", "context", "diary"):
            query = _AT_QQ.sub(" ", str(item.get("query") or "")).strip()
            if 1 <= len(query) <= 60:
                out.append({"op": op, "query": query})
        if len(out) >= max(1, max_queries):
            break
    return out


def _safe(text: str, blocked) -> bool:
    return bool(text) and permitted(text) and not is_blocked(text, blocked)


def _day(ts: int, tz=_TZ) -> str:
    return datetime.fromtimestamp(int(ts), tz).strftime("%m-%d %H:%M")


def _evidence_text(text: str) -> str:
    """One stored line, stripped of mentions and trimmed for the prompt."""
    value = _AT_QQ.sub("某人", str(text or "").replace("\n", " ")).strip()
    return value[:80]


async def _search(bot, group_id, speaker, before, query, sources, limit, tz):
    engine = getattr(bot, "recall", None)
    if engine is None:
        return []
    q = _AT_QQ.sub(" ", query).strip()
    if not _safe(q, bot.settings.blocked_keyword_list):
        return []
    result = await engine.search(
        group_id,
        speaker,
        q,
        context=(),
        now=before,
        direct_request=True,
    )
    raw_lines: list[str] = []
    for hit in result.hits[: max(1, limit)]:
        if int(hit.group) not in sources or int(hit.ts) >= int(before):
            continue
        text = _evidence_text(hit.text)
        if not _safe(text, bot.settings.blocked_keyword_list):
            continue
        name = hit.name if usable_name(str(hit.name or "")) else "群友"
        if not _safe(name, bot.settings.blocked_keyword_list):
            name = "群友"
        where = bot.settings.group_name_map.get(int(hit.group), "另一个群")
        raw_lines.append(f"· {_day(hit.ts, tz)} · {where} · {name}：{text}")
    # Human-like fallback: if ordinary recall found no raw evidence (or weak
    # recall), she flips through her diary; diaries also supplement a generic
    # search only through the same strict relevance/time gate.
    diary_lines: list[str] = []
    try:
        from ..diary import DiaryService

        diary_svc = DiaryService(
            store=bot.store, router=None, settings=bot.settings, tz=tz
        )
        diary_lines = await diary_svc.diary_prompt_lines(
            q, limit=min(2, max(1, limit)), before_ts=before
        )
    except Exception:  # noqa: BLE001 - diary lookup is best-effort
        diary_lines = []
    if diary_lines and not raw_lines:
        lines = ["【日记（翻自己的日记）】"] + diary_lines
    elif diary_lines:
        lines = raw_lines + ["【日记摘录（补充参考）】"] + diary_lines
    else:
        lines = raw_lines
    # One hop of spreading activation from what was just found, labelled as a
    # lead rather than a raw quote. It costs no model call.
    activate = getattr(bot, "_activation_note", None)
    if raw_lines and callable(activate) and len(lines) < limit:
        seeds = q + " " + " ".join(_evidence_text(h.text) for h in result.hits[:3])
        try:
            graph_group = int(result.hits[0].group) if result.hits else int(group_id)
            note = await activate(graph_group, seeds)
        except Exception:  # noqa: BLE001 - graph expansion is best-effort
            note = ""
        room = min(2, max(0, limit - len(lines)))
        for line in (note or "").splitlines()[:room]:
            line = line.lstrip("· ").strip()
            if line:
                lines.append("↳ 关联线索（不是原话）：" + line)
    return lines


async def _diary(bot, before, query, limit, tz):
    """Explicit "flip through my diary" recall operation."""
    try:
        from ..diary import DiaryService

        svc = DiaryService(store=bot.store, router=None, settings=bot.settings, tz=tz)
        lines = await svc.diary_prompt_lines(
            query, limit=min(3, max(1, limit)), before_ts=before, explicit=True
        )
        if not lines:
            return ["· 没有翻到相关的日记。"]
        return lines
    except Exception:  # noqa: BLE001
        return ["· 日记暂时翻不开。"]


async def _resolve_person(bot, sources, name, before):
    """(uid, labels) for one visible person, or (None, reason).

    All name resolution goes through the shared identity index so a person's
    current card, account nickname and every historical alias (阿明 / 阿强(?)
    / 阿珍 ...) all point to the same QQ.
    """
    idx = await get_identity_index(bot.store)
    allowed = idx.uids_in_groups(sources)
    engine = getattr(bot, "recall", None)
    for uid, alias_map in (getattr(engine, "aliases", {}) or {}).items():
        for (gid, alias), (ts, _last) in alias_map.items():
            if int(gid) in sources and int(ts) < int(before) and usable_name(alias):
                allowed.add(int(uid))
                break
    bot_qq = int(getattr(bot.settings, "bot_qq", 0) or 0)
    if getattr(engine, "bot_id", 0):
        bot_qq = int(engine.bot_id)
    allowed.discard(bot_qq)
    uid, labels = idx.resolve(
        name,
        allowed_uids=allowed,
        mentions=(),
        accounts=getattr(idx, "_accounts", None),
    )
    if uid is None:
        return None, labels if isinstance(labels, str) else "不认识这个称呼。"
    return uid, labels


async def _person(bot, group_id, before, name, sources, limit, tz):
    uid, labels_or_reason = await _resolve_person(bot, sources, name, before)
    if uid is None:
        return [f"· {labels_or_reason}"]
    labels = sorted(labels_or_reason, key=lambda x: (-len(x), x))
    spoken = [x for x in labels if not any(c.isdigit() for c in x)]
    lines = []
    if spoken:
        lines.append("· 称呼：" + "、".join(spoken[:3]))
    roles = await bot.store.member_roles_for(group_id)
    role = {"owner": "群主", "admin": "管理员"}.get(roles.get(uid))
    if role:
        lines.append(f"· 群身份：{role}")
    if uid in bot.settings.owner_set:
        lines.append("· 身份：你的主人")
    profile = await bot.store.get_profile(uid)
    seen_fact_lines: set[str] = set()
    if profile:
        # Facts are conclusions from an earlier extraction; keep only a
        # couple and leave room for the dated raw lines below.
        fact_cap = max(0, min(3, limit - len(lines) - 2))
        facts = 0
        for fact in profile.facts:
            if facts >= fact_cap:
                break
            if not isinstance(fact, dict):
                continue
            if not fact_visibility(fact, int(group_id or 0)):
                continue
            if memory_expired(fact, int(before or time.time())):
                continue
            key = str(fact.get("key") or "").strip()
            value = str(fact.get("value") or "").strip()
            if not key or not value or key in ("称呼", "群身份"):
                continue
            source_group = fact.get("group_id")
            if source_group and int(source_group) not in sources:
                continue
            if not _safe(key + "：" + value, bot.settings.blocked_keyword_list):
                continue
            source_ts = fact.get("source_ts")
            stamp = _day(source_ts, tz) if source_ts else "旧档案，时间不明"
            line = f"· 档案（{stamp}）{key}：{value[:60]}"
            if line not in seen_fact_lines:
                seen_fact_lines.add(line)
                lines.append(line)
            facts += 1
    # Memory v2 stores established facts in person_memories rather than the
    # retired profiles.facts JSON.  Include visible, unexpired active facts
    # in the person card as well.
    try:
        mem_rows = await bot.store.db.execute_fetchall(
            """SELECT * FROM person_memories
               WHERE user_id=? AND status='active'
               ORDER BY mention_count DESC, last_seen_ts DESC, id DESC LIMIT 30""",
            (int(uid),),
        )
    except Exception:  # noqa: BLE001
        mem_rows = []
    mem_cap = max(0, min(5, limit - len(lines) - 2)) + facts
    for row in mem_rows:
        if facts >= mem_cap:
            break
        fact = {
            "visibility": row["visibility"],
            "scope": row["scope"],
            "origin_group_id": row["origin_group_id"],
            "allowed_groups": row["allowed_groups"],
            "valid_to": row["valid_to"],
            "status": row["status"],
            "decay_class": row["decay_class"],
            "salience": row["salience"],
            "last_reinforced_at": row["last_reinforced_at"],
            "last_seen_ts": row["last_seen_ts"],
            "source_scope": row["source_scope"],
            "witnessed_by": row["witnessed_by"],
            "disclosure_scope": row["disclosure_scope"],
            "confidence": row["confidence"],
            "group_id": row["origin_group_id"],
        }
        if not fact_visibility(fact, int(group_id or 0)):
            continue
        try:
            from ..social import memory_allowed

            witnessed = json.loads(fact["witnessed_by"] or "[]")
            if not memory_allowed(
                {
                    **fact,
                    "witnessed_by": witnessed,
                },
                requester_id=0,
                group_id=int(group_id or 0),
                owner_ids=getattr(bot.settings, "owner_set", set()),
            ):
                continue
        except Exception:  # noqa: BLE001 - fall back to existing visibility gate
            pass
        if float(fact["confidence"] or 0.8) < 0.65:
            continue
        if memory_expired(fact, int(before or time.time())):
            continue
        if effective_salience(fact, int(before or time.time())) < 0.05:
            continue
        key = str(row["key_label"] or "").strip()
        val = str(row["statement"] or "").strip()
        if not val or not _safe(val, bot.settings.blocked_keyword_list):
            continue
        stamp = _day(int(row["last_seen_ts"] or 0), tz) if row["last_seen_ts"] else "旧档案"
        line = f"· 档案（{stamp}）{key or '记忆'}：{val[:80]}"
        if line not in seen_fact_lines:
            seen_fact_lines.add(line)
            lines.append(line)
        facts += 1
    scene_rows = await bot.store.db.execute_fetchall(
        """SELECT group_id,started_ts,topic,summary FROM memory_scenes
           WHERE EXISTS (SELECT 1 FROM json_each(memory_scenes.participants)
                         WHERE CAST(value AS INTEGER)=?)
             AND group_id IN (SELECT CAST(value AS INTEGER) FROM json_each(?))
             AND started_ts < ?
           ORDER BY started_ts DESC, id DESC LIMIT 4""",
        (int(uid), json.dumps(sorted(int(g) for g in sources)), int(before)),
    )
    if scene_rows:
        for _gid, ts, topic, summary in scene_rows:
            value = _evidence_text(str(summary or ""))
            if not value or not _safe(value, bot.settings.blocked_keyword_list):
                continue
            label = f"场景（{topic}）" if topic else "场景"
            lines.append(f"· {_day(ts, tz)} · {label}：{value[:90]}")
            if len(lines) >= max(1, limit):
                break
    elif sources:
        marks = ",".join("?" for _ in sources)
        rows = await bot.store.db.execute_fetchall(
            f"""SELECT group_id,ts,kind,text,expires_at FROM episodes
                WHERE user_id=? AND group_id IN ({marks})
                  AND superseded=0 AND ts<?
                ORDER BY ts DESC LIMIT 10""",
            (int(uid), *[int(g) for g in sources], int(before)),
        )
        seen = set()
        for gid, ts, kind, text, expires_at in rows:
            value = _evidence_text(text)
            if not value or value in seen:
                continue
            seen.add(value)
            if not _safe(value, bot.settings.blocked_keyword_list):
                continue
            label = _KIND.get(str(kind), "原话")
            if expires_at and int(expires_at) <= int(time.time()) and kind in ("plan", "status"):
                label = "已过时"
            lines.append(f"· {_day(ts, tz)} · {label}：{value}")
            if len(lines) >= max(1, limit):
                break
    if sources and len(lines) < limit:
        try:
            marks = ",".join("?" for _ in sources)
            entities = await bot.store.db.execute_fetchall(
                f"""SELECT e.name,e.kind,SUM(ue.weight) AS weight
                    FROM user_entities ue JOIN entities e ON e.id=ue.entity_id
                    WHERE ue.user_id=? AND ue.group_id IN ({marks})
                    GROUP BY e.id ORDER BY weight DESC, e.name LIMIT 3""",
                (int(uid), *[int(g) for g in sources]),
            )
            shown = [
                f"{row[0]}（{row[1]}）"
                for row in entities
                if row[0] and not is_blocked(str(row[0]), bot.settings.blocked_keyword_list)
            ]
            if shown:
                lines.append("· 常提到：" + "、".join(shown))
        except Exception:  # noqa: BLE001 - graph expansion is best-effort
            pass
    if not lines:
        return [f"· 只知道「{name}」这个名字，没有可确认的记录。"]
    return lines


async def _counter(bot, group_id, speaker, before, query, sources, limit, tz):
    """Find opposing/old/uncertain claims relevant to a query."""
    terms = [t for t in re.split(r"[\s,，。.!！?？、；;：:]+", query) if len(t) >= 2]
    lines: list[str] = []
    if terms:
        clauses = " OR ".join("statement LIKE ? OR key_label LIKE ?" for _ in terms[:3])
        args: list[Any] = []
        for term in terms[:3]:
            args += [f"%{term}%", f"%{term}%"]
        try:
            rows = await bot.store.db.execute_fetchall(
                f"""SELECT id,user_id,statement,status,key_label,visibility,
                           origin_group_id,allowed_groups,valid_to,last_seen_ts,
                           source_scope,witnessed_by,disclosure_scope,confidence
                    FROM person_memories
                    WHERE status IN ('uncertain','superseded') AND ({clauses})
                      AND (valid_to=0 OR valid_to>?)
                    ORDER BY updated_at DESC, id DESC LIMIT 12""",
                [*args, int(before or time.time())],
            )
        except Exception:  # noqa: BLE001
            rows = []
        for r in rows:
            fact = {
                "visibility": r["visibility"],
                "scope": "global",
                "origin_group_id": r["origin_group_id"],
                "allowed_groups": r["allowed_groups"],
                "source_scope": r["source_scope"],
                "witnessed_by": r["witnessed_by"],
                "disclosure_scope": r["disclosure_scope"],
                "confidence": r["confidence"],
                "group_id": r["origin_group_id"],
            }
            if not fact_visibility(fact, int(group_id or 0)):
                continue
            try:
                from ..social import memory_allowed

                if not memory_allowed(
                    {**fact, "witnessed_by": json.loads(fact["witnessed_by"] or "[]")},
                    requester_id=int(speaker or 0),
                    group_id=int(group_id or 0),
                    owner_ids=getattr(bot.settings, "owner_set", set()),
                ):
                    continue
            except Exception:  # noqa: BLE001
                pass
            if float(fact["confidence"] or 0.8) < 0.65:
                continue
            text = _evidence_text(str(r["statement"] or ""))
            if not _safe(text, bot.settings.blocked_keyword_list):
                continue
            label = "旧说法" if r["status"] == "superseded" else "待确认"
            lines.append(f"· {label}（{r['key_label'] or '记忆'}）：{text[:70]}")
            if len(lines) >= limit:
                break
    if lines:
        return lines
    return await _search(
        bot, group_id, speaker, before, query, sources, limit, tz
    )


async def _context(
    bot, group_id, speaker, before, query, sources, limit, tz, subject_qq=0
):
    """Event-thread timeline plus its progress events for a query."""
    lines: list[str] = []
    terms = [t for t in re.split(r"[\s,，。.!！?？、；;：:]+", query) if len(t) >= 2]
    subject = int(subject_qq or 0)
    try:
        if terms and subject > 0:
            clauses = " OR ".join(
                "topic LIKE ? OR goal LIKE ? OR description LIKE ?" for _ in terms[:2]
            )
            args: list[Any] = []
            for term in terms[:2]:
                args += [f"%{term}%", f"%{term}%", f"%{term}%"]
            rows = await bot.store.db.execute_fetchall(
                f"""SELECT * FROM memory_threads
                    WHERE subject_qq=?
                      AND group_id IN (SELECT CAST(value AS INTEGER) FROM json_each(?))
                      AND ({clauses})
                    ORDER BY last_event_at DESC, id DESC LIMIT 4""",
                [subject, json.dumps(sorted(int(g) for g in sources)), *args],
            )
        else:
            rows = []
        for t in rows:
            status = str(t["status"] or "open")
            topic = str(t["topic"] or "").strip()
            goal = str(t["goal"] or "").strip()
            text = _evidence_text((topic + "：" + goal).strip("："))
            if text and _safe(text, bot.settings.blocked_keyword_list):
                lines.append(f"· 事件主线（{status}）：{text[:70]}")
            events = await bot.store.db.execute_fetchall(
                """SELECT event_type,description,occurred_at FROM thread_events
                   WHERE thread_id=? ORDER BY occurred_at ASC, id ASC LIMIT 4""",
                (int(t["id"]),),
            )
            for ev in events:
                desc = _evidence_text(str(ev["description"] or ""))
                if not desc or not _safe(desc, bot.settings.blocked_keyword_list):
                    continue
                lines.append(
                    f"· {_day(int(ev['occurred_at'] or 0), tz)} 进展"
                    f"（{ev['event_type']}）：{desc[:70]}"
                )
                if len(lines) >= limit:
                    break
            if len(lines) >= limit:
                break
    except Exception:  # noqa: BLE001 - old database before migration
        lines = []
    if lines:
        return lines[:limit]
    return await _events(
        bot, group_id, speaker, before, query, sources, limit, tz
    )


async def _display_names(bot, groups, uids):
    """(group, uid) -> a usable public name; global fallback under (0, uid)."""
    out = {}
    uids = {int(u) for u in uids if int(u)}
    if not uids:
        return out
    gids = [int(g) for g in groups]
    if gids:
        marks = ",".join("?" for _ in gids)
        rows = await bot.store.db.execute_fetchall(
            f"""SELECT group_id,user_id,qq_nickname,card,names FROM member_names
                WHERE group_id IN ({marks})""",
            gids,
        )
        for gid, uid, nick, card, old in rows:
            uid = int(uid)
            if uid not in uids:
                continue
            try:
                history = json.loads(old or "[]")
            except (TypeError, ValueError):
                history = []
            for label in (card, nick, *(history or [])):
                if isinstance(label, str) and usable_name(label):
                    value = clean(label)
                    if value and not value.isdigit():
                        out[(int(gid), uid)] = value
                        break
    missing = uids - {uid for (_gid, uid) in out}
    if missing:
        marks = ",".join("?" for _ in missing)
        rows = await bot.store.db.execute_fetchall(
            f"SELECT user_id,nickname,aliases FROM profiles WHERE user_id IN ({marks})",
            list(missing),
        )
        for uid, nick, aliases in rows:
            try:
                history = json.loads(aliases or "[]")
            except (TypeError, ValueError):
                history = []
            for label in (nick, *(history or [])):
                if isinstance(label, str) and usable_name(label):
                    value = clean(label)
                    if value and not value.isdigit():
                        out[(0, int(uid))] = value
                        break
    return out


async def _events(bot, group_id, speaker, before, query, sources, limit, tz):
    """Recent management/interaction events (mute/kick/recall/poke)."""
    q = _AT_QQ.sub(" ", query or "").strip()
    if not q:
        return []
    kinds = ("mute", "unmute", "kick", "recall", "poke")
    for word, found in (
        ("禁言", ("mute",)),
        ("解禁", ("unmute",)),
        ("踢", ("kick",)),
        ("撤回", ("recall",)),
        ("拍", ("poke",)),
        ("回复", ("reply",)),
        ("@", ("at",)),
    ):
        if word in q:
            kinds = found
            break
    sources = [int(g) for g in sources]
    marks = ",".join("?" for _ in sources)
    kmarks = ",".join("?" for _ in kinds)
    rows = await bot.store.db.execute_fetchall(
        f"""SELECT group_id,src_user,dst_user,kind,ts FROM edge_events
            WHERE group_id IN ({marks}) AND ts<? AND kind IN ({kmarks})
            ORDER BY ts DESC LIMIT 40""",
        (*sources, int(before), *kinds),
    )
    if not rows:
        return []
    targets = set()
    person_q = q
    for word in ("禁言", "解禁", "踢", "撤回", "拍", "回复", "@", "某人"):
        person_q = person_q.replace(word, " ")
    for term in _private_terms(person_q):
        uid, _labels = await _resolve_person(bot, sources, term, before)
        if uid:
            targets.add(int(uid))
    if targets:
        rows = [row for row in rows if int(row[1]) in targets or int(row[2]) in targets]
    uids = {int(row[1]) for row in rows} | {int(row[2]) for row in rows}
    names = await _display_names(bot, sources, uids)
    bot_id = int(
        getattr(getattr(bot, "recall", None), "bot_id", 0)
        or getattr(bot.settings, "bot_qq", 0)
        or 0
    )
    owners = getattr(bot.settings, "owner_set", set())
    blocked = bot.settings.blocked_keyword_list

    def who(gid, uid):
        uid = int(uid)
        if bot_id and uid == bot_id:
            return "你"
        if uid in owners:
            return "主人"
        return names.get((int(gid), uid)) or names.get((0, uid)) or "某人"

    lines = []
    for gid, src, dst, kind, ts in rows:
        src, dst = int(src), int(dst)
        if not src or not dst or src == dst:
            continue
        a, b = who(gid, src), who(gid, dst)
        if kind == "mute":
            action = f"{a} 禁言了 {b}"
        elif kind == "unmute":
            action = f"{a} 解除了 {b} 的禁言"
        elif kind == "kick":
            action = f"{a} 把 {b} 踢出了群"
        elif kind == "recall":
            action = f"{a} 撤回了 {b} 的一条消息"
        elif kind == "poke":
            action = f"{a} 拍了拍 {b}"
        elif kind == "at":
            action = f"{a} 在群里 @ 了 {b}"
        else:
            action = f"{a} 回复了 {b}"
        where = bot.settings.group_name_map.get(int(gid), f"群{gid}")
        line = f"· {_day(ts, tz)} · {where} · {action}"
        if is_blocked(line, blocked):
            continue
        lines.append(line)
        if len(lines) >= max(1, limit):
            break
    return lines


async def execute_requests(
    bot,
    group_id: int,
    speaker: int,
    before: int,
    requests,
    *,
    sources=None,
    tz=None,
) -> tuple[str, int]:
    """Answer the model's recall requests from stored rows only."""
    settings = bot.settings
    requests = parse_requests(
        requests, max_queries=int(settings.memory_recall_max_queries)
    )
    if not requests:
        return "", 0
    if sources is None:
        scope = getattr(bot, "rooms", None)
        sources = await scope.sources(group_id) if scope else {group_id: 0}
    if not sources or (group_id and group_id not in sources):
        return "这里没有可分享的记忆。", 0
    tz = tz or getattr(bot, "tz", _TZ)
    max_lines = max(1, int(settings.memory_recall_max_lines))
    max_chars = max(100, int(settings.memory_recall_max_chars))
    lines: list[str] = []
    for request in requests:
        remaining = max_lines - len(lines)
        if remaining <= 0:
            break
        if request["op"] == "search":
            found = await _search(
                bot,
                group_id or next(iter(sources)),
                speaker,
                before,
                request["query"],
                sources,
                remaining,
                tz,
            )
        elif request["op"] == "person":
            found = await _person(
                bot,
                group_id,
                before,
                request["name"],
                sources,
                remaining,
                tz,
            )
        elif request["op"] == "counter":
            found = await _counter(
                bot,
                group_id,
                speaker,
                before,
                request["query"],
                sources,
                remaining,
                tz,
            )
        elif request["op"] == "context":
            target_uid, _label = await _resolve_person(
                bot, sources, request["query"], before
            )
            found = await _context(
                bot,
                group_id,
                speaker,
                before,
                request["query"],
                sources,
                remaining,
                tz,
                subject_qq=int(target_uid) if target_uid else int(speaker),
            )
        elif request["op"] == "diary":
            found = await _diary(bot, before, request["query"], remaining, tz)
        else:
            found = await _events(
                bot,
                group_id,
                speaker,
                before,
                request["query"],
                sources,
                remaining,
                tz,
            )
        for line in found:
            if line not in lines:
                lines.append(line)
    if not lines:
        return "没有找到可确认的记录。", 0
    # A person card may legitimately use all lines; the cap is a hard cap.
    text = "\n".join(lines[:max_lines])
    real = [
        line
        for line in lines[:max_lines]
        if line.startswith("· ")
        and not re.search(
            "不认识这个称呼|有好几个人都叫|只知道「|没有找到可确认", line
        )
    ]
    return text[:max_chars], len(real)


def _private_terms(text: str) -> list[str]:
    """Words worth looking up in a private message ("滑稽 滑老师 教信奥的")."""
    parts = re.split(r"[\s,，。.!！?？、；;：:()（）\[\]【】\"'“”]+", text or "")
    out = []
    for part in parts:
        part = part.strip()
        if 2 <= len(part) <= 20 and not part.isdigit() and part not in _GENERIC:
            out.append(part)
    return out[:8]


async def private_context(
    bot,
    before: int,
    text: str,
    sources,
    *,
    limit: int = 5,
    max_chars: int = 900,
) -> str:
    """A compact "who/what is this" card for private chat, from one brain.

    Private chat has no current room, so this looks across every whitelisted
    room's profiles/roles and returns matching people, not a room dump.
    """
    terms = _private_terms(text)
    if not terms or not sources:
        return ""
    source_ids = {int(g) for g in sources}
    profiles: dict[int, tuple] = {}
    score: dict[int, int] = {}
    for term in terms:
        rows = await bot.store.db.execute_fetchall(
            """SELECT user_id,nickname,aliases,facts,group_ids FROM profiles
               WHERE nickname LIKE ? OR aliases LIKE ? OR facts LIKE ?
               LIMIT 40""",
            (f"%{term}%", f"%{term}%", f"%{term}%"),
        )
        for uid, nick, aliases, facts, group_ids in rows:
            try:
                gids = json.loads(group_ids or "[]")
            except (TypeError, ValueError):
                gids = []
            if not any(int(g) in source_ids for g in gids if str(g).lstrip("-").isdigit()):
                continue
            uid = int(uid)
            profiles[uid] = (nick, aliases, facts)
            # A name/alias hit is stronger than a passing mention inside facts.
            try:
                labels = json.loads(aliases or "[]")
            except (TypeError, ValueError):
                labels = []
            named = term in clean(str(nick or "")) or any(
                isinstance(label, str) and term in clean(label) for label in labels
            )
            score[uid] = score.get(uid, 0) + (2 if named else 1)
        mem_rows = await bot.store.db.execute_fetchall(
            """SELECT m.user_id,p.nickname,p.aliases,p.group_ids,m.key_label,m.statement
               FROM person_memories m JOIN profiles p ON p.user_id=m.user_id
               WHERE m.status='active' AND (m.statement LIKE ? OR m.key_label LIKE ?)
               LIMIT 60""",
            (f"%{term}%", f"%{term}%"),
        )
        for uid, nick, aliases, group_ids, key_label, statement in mem_rows:
            try:
                gids = json.loads(group_ids or "[]")
            except (TypeError, ValueError):
                gids = []
            if not any(int(g) in source_ids for g in gids if str(g).lstrip("-").isdigit()):
                continue
            uid = int(uid)
            existing = profiles.get(uid)
            if existing is None:
                profiles[uid] = (
                    nick,
                    aliases,
                    json.dumps(
                        [{"key": key_label or "记忆", "value": statement}],
                        ensure_ascii=False,
                    ),
                )
            else:
                try:
                    facts = json.loads(existing[2] or "[]")
                except (TypeError, ValueError):
                    facts = []
                if not any(
                    isinstance(f, dict) and f.get("value") == statement
                    for f in facts
                ):
                    facts.append({"key": key_label or "记忆", "value": statement})
                profiles[uid] = (
                    existing[0],
                    existing[1],
                    json.dumps(facts, ensure_ascii=False),
                )
            score[uid] = score.get(uid, 0) + 1
    if not profiles:
        return ""
    ordered = sorted(score, key=lambda uid: (-score[uid], uid))[: max(1, limit)]
    marks = ",".join("?" for _ in ordered)
    role_rows = await bot.store.db.execute_fetchall(
        f"""SELECT user_id,group_id,role FROM member_roles
            WHERE user_id IN ({marks})""",
        ordered,
    )
    roles: dict[int, list[str]] = defaultdict(list)
    for uid, gid, role in role_rows:
        if int(gid) not in source_ids:
            continue
        if role in ("owner", "admin"):
            where = bot.settings.group_name_map.get(int(gid), f"群{gid}")
            roles[int(uid)].append(f"{where}{'群主' if role == 'owner' else '管理员'}")
    lines = []
    blocked = bot.settings.blocked_keyword_list
    for uid in ordered:
        nick, aliases, facts_raw = profiles[uid]
        try:
            alias_list = json.loads(aliases or "[]")
        except (TypeError, ValueError):
            alias_list = []
        labels = []
        for label in (nick, *(alias_list or [])):
            if not isinstance(label, str) or not usable_name(label):
                continue
            value = clean(label)
            if value and value not in _GENERIC and not value.isdigit() and value not in labels:
                labels.append(value)
        if not labels:
            continue
        line = "· " + "、".join(labels[:2])
        if roles.get(uid):
            line += "；群身份：" + "、".join(roles[uid][:3])
        try:
            facts = json.loads(facts_raw or "[]")
        except (TypeError, ValueError):
            facts = []
        kept = []
        for fact in facts:
            if not isinstance(fact, dict):
                continue
            key = str(fact.get("key") or "").strip()
            value = str(fact.get("value") or "").strip()
            if not key or not value or key in ("称呼", "群身份"):
                continue
            value = re.sub(r"(?<!\d)\d{5,12}(?!\d)", "某人", _AT_QQ.sub("某人", value))
            if is_blocked(value, blocked):
                continue
            kept.append(f"{key}：{value[:60]}")
            if len(kept) >= 3:
                break
        if kept:
            line += "；" + "；".join(kept)
        lines.append(line)
    return "\n".join(lines)[:max_chars]



