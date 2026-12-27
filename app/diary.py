"""Daily diary: summarize the day, reflect/reason, and associate with memory.

The diary is written at night from the day's group conversations. During
writing it repeatedly calls the memory system with self-generated queries.
When memory is retrieved later, a diary is injected only when it clears a
relevance/time gate as a peer of ordinary memory (weight 1.0, measured on 50
real-chat scenarios).
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any

from .social import tokens

log = logging.getLogger(__name__)

DIARY_MAX_CHARS = 1200
DAY_CHARS_BUDGET = 9000
RULES = (
    "写日记时用第一人称，只写今天真实发生的事，不要编造没发生的细节；"
    "但要有自己的思考和推理：这些人为什么这么说、事情之间有什么关系、你从中想到了什么；"
    "还要自然地把今天和过去联系起来（你查到/想起来的旧事、旧日记）。"
)


DIARY_AVAILABLE_HOUR = 4
DIARY_SCORE_FLOOR = 0.25
# Experiment on 50 real-chat scenarios: weight 1.0 (peer to ordinary memory)
# beats both always-top priority and low weights (0.25-0.75).
DIARY_WEIGHT = 1.0
_STOP_PHRASES = (
    "为什么", "怎么样", "什么样", "什么", "怎么", "怎样", "为何", "哪里", "哪个",
    "哪些", "哪位", "多少", "几个", "几次", "几天", "多久", "几题", "几级", "几块",
    "这个", "那个", "这些", "那些", "这样", "那样", "这里", "那里", "我们", "你们",
    "他们", "她们", "大家", "自己", "有人", "一个", "一下", "一些", "一点", "有点",
    "今天", "昨天", "明天", "今晚", "昨晚", "前天", "最近", "这几天", "这阵子",
    "现在", "时候", "群里", "里面", "外面", "早上", "中午", "晚上", "早安", "晚安",
    "发生", "事情", "回事", "知道", "觉得", "感觉", "应该", "可能", "真的", "好像",
    "已经", "可以", "还是", "但是", "因为", "所以", "然后", "而且", "不过", "正在",
    "告诉", "说说", "问问", "看看", "想想", "推荐", "一部", "好看的", "电影",
)
_CN_RUN = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")
_DROP_CHARS = set(
    "的了是在我你他她它们这那有和就也都很不没要会能想说道去来做看听给把被让着过吗呢吧啊呀嘛哦嗯么个一"
)


def content_tokens(text: str) -> set[str]:
    """Content terms: ascii words/numbers and Chinese bigrams without fillers."""
    value = str(text or "").casefold()
    for phrase in sorted(_STOP_PHRASES, key=len, reverse=True):
        value = value.replace(phrase, " ")
    out: set[str] = set()
    for word in _CN_RUN.findall(value):
        if word.isascii():
            if len(word) >= 2:
                out.add(word)
            continue
        chars = [ch for ch in word if ch not in _DROP_CHARS]
        if len(chars) > 1:
            out.update(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return out


class DiaryService:
    def __init__(self, *, store: Any, router: Any = None, settings: Any, tz: tzinfo | None = None):
        self.store = store
        self.router = router
        self.settings = settings
        self.tz = tz or timezone.utc

    # ---------- day data ----------

    def day_bounds(self, day: str) -> tuple[int, int]:
        dt = datetime.strptime(str(day), "%Y-%m-%d").replace(tzinfo=self.tz)
        start = int(dt.timestamp())
        end = int((dt + timedelta(days=1)).timestamp())
        return start, end

    async def collect_day(self, day: str) -> dict[str, Any]:
        start, end = self.day_bounds(day)
        try:
            rows = await self.store.db.execute_fetchall(
                "SELECT m.group_id,m.user_id,m.nickname,m.content,m.ts,m.is_bot FROM messages m "
                "WHERE m.ts>=? AND m.ts<? "
                "AND NOT EXISTS (SELECT 1 FROM optouts o WHERE o.user_id=m.user_id) "
                "AND m.ts > COALESCE((SELECT CAST(value AS INTEGER) FROM meta "
                "WHERE key='forgotten_before:' || m.user_id),0) "
                "ORDER BY m.ts,m.id",
                (start, end),
            )
        except Exception:  # noqa: BLE001
            rows = []
        names = getattr(self.settings, "group_name_map", {}) or {}
        boost = set(getattr(self.settings, "memory_boost_group_set", set()) or set())
        whitelist = set(getattr(self.settings, "group_whitelist_set", set()) or set())
        lurk = set(getattr(self.settings, "memory_lurk_group_set", set()) or set())
        silent = set(getattr(self.settings, "silent_group_set", set()) or set())
        by_group: dict[int, list[Any]] = {}
        for row in rows:
            gid = int(row["group_id"] or 0)
            if not gid:
                continue
            if whitelist and gid not in whitelist:
                continue
            # lurk = do not read/remember; silent rooms are observation-only
            # and must not leak their content into global prose through a diary.
            if gid in lurk or gid in silent:
                continue
            by_group.setdefault(gid, []).append(row)
        # Boost groups first, then busier groups; cap total transcript chars.
        ordered = sorted(
            by_group.items(),
            key=lambda item: (0 if item[0] in boost else 1, -len(item[1])),
        )
        blocks: list[str] = []
        used = 0
        included_groups: list[str] = []
        total_msgs = 0
        for gid, items in ordered:
            label = str(names.get(gid) or f"群{gid}")
            lines: list[str] = []
            used_here = 0
            for row in items[-80:]:
                content = str(row["content"] or "").replace("\n", " ").strip()
                if not content:
                    continue
                # Skip raw media-only placeholders unless they carry text.
                if content in ("[图片]", "[表情]", "[表情包]"):
                    continue
                stamp = datetime.fromtimestamp(int(row["ts"] or 0), self.tz).strftime("%H:%M")
                who = "我" if row["is_bot"] else str(row["nickname"] or row["user_id"])
                line = f"[{stamp}] {who}: {content[:120]}"
                if used_here + len(line) > 1400:
                    break
                lines.append(line)
                used_here += len(line)
            if not lines:
                continue
            block = f"—— {label} ——\n" + "\n".join(lines)
            if used + len(block) > DAY_CHARS_BUDGET and blocks:
                break
            blocks.append(block)
            used += len(block)
            included_groups.append(label)
            total_msgs += len(items)
        return {
            "day": day,
            "transcript": "\n\n".join(blocks),
            "groups": included_groups,
            "messages": total_msgs,
        }

    # ---------- retrieval ----------

    @staticmethod
    def _terms(query: str) -> list[str]:
        return sorted(content_tokens(query))[:24]

    @staticmethod
    def _day_recall_intent(query: str) -> bool:
        q = str(query or "")
        return bool(
            re.search(
                r"[?？]|什么|怎么|为什么|哪|谁|多少|吗|呢|记得|说说|聊聊|"
                r"发生|过得|回事|怎么样|做了|干了|聊了|情况|回忆|日记",
                q,
            )
        )

    def _time_anchor(self, query: str, query_date: str) -> dict[str, Any]:
        """Resolve 昨天/昨晚/前天 and explicit dates relative to query_date."""
        q = str(query or "")
        today = datetime.strptime(query_date, "%Y-%m-%d").date()
        targets: list[str] = []
        explicit = False

        def add(day):
            nonlocal explicit
            value = day.strftime("%Y-%m-%d")
            if value not in targets:
                targets.append(value)
            explicit = True

        if "大前天" in q:
            add(today - timedelta(days=3))
        if any(w in q for w in ("前天", "前晚")):
            add(today - timedelta(days=2))
        if any(w in q for w in ("昨天", "昨日", "昨晚", "昨夜")):
            add(today - timedelta(days=1))
        if any(w in q for w in ("今天", "今日", "今晚")):
            add(today)
        year = today.year
        for word, suffix in (
            ("平安夜", "12-24"),
            ("圣诞夜", "12-25"),
            ("圣诞节", "12-25"),
        ):
            if word in q:
                targets.append(f"{year}-{suffix}")
                explicit = True
        for match in re.finditer(r"(?:(\d{4})[-/])?(\d{1,2})月(\d{1,2})[日号]", q):
            yy = int(match.group(1)) if match.group(1) else year
            try:
                value = datetime(yy, int(match.group(2)), int(match.group(3))).strftime(
                    "%Y-%m-%d"
                )
            except ValueError:
                continue
            if value not in targets:
                targets.append(value)
            explicit = True
        for match in re.finditer(r"(\d{4})-(\d{2})-(\d{2})", q):
            try:
                value = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3))).strftime(
                    "%Y-%m-%d"
                )
            except ValueError:
                continue
            if value not in targets:
                targets.append(value)
            explicit = True
        recent_days = 7 if any(w in q for w in ("最近", "这几天", "这阵子", "近来", "近期")) else 0
        return {
            "targets": targets,
            "explicit": explicit,
            "recent_days": recent_days,
        }

    @staticmethod
    def _available_ts(date: str, tz: tzinfo) -> int:
        """A diary for day D is written after D ends (~04:00 on D+1)."""
        day = datetime.strptime(str(date), "%Y-%m-%d") + timedelta(days=1)
        return int(day.replace(hour=DIARY_AVAILABLE_HOUR, tzinfo=tz).timestamp())

    async def _diary_rows(self, before_date: str | None = None) -> list[dict[str, Any]]:
        try:
            rows = await self.store.db.execute_fetchall(
                "SELECT date,title,content,mood,associations,model,created_at,updated_at "
                "FROM diaries ORDER BY date DESC"
            )
        except Exception:  # noqa: BLE001
            return []
        out = []
        for row in rows:
            date = str(row["date"] or "")
            if before_date and date >= before_date:
                continue
            out.append(
                {
                    "date": date,
                    "title": str(row["title"] or ""),
                    "content": str(row["content"] or ""),
                    "mood": str(row["mood"] or ""),
                    "associations": str(row["associations"] or "[]"),
                    "created_at": int(row["created_at"] or 0),
                    "updated_at": int(row["updated_at"] or 0),
                }
            )
        return out

    async def search_diaries(
        self,
        query: str,
        *,
        limit: int = 3,
        before_date: str | None = None,
        before_ts: int | None = None,
        explicit: bool = False,
    ) -> list[dict[str, Any]]:
        """Content-gated, time-aware diary search.

        Policy measured on 50 real-chat scenarios: an ordinary keyword hit is
        not enough (questions like "今天好冷" falsely pulled old diaries).
        A diary is proactively injected only when:
          - the question anchors an explicit day (昨天/昨晚/12月25日/平安夜…)
            and the diary for that day is available, or
          - at least two distinct content terms match and the IDF-weighted
            coverage clears DIARY_SCORE_FLOOR.
        There is no "always top" priority; diary competes at weight 1.0 with
        ordinary memory. Explicit requests (recall op diary) can flip to a
        dated page even without content words.
        """
        now_ts = int(before_ts if before_ts is not None else time.time())
        if before_date is not None and before_ts is None:
            query_date = str(before_date)
            query_dt = datetime.strptime(query_date, "%Y-%m-%d").replace(
                hour=4, tzinfo=self.tz
            )
            now_ts = int(query_dt.timestamp())
        else:
            query_dt = datetime.fromtimestamp(now_ts, self.tz)
            query_date = query_dt.strftime("%Y-%m-%d")
        anchor = self._time_anchor(query, query_date)
        day_recall = self._day_recall_intent(query)
        target_lookup = bool(anchor["targets"] and (explicit or day_recall))
        q = content_tokens(query)
        rows = await self._diary_rows(before_date)
        # Availability: only diaries written before the moment being queried.
        if before_date is None:
            rows = [
                row
                for row in rows
                if self._available_ts(row["date"], self.tz) <= now_ts
            ]
        if not rows:
            return []
        row_tokens = []
        df: dict[str, int] = {}
        for row in rows:
            toks = content_tokens(f"{row['title']} {row['content']}")
            row_tokens.append(toks)
            for term in toks:
                df[term] = df.get(term, 0) + 1
        n = len(rows)
        idf = {
            term: math.log(1.0 + n / (1.0 + count)) for term, count in df.items()
        }
        query_weight = sum(idf.get(term, math.log(1.0 + n)) for term in q)
        scored: list[dict[str, Any]] = []
        for row, toks in zip(rows, row_tokens):
            matched = [term for term in q if term in toks]
            weight = idf.get
            base = (
                sum(weight(term, math.log(1.0 + n)) for term in matched) / query_weight
                if query_weight > 0
                else 0.0
            )
            date = row["date"]
            time_hit = bool(target_lookup and date in anchor["targets"])
            if time_hit:
                score = base + 2.0
            elif anchor["recent_days"]:
                age = max(
                    0,
                    (
                        query_dt.date()
                        - datetime.strptime(date, "%Y-%m-%d").date()
                    ).days,
                )
                score = min(
                    1.0,
                    base
                    + 0.10
                    * math.exp(-max(0, age - 1) / 3.0) * (1.0 if matched else 0.0),
                )
            else:
                score = base
            if target_lookup:
                # Asking about a specific day only ever opens that day's page.
                valid = time_hit
            elif explicit:
                valid = bool(
                    len(matched) >= 2
                    or score >= DIARY_SCORE_FLOOR
                    or (anchor["recent_days"] and matched)
                )
            else:
                valid = bool(len(matched) >= 2)
            if not valid:
                continue
            if not explicit and score < DIARY_SCORE_FLOOR:
                continue
            scored.append(
                dict(
                    row,
                    score=round(score, 4),
                    base=round(base, 4),
                    time_hit=time_hit,
                    hits=len(matched),
                    matched=matched,
                )
            )
        if explicit and not scored and anchor["recent_days"]:
            # "翻最近几天的日记" with no content words: return latest pages.
            for row in rows[: limit]:
                if row["date"] <= query_date:
                    scored.append(
                        dict(
                            row,
                            score=0.1,
                            base=0.0,
                            time_hit=False,
                            hits=0,
                            matched=[],
                        )
                    )
        timed = [item for item in scored if item["time_hit"]]
        if timed:
            # Explicit day question: only that day's page, not a lexical lookalike.
            scored = timed
        scored.sort(key=lambda item: (item["score"], item["date"]), reverse=True)
        return scored[:limit]

    async def search_memory(
        self, query: str, *, limit: int = 4, before_date: str | None = None
    ) -> list[dict[str, Any]]:
        """Retrieve associations for diary writing; diaries come first."""
        terms = self._terms(query)
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in await self.search_diaries(
            query, limit=2, before_date=before_date, explicit=True
        ):
            snippet = re.sub(r"\s+", " ", row["content"]).strip()[:260]
            key = f"diary:{row['date']}"
            if key not in seen:
                seen.add(key)
                out.append(
                    {
                        "kind": "diary",
                        "label": f"日记 {row['date']}《{row['title'] or '无题'}》",
                        "text": snippet,
                        "date": row["date"],
                        "weight": 10.0,
                    }
                )
        if not terms:
            return out[:limit]
        # Person memories (active only).
        try:
            marks = " OR ".join("statement LIKE ? OR key_label LIKE ?" for _ in terms[:4])
            args: list[Any] = []
            for term in terms[:4]:
                args += [f"%{term}%", f"%{term}%"]
            rows = await self.store.db.execute_fetchall(
                f"SELECT key_label,statement,last_seen_ts FROM person_memories "
                f"WHERE status='active' AND ({marks}) ORDER BY last_seen_ts DESC LIMIT 24",
                args,
            )
        except Exception:  # noqa: BLE001
            rows = []
        for row in rows:
            text = f"{row['key_label'] or '记忆'}：{row['statement'] or ''}".strip()
            key = "m:" + text[:80]
            if key in seen or not text:
                continue
            seen.add(key)
            out.append(
                {
                    "kind": "memory",
                    "label": "记忆",
                    "text": text[:200],
                    "date": datetime.fromtimestamp(
                        int(row["last_seen_ts"] or 0), self.tz
                    ).strftime("%Y-%m-%d")
                    if row["last_seen_ts"]
                    else "",
                    "weight": 1.0,
                }
            )
            if len(out) >= limit + 4:
                break
        # Scene summaries.
        try:
            marks = " OR ".join("summary LIKE ? OR topic LIKE ?" for _ in terms[:4])
            args = []
            for term in terms[:4]:
                args += [f"%{term}%", f"%{term}%"]
            rows = await self.store.db.execute_fetchall(
                f"SELECT topic,summary,started_ts FROM memory_scenes "
                f"WHERE ({marks}) ORDER BY started_ts DESC LIMIT 16",
                args,
            )
        except Exception:  # noqa: BLE001
            rows = []
        for row in rows:
            text = f"{row['topic'] or '场景'}：{row['summary'] or ''}".strip()
            key = "s:" + text[:80]
            if key in seen or not text:
                continue
            seen.add(key)
            out.append(
                {
                    "kind": "scene",
                    "label": "场景",
                    "text": text[:220],
                    "date": datetime.fromtimestamp(
                        int(row["started_ts"] or 0), self.tz
                    ).strftime("%Y-%m-%d")
                    if row["started_ts"]
                    else "",
                    "weight": 1.0,
                }
            )
        # Event threads.
        try:
            marks = " OR ".join("topic LIKE ? OR goal LIKE ?" for _ in terms[:3])
            args = []
            for term in terms[:3]:
                args += [f"%{term}%", f"%{term}%"]
            rows = await self.store.db.execute_fetchall(
                f"SELECT topic,goal,status FROM memory_threads "
                f"WHERE ({marks}) ORDER BY last_event_at DESC LIMIT 10",
                args,
            )
        except Exception:  # noqa: BLE001
            rows = []
        for row in rows:
            text = (
                f"{row['topic'] or '事件'}（{row['status'] or ''}）："
                f"{row['goal'] or ''}"
            ).strip()
            key = "t:" + text[:80]
            if key in seen or not text:
                continue
            seen.add(key)
            out.append(
                {
                    "kind": "thread",
                    "label": "事件主线",
                    "text": text[:220],
                    "date": "",
                    "weight": 1.0,
                }
            )
        out.sort(key=lambda item: -item["weight"])
        return out[:limit]

    async def diary_prompt_lines(
        self,
        query: str,
        *,
        limit: int = 2,
        before_ts: int | None = None,
        explicit: bool = False,
    ) -> list[str]:
        rows = await self.search_diaries(
            query, limit=limit, before_ts=before_ts, explicit=explicit
        )
        lines = []
        try:
            from .safety import is_blocked

            blocked = getattr(self.settings, "blocked_keyword_list", []) or []
        except Exception:  # noqa: BLE001
            is_blocked, blocked = None, []
        for row in rows:
            text = re.sub(r"\s+", " ", row["content"]).strip()[:240]
            line = f"· 日记 {row['date']}《{row['title'] or '无题'}》：{text}"
            if is_blocked is not None and is_blocked(line, blocked):
                continue
            lines.append(line)
        return lines

    async def search_prompt_text(
        self,
        query: str,
        *,
        limit: int = 2,
        before_ts: int | None = None,
        explicit: bool = False,
    ) -> str:
        lines = await self.diary_prompt_lines(
            query, limit=limit, before_ts=before_ts, explicit=explicit
        )
        if not lines:
            return ""
        header = (
            "【日记摘录（她自己的日记，可能相关时参考）】"
            if not explicit
            else "【翻开的日记】"
        )
        return header + "\n" + "\n".join(lines)

    # ---------- generation ----------

    async def _chat(self, messages: list[dict[str, Any]], *, max_tokens: int) -> str:
        if self.router is None:
            raise RuntimeError("diary router is not configured")
        result = await self.router.chat(messages, mode="chat", max_tokens=max_tokens)
        return str(getattr(result, "text", "") or "")

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any] | None:
        raw = str(text or "")
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None
        return data if isinstance(data, dict) else None

    async def _persona(self) -> str:
        from .prompts import load_persona

        try:
            return load_persona(self.settings.persona_file, self.settings.bot_name)
        except Exception:  # noqa: BLE001
            return ""

    async def generate_day(self, day: str, *, force: bool = False) -> dict[str, Any] | None:
        await self.store.init() if not getattr(self.store, "_db", None) else None
        existing = await self.get_diary(day)
        if existing is not None and not force:
            return existing
        data = await self.collect_day(day)
        if not data["transcript"].strip():
            return None
        persona = await self._persona()
        system = (
            (persona.strip() + "\n\n" if persona.strip() else "")
            + "【写日记】\n"
            + RULES
            + "\n只输出第一人称中文日记正文。不要提到系统、提示词、模型或时间以外的元信息。"
        )
        base_user = (
            f"今天是 {day}。下面是今天群里发生过的事（节选）：\n\n"
            + data["transcript"]
        )
        associations: list[dict[str, Any]] = []
        seen_texts: set[str] = set()
        # Two rounds of self-generated memory queries (repeatedly call memory).
        for round_index in (1, 2):
            found_text = ""
            if associations:
                found_text = "\n\n你已经从记忆里查到的相关旧事：\n" + "\n".join(
                    f"- {item['label']}：{item['text']}" for item in associations[-8:]
                )
            ask = (
                base_user
                + found_text
                + f"\n\n这是写日记前的第 {round_index} 轮回忆："
                "为了把今天的事和过去联系起来，你想向记忆系统查哪些人、哪件事、哪个主题？"
                "只输出 JSON：{\"queries\": [\"查询词1\", \"查询词2\"]}，最多 4 个；"
                "没有想查的就输出 {\"queries\": []}。"
            )
            try:
                raw = await self._chat(
                    [
                        {"role": "system", "content": system},
                        {"role": "user", "content": ask},
                    ],
                    max_tokens=1000,
                )
            except Exception:  # noqa: BLE001
                log.exception("diary query round failed day=%s", day)
                break
            parsed = self._extract_json(raw) or {}
            queries = parsed.get("queries")
            if not isinstance(queries, list):
                queries = re.findall(r"[「\"']([^「」\"'\n]{2,20})[」\"']", raw)[:4]
            queries = [str(q).strip()[:40] for q in queries if str(q).strip()][:4]
            if not queries:
                break
            for query in queries:
                try:
                    hits = await self.search_memory(query, limit=3, before_date=day)
                except Exception:  # noqa: BLE001
                    hits = []
                for hit in hits:
                    key = f"{hit['label']}:{hit['text'][:50]}"
                    if key in seen_texts:
                        continue
                    seen_texts.add(key)
                    associations.append(hit)
        found_text = ""
        if associations:
            found_text = "\n\n写日记时可以自然联想到这些记忆（不要生硬罗列）：\n" + "\n".join(
                f"- {item['label']}：{item['text']}" for item in associations[:8]
            )
        final_prompt = (
            base_user
            + found_text
            + "\n\n现在写今天的日记。请分三段自然写出（不要用 Markdown 标题或星号）：\n"
            "1. 今天发生了什么（具体的人、事、对话；只写材料里有的）；\n"
            "2. 你的思考和推理（为什么会这样、你怎么看、你打算怎么做）；\n"
            "3. 你联想到的过去（自然融入旧日记/旧记忆，如果确实相关）。\n"
            "篇幅 300~700 字，第一人称，像真的在写只给自己看的日记。\n"
            "输出 JSON：{\"title\": \"日记标题\", \"mood\": \"一个词的心情\", \"content\": \"日记正文\"}。"
        )
        try:
            raw = await self._chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": final_prompt},
                ],
                max_tokens=2500,
            )
        except Exception:  # noqa: BLE001
            log.exception("diary final write failed day=%s", day)
            return None
        parsed = self._extract_json(raw) or {}
        content = str(parsed.get("content") or "").strip()
        title = str(parsed.get("title") or "").strip()[:60]
        mood = str(parsed.get("mood") or "").strip()[:20]
        if not content:
            content = re.sub(r"```[a-z]*|```", "", raw).strip()
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            title = title or (lines[0][:60] if lines else "")
            content = "\n".join(lines[1:]) if title and lines and lines[0][:40] in content[:120] else content
        if not content:
            return None
        content = content[:DIARY_MAX_CHARS]
        now = int(time.time())
        assoc_summary = [
            {"kind": item["kind"], "label": item["label"], "text": item["text"][:160], "date": item["date"]}
            for item in associations[:10]
        ]
        try:
            await self.store.db.execute(
                """INSERT INTO diaries(date,title,content,mood,associations,model,created_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(date) DO UPDATE SET title=excluded.title,content=excluded.content,
                mood=excluded.mood,associations=excluded.associations,model=excluded.model,
                updated_at=excluded.updated_at""",
                (
                    day,
                    title,
                    content,
                    mood,
                    json.dumps(assoc_summary, ensure_ascii=False),
                    f"diary:{getattr(self.settings, 'diary_model', 'chat')}",
                    existing["created_at"] if existing else now,
                    now,
                ),
            )
            await self.store.db.commit()
        except Exception:  # noqa: BLE001
            log.exception("diary save failed day=%s", day)
            return None
        return {
            "date": day,
            "title": title,
            "content": content,
            "mood": mood,
            "associations": assoc_summary,
            "created_at": existing["created_at"] if existing else now,
            "updated_at": now,
        }

    # ---------- listing / backfill ----------

    async def get_diary(self, day: str) -> dict[str, Any] | None:
        try:
            rows = await self.store.db.execute_fetchall(
                "SELECT date,title,content,mood,associations,model,created_at,updated_at "
                "FROM diaries WHERE date=? LIMIT 1",
                (str(day),),
            )
        except Exception:  # noqa: BLE001
            return None
        if not rows:
            return None
        row = rows[0]
        try:
            assoc = json.loads(row["associations"] or "[]")
        except Exception:  # noqa: BLE001
            assoc = []
        return {
            "date": str(row["date"]),
            "title": str(row["title"] or ""),
            "content": str(row["content"] or ""),
            "mood": str(row["mood"] or ""),
            "associations": assoc,
            "created_at": int(row["created_at"] or 0),
            "updated_at": int(row["updated_at"] or 0),
        }

    async def list_diaries(self, *, limit: int = 60) -> list[dict[str, Any]]:
        try:
            rows = await self.store.db.execute_fetchall(
                "SELECT date,title,content,mood,associations,created_at,updated_at "
                "FROM diaries ORDER BY date DESC LIMIT ?",
                (int(limit),),
            )
        except Exception:  # noqa: BLE001
            return []
        out = []
        for row in rows:
            try:
                assoc = json.loads(row["associations"] or "[]")
            except Exception:  # noqa: BLE001
                assoc = []
            out.append(
                {
                    "date": str(row["date"]),
                    "title": str(row["title"] or ""),
                    "content": str(row["content"] or ""),
                    "mood": str(row["mood"] or ""),
                    "associations": assoc,
                    "created_at": int(row["created_at"] or 0),
                    "updated_at": int(row["updated_at"] or 0),
                }
            )
        return out

    async def days_with_messages(
        self, start_date: str | None = None, end_date: str | None = None
    ) -> list[str]:
        try:
            rows = await self.store.db.execute_fetchall(
                "SELECT MIN(ts) AS lo, MAX(ts) AS hi FROM messages WHERE is_bot=0"
            )
        except Exception:  # noqa: BLE001
            return []
        if not rows or rows[0]["lo"] is None:
            return []
        lo = datetime.fromtimestamp(int(rows[0]["lo"]), self.tz).date()
        hi = datetime.fromtimestamp(int(rows[0]["hi"]), self.tz).date()
        if start_date:
            lo = max(lo, datetime.strptime(start_date, "%Y-%m-%d").date())
        if end_date:
            hi = min(hi, datetime.strptime(end_date, "%Y-%m-%d").date())
        days: list[str] = []
        cursor = lo
        while cursor <= hi:
            day = cursor.strftime("%Y-%m-%d")
            start, end = self.day_bounds(day)
            try:
                count = await self.store.db.execute_fetchall(
                    "SELECT 1 FROM messages WHERE is_bot=0 AND ts>=? AND ts<? LIMIT 1",
                    (start, end),
                )
            except Exception:  # noqa: BLE001
                count = []
            if count:
                days.append(day)
            cursor += timedelta(days=1)
        return days

    async def backfill(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        force: bool = False,
        log_fn: Any = None,
    ) -> dict[str, int]:
        days = await self.days_with_messages(start_date, end_date)
        written = skipped = failed = 0
        for day in days:
            if not force and await self.get_diary(day) is not None:
                skipped += 1
                continue
            try:
                entry = await self.generate_day(day, force=force)
            except Exception:  # noqa: BLE001
                log.exception("diary backfill failed day=%s", day)
                entry = None
            if entry is None:
                failed += 1
                if log_fn:
                    log_fn(f"{day}: failed/skipped")
                continue
            written += 1
            if log_fn:
                log_fn(f"{day}: {entry['title']} ({len(entry['content'])} chars)")
        return {"days": len(days), "written": written, "skipped": skipped, "failed": failed}
