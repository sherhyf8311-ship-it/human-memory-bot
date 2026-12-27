"""Daily diary: collection, relevance/time gating, association and backfill."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from app.diary import DiaryService, content_tokens
from app.memory.db import Store
from tests.fakes import FakeRouter
from tests.helpers import make_settings

TZ = ZoneInfo("Asia/Shanghai")


def _ts(text: str) -> int:
    return int(datetime.strptime(text, "%Y-%m-%d %H:%M").replace(tzinfo=TZ).timestamp())


async def _insert_message(
    store: Store,
    *,
    gid: int,
    uid: int,
    nickname: str,
    content: str,
    ts: int,
    message_id: int,
    is_bot: int = 0,
) -> None:
    await store.db.execute(
        "INSERT INTO messages(message_id,group_id,user_id,nickname,content,ts,is_bot) "
        "VALUES (?,?,?,?,?,?,?)",
        (message_id, gid, uid, nickname, content, ts, is_bot),
    )
    await store.db.commit()


async def _insert_diary(
    store: Store,
    date: str,
    title: str,
    content: str,
    *,
    created_at: int | None = None,
) -> None:
    when = int(created_at if created_at is not None else _ts(f"{date} 20:00"))
    await store.db.execute(
        "INSERT OR REPLACE INTO diaries(date,title,content,mood,associations,model,"
        "created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
        (date, title, content, "安静", "[]", "test", when, when),
    )
    await store.db.commit()


async def test_collect_day_respects_whitelist(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        ts = _ts("2026-12-25 12:00")
        await _insert_message(
            store, gid=111, uid=1, nickname="甲", content="被允许群的消息",
            ts=ts, message_id=1,
        )
        await _insert_message(
            store, gid=222, uid=2, nickname="乙", content="不看不记群的消息",
            ts=ts + 1, message_id=2,
        )
        await _insert_message(
            store, gid=333, uid=3, nickname="丙", content="非白名单群的消息",
            ts=ts + 2, message_id=3,
        )
        settings = make_settings(
            group_whitelist="111,222", memory_lurk_group_ids="222"
        )
        service = DiaryService(store=store, settings=settings, tz=TZ)
        day = await service.collect_day("2026-12-25")
        assert "被允许群的消息" in day["transcript"]
        assert "不看不记群的消息" not in day["transcript"]
        assert "非白名单群的消息" not in day["transcript"]
    finally:
        await store.close()


async def test_search_gates_filler_and_uses_time_anchor(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await _insert_diary(
            store,
            "2026-12-25",
            "普通的一天",
            "今天群里很热闹，成员甲 聊 AI，零下二十度，小明被带鱼刺扎了。",
        )
        await _insert_diary(
            store,
            "2026-11-28",
            "萝卜出击",
            "今天群里很热闹，还有闹事的人。",
        )
        await _insert_diary(
            store,
            "2026-12-23",
            "可惜了的小鲸鱼",
            "小明说那只小鲸鱼是高中时买的，中间镂空的坐垫，边上缝着一只小鲸鱼。",
        )
        settings = make_settings(group_whitelist="10001")
        service = DiaryService(store=store, settings=settings, tz=TZ)

        # Filler-only question must not pull old diaries.
        noise = await service.search_diaries(
            "今天好冷，外面多少度？", before_ts=_ts("2026-12-26 12:00")
        )
        assert noise == []

        # Explicit date cue retrieves yesterday's diary only once it is written
        # (dated D, available ~04:00 on D+1).
        early = await service.search_diaries(
            "昨天群里有什么热闹的事？", before_ts=_ts("2026-12-26 03:00")
        )
        assert early == []
        found = await service.search_diaries(
            "昨天群里有什么热闹的事？", before_ts=_ts("2026-12-26 21:00")
        )
        assert found and found[0]["date"] == "2026-12-25"
        assert found[0]["time_hit"] is True
        assert all(row["date"] == "2026-12-25" for row in found)

        # Two content terms match without a time word.
        content = await service.search_diaries(
            "小明那只小鲸鱼是怎么回事？", before_ts=_ts("2026-12-26 21:00")
        )
        assert content and content[0]["date"] == "2026-12-23"

        # Explicit "flip diary" request can address a day with no content terms.
        explicit = await service.search_diaries(
            "昨天", before_ts=_ts("2026-12-26 21:00"), explicit=True
        )
        assert explicit and explicit[0]["date"] == "2026-12-25"

        # A single generic content term is not enough for proactive injection.
        single = await service.search_diaries(
            "中午吃点什么好？", before_ts=_ts("2026-12-26 21:00")
        )
        assert single == []
    finally:
        await store.close()


async def test_search_memory_prefers_diary(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await _insert_diary(
            store,
            "2026-12-22",
            "不要的钱和要复仇的人",
            "小明 说二战同济中意这次要复仇，不带内耗。",
        )
        settings = make_settings()
        service = DiaryService(store=store, settings=settings, tz=TZ)
        hits = await service.search_memory(
            "小明 为什么说要复仇？", before_date="2026-12-24"
        )
        assert hits and hits[0]["kind"] == "diary"
        assert "复仇" in hits[0]["text"]
        prompt = await service.search_prompt_text(
            "小明 为什么说要复仇？",
            before_ts=_ts("2026-12-26 21:00"),
        )
        assert prompt.startswith("【日记摘录")
        assert "2026-12-22" in prompt
    finally:
        await store.close()


async def test_generate_day_does_two_association_rounds(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await _insert_message(
            store,
            gid=10001,
            uid=100,
            nickname="小明",
            content="今年考研估计两百分不到，后悔没早点放手",
            ts=_ts("2026-12-21 20:00"),
            message_id=10,
        )
        router = FakeRouter(
            '{"queries": ["小明 考研", "放弃"]}',
            '{"queries": ["冬至"]}',
            '{"title": "放弃也不晚", "mood": "轻轻的", '
            '"content": "今天 小明 说他考研估计两百分不到。我回了句现在放弃也不晚。\\n'
            '我想他其实只是需要一个方向。\\n过去我也想起过类似的事。"}',
        )
        settings = make_settings(
            group_whitelist="10001",
            persona_file="unused.md",
        )
        service = DiaryService(
            store=store, router=router, settings=settings, tz=TZ
        )
        entry = await service.generate_day("2026-12-21")
        assert entry is not None
        assert entry["title"] == "放弃也不晚"
        assert len(router.calls) == 3
        # Two self-generated query rounds happened before the final write.
        assert "queries" in router.calls[0][1]["content"]
        assert "queries" in router.calls[1][1]["content"]
        saved = await service.get_diary("2026-12-21")
        assert saved and "考研" in saved["content"]

        # Existing diary is returned unless force=True.
        again = await service.generate_day("2026-12-21")
        assert again["title"] == "放弃也不晚"
        assert len(router.calls) == 3
    finally:
        await store.close()


async def test_generate_day_empty_day_and_backfill(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await _insert_message(
            store, gid=10001, uid=1, nickname="甲", content="今天好累",
            ts=_ts("2026-12-20 12:00"), message_id=20,
        )
        await _insert_message(
            store, gid=10001, uid=2, nickname="乙", content="明天考试",
            ts=_ts("2026-12-21 12:00"), message_id=21,
        )
        router = FakeRouter(
            '{"queries": ["考试"]}',
            '{"queries": []}',
            '{"title": "考试前", "mood": "平静", "content": "明天有人要考试。"}',
        )
        settings = make_settings(group_whitelist="10001")
        service = DiaryService(store=store, router=router, settings=settings, tz=TZ)
        assert await service.generate_day("2026-12-19") is None
        await _insert_diary(store, "2026-12-20", "旧日记", "已经写过了")
        result = await service.backfill(
            start_date="2026-12-20", end_date="2026-12-21"
        )
        assert result == {"days": 2, "written": 1, "skipped": 1, "failed": 0}
        saved = await service.get_diary("2026-12-21")
        assert saved and saved["title"] == "考试前"
        listed = await service.list_diaries()
        assert [item["date"] for item in listed] == ["2026-12-21", "2026-12-20"]
    finally:
        await store.close()


def test_content_tokens_drop_fillers():
    toks = content_tokens("今天好冷，外面多少度？")
    assert "今天" not in toks
    assert "多少" not in toks
    assert "好冷" in toks
    assert "小鲸鱼" not in toks  # bigrams only
    assert {"小鲸", "鲸鱼"} <= content_tokens("小鲸鱼是怎么回事")


async def test_diary_never_forgets_by_decay(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        # A diary written months ago is still a written record: no decay, no
        # forgetting; proactive lookup still finds it by content.
        await _insert_diary(
            store,
            "2026-06-01",
            "很久以前的小鲸鱼",
            "小明说那只小鲸鱼是高中时买的，中间镂空的坐垫。",
            created_at=_ts("2026-06-01 20:00"),
        )
        service = DiaryService(store=store, settings=make_settings(), tz=TZ)
        found = await service.search_diaries(
            "小明那只小鲸鱼是怎么回事？",
            before_ts=_ts("2026-12-26 21:00"),
        )
        assert found and found[0]["date"] == "2026-06-01"
        assert "effective_salience" not in found[0]
        dated = await service.search_diaries(
            "6月1日小明那只小鲸鱼是怎么回事？",
            before_ts=_ts("2026-12-26 21:00"),
        )
        assert dated and dated[0]["date"] == "2026-06-01"
    finally:
        await store.close()


async def test_collect_day_skips_optout_and_forgotten(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        ts = _ts("2026-12-25 12:00")
        await _insert_message(
            store, gid=111, uid=7, nickname="甲", content="记得我",
            ts=ts, message_id=31,
        )
        await _insert_message(
            store, gid=111, uid=7, nickname="甲", content="后来的话",
            ts=ts + 100, message_id=32,
        )
        await _insert_message(
            store, gid=111, uid=8, nickname="乙", content="正常的话",
            ts=ts + 2, message_id=33,
        )
        settings = make_settings(group_whitelist="111")
        service = DiaryService(store=store, settings=settings, tz=TZ)
        await store.set_optout(111, 7)
        day = await service.collect_day("2026-12-25")
        assert "记得我" not in day["transcript"]
        assert "后来的话" not in day["transcript"]
        assert "正常的话" in day["transcript"]
        await store.clear_optout(111, 7)
        await store.meta_set(f"forgotten_before:7", str(ts + 1))
        day2 = await service.collect_day("2026-12-25")
        assert "记得我" not in day2["transcript"]
        assert "后来的话" in day2["transcript"]
    finally:
        await store.close()


async def test_forget_me_redacts_diaries(tmp_path):
    store = Store(str(tmp_path / "bot.db"))
    await store.init()
    try:
        await _insert_diary(
            store, "2026-12-20", "小明的一天", "今天小明说了很多话，大家都很开心。"
        )
        await store.db.execute(
            "INSERT INTO member_names(group_id,user_id,qq_nickname,card,names,last_seen) "
            "VALUES (1,42,'小明','小明','[]',1)"
        )
        await store.db.commit()
        await store.delete_user_data(1, 42)
        saved = await DiaryService(
            store=store, settings=make_settings(), tz=TZ
        ).get_diary("2026-12-20")
        assert "小明" not in saved["content"]
        assert "某人" in saved["content"]
        rows = await store.db.execute_fetchall(
            "SELECT 1 FROM optouts WHERE group_id=1 AND user_id=42"
        )
        assert rows
    finally:
        await store.close()


async def test_nightly_job_prunes_raw_even_when_diary_replaces_extract(tmp_path):
    from datetime import datetime as _dt, timedelta
    from app.memory.job import MemoryScheduler

    tz = TZ
    now = _dt.now(tz)
    store = Store(str(tmp_path / "bot.db"))
    await store.init()

    class FakeExtractor:
        def __init__(self):
            self.router = FakeRouter(
                '{"queries": []}',
                '{"title": "昨天", "mood": "平静", "content": "昨天聊了很多。"}',
            )
            self.ran = False

        async def run(self):
            self.ran = True
            return {"ran": True}

    try:
        old_ts = int((now - timedelta(days=10)).timestamp())
        yday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        y_ts = _ts(f"{yday} 12:00")
        await _insert_message(
            store, gid=10001, uid=1, nickname="甲", content="很旧的原始消息",
            ts=old_ts, message_id=101,
        )
        await _insert_message(
            store, gid=10001, uid=2, nickname="乙", content="昨天群里聊了很多",
            ts=y_ts, message_id=102,
        )
        settings = make_settings(
            group_whitelist="10001",
            diary_enabled=True,
            diary_replace_nightly_extract=True,
            memory_raw_retention_days=2,
        )
        extractor = FakeExtractor()
        scheduler = MemoryScheduler(settings, extractor, store, tz)
        await scheduler._run_once()
        assert extractor.ran is False
        rows = await store.db.execute_fetchall("SELECT content FROM messages")
        assert [r["content"] for r in rows] == ["昨天群里聊了很多"]
        saved = await DiaryService(store=store, settings=settings, tz=tz).get_diary(yday)
        assert saved and saved["title"] == "昨天"
    finally:
        await store.close()
