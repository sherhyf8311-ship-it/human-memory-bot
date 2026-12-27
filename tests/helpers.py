from __future__ import annotations

from app.config import Settings


def make_settings(**overrides) -> Settings:
    base = dict(
        _env_file=None,
        bot_qq=0,
        bot_name="小助手",
        bot_aliases="小助手,助手",
        owner_qqs="999",
        group_whitelist="",
        db_path=":memory:",
        memory_enabled=True,
        memory_associative=False,
        memory_extract_hour=3,
        memory_extract_minute=30,
        memory_min_user_messages=3,
        memory_live_enabled=False,
        memory_live_verify=True,
        memory_scene_gap_seconds=180,
        memory_scene_max_messages=120,
        memory_scene_max_chars=12000,
        memory_extract_chunk_messages=200,
        memory_extract_chunk_chars=9000,
        memory_max_messages_per_user=80,
        memory_raw_retention_days=90,
        memory_max_facts=20,
        memory_sensitive_filter=True,
        memory_recall_enabled=True,
        memory_recall_scope="all",
        memory_recall_max_queries=2,
        memory_recall_max_lines=6,
        memory_recall_max_chars=700,
        memory_review_enabled=False,
        diary_enabled=True,
        diary_replace_nightly_extract=True,
        group_timezone="Asia/Shanghai",
        providers_file="unused.json",
        persona_file="unused.md",
        llm_mock=True,
        log_level="INFO",
    )
    base.update(overrides)
    return Settings(**base)
