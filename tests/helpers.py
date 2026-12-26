from __future__ import annotations

from app.config import Settings


def make_settings(**overrides) -> Settings:
    base = dict(
        _env_file=None,
        onebot_ws_url="ws://127.0.0.1:9",
        onebot_access_token="",
        bot_qq=0,
        bot_name="小助手",
        bot_aliases="小助手,助手",
        admin_qqs="999",
        group_whitelist="",
        reply_random_prob=0.0,
        reply_question_prob=0.0,
        reply_keyword_prob=0.0,
        reply_cooldown_seconds=0.0,
        per_user_cooldown_seconds=0.0,
        max_replies_per_hour=100,
        min_random_message_chars=6,
        random_reply_min_gap_seconds=90,
        max_message_age_seconds=999999,
        context_messages=20,
        max_context_chars=1600,
        max_reply_chars=180,
        reply_delay_min=0.0,
        reply_delay_max=0.0,
        db_path=":memory:",
        # Tests cover both architectures: this default keeps the classic
        # one-message path, test_batch*.py turns the burst mode on.
        batch_enabled=False,
        batch_debounce_seconds=6.0,
        batch_direct_debounce_seconds=1.5,
        batch_max_wait_seconds=20.0,
        batch_max_messages=12,
        reply_max_bubbles=3,
        bubble_max_chars=80,
        bubble_delay_min=0.0,
        bubble_delay_max=0.0,
        chime_in_hint_prob=0.0,
        sticker_enabled=False,
        sticker_offer_prob=0.0,
        sticker_trigger_prob=0.0,
        sticker_min_gap_seconds=0,
        sticker_max_per_hour=100,
        memory_enabled=True,
        memory_extract_hour=3,
        memory_extract_minute=30,
        memory_min_user_messages=3,
        # Live extraction is opt-in for tests; e2e tests would otherwise
        # leave background LLM/DB tasks running after the server stops.
        memory_live_enabled=False,
        memory_max_messages_per_user=80,
        memory_raw_retention_days=90,
        memory_max_facts=20,
        memory_sensitive_filter=True,
        group_timezone="Asia/Shanghai",
        # Offline by default; weather tests enable it explicitly.
        weather_enabled=False,
        providers_file="unused.json",
        persona_file="unused.md",
        llm_mock=True,
        health_host="127.0.0.1",
        health_port=0,
        log_level="INFO",
    )
    base.update(overrides)
    return Settings(**base)
