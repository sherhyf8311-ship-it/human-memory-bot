"""Configuration for the long-term conversation memory core."""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_ids(raw: str) -> set[int]:
    result: set[int] = set()
    for item in str(raw or "").split(","):
        item = item.strip()
        if item.isdigit():
            result.add(int(item))
    return result


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Room / identity context
    bot_qq: int = 0
    bot_name: str = "小助手"
    bot_aliases: str = "小助手,助手"
    owner_qqs: str = ""
    group_whitelist: str = ""
    silent_group_ids: str = ""
    # Groups whose memory is prioritised / skipped in extraction.
    memory_boost_group_ids: str = ""
    memory_lurk_group_ids: str = ""
    blocked_keywords: str = (
        "开盒,人肉,真实身份,身份证号,家庭住址,线下,弄死,杀了你,威胁,裸照,约炮"
    )
    # Group display names: "1001:Group A|1002:Group B"
    group_names: str = ""
    # Extra aliases for group matching: "1001:Alias A|1002:Alias B"
    memory_group_aliases: str = ""

    # Storage / scheduling
    db_path: str = "./data/bot.db"
    group_timezone: str = "Asia/Shanghai"
    log_level: str = "INFO"

    # Model providers
    llm_mock: bool = False
    providers_file: str = "providers.json"
    persona_file: str = "persona.md"

    # Memory extraction and recall
    memory_enabled: bool = True
    memory_associative: bool = False
    memory_encoder_dir: str = ""
    memory_extract_hour: int = 3
    memory_extract_minute: int = 30
    memory_min_user_messages: int = 3
    memory_live_enabled: bool = True
    memory_live_window_seconds: float = 12.0
    memory_live_window_max_wait_seconds: float = 45.0
    memory_live_window_max_messages: int = 60
    memory_live_context_messages: int = 12
    memory_live_verify: bool = True
    memory_scene_gap_seconds: int = 180
    memory_scene_max_messages: int = 120
    memory_scene_max_chars: int = 12000
    memory_max_messages_per_user: int = 5000
    memory_extract_chunk_messages: int = 200
    memory_extract_chunk_chars: int = 9000
    memory_raw_retention_days: int = 90
    memory_max_facts: int = 20
    memory_sensitive_filter: bool = True
    memory_recall_enabled: bool = True
    memory_recall_scope: str = "all"
    memory_recall_max_queries: int = 2
    memory_recall_max_lines: int = 6
    memory_recall_max_chars: int = 700
    memory_recall_focus_ttl: int = 600
    # Optional multi-model review pass; disabled by default.
    memory_review_enabled: bool = False
    memory_review_interval_seconds: int = 300

    # Daily diary
    diary_enabled: bool = True
    diary_replace_nightly_extract: bool = True
    diary_model: str = "chat"
    # Prompt/reply limits used by the reply builders
    max_context_chars: int = 1600
    max_reply_chars: int = 180
    bubble_max_chars: int = 80
    reply_max_bubbles: int = 3

    @field_validator("max_context_chars", "max_reply_chars", mode="before")
    @classmethod
    def _valid_lengths(cls, v: int) -> int:
        return max(20, min(8000, int(v)))

    @field_validator("bubble_max_chars", mode="before")
    @classmethod
    def _valid_bubble_chars(cls, v: int) -> int:
        return max(10, min(500, int(v)))

    @field_validator("reply_max_bubbles", mode="before")
    @classmethod
    def _valid_counts(cls, v: int) -> int:
        return max(1, min(50, int(v)))

    @property
    def aliases(self) -> list[str]:
        return [x.strip() for x in self.bot_aliases.split(",") if x.strip()]

    @property
    def blocked_keyword_list(self) -> list[str]:
        return [x.strip() for x in self.blocked_keywords.split(",") if x.strip()]

    @property
    def owner_set(self) -> set[int]:
        return _parse_ids(self.owner_qqs)

    @property
    def group_whitelist_set(self) -> set[int]:
        return _parse_ids(self.group_whitelist)

    @property
    def silent_group_set(self) -> set[int]:
        return _parse_ids(self.silent_group_ids)

    @property
    def memory_boost_group_set(self) -> set[int]:
        return _parse_ids(self.memory_boost_group_ids)

    @property
    def memory_lurk_group_set(self) -> set[int]:
        return _parse_ids(self.memory_lurk_group_ids)

    @property
    def group_name_map(self) -> dict[int, str]:
        result: dict[int, str] = {}
        for part in self.group_names.split("|"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            gid, _, name = part.partition(":")
            gid = gid.strip()
            name = name.strip()
            if gid.isdigit() and name:
                result[int(gid)] = name[:24]
        return result

    @property
    def db_file(self) -> Path:
        return Path(self.db_path)
