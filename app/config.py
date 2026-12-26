from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _risk_group_ids(raw: str, *, strict: bool) -> set[int]:
    parts = [p.strip() for p in str(raw or "").split(",") if p.strip()]
    if not all(p.isdigit() and int(p) > 0 for p in parts):
        if strict:
            raise ValueError("群号必须是正整数")
        raise ValueError("invalid group id")
    return {int(p) for p in parts}


def parse_join_risk_rules(
    text: str, *, strict: bool = False
) -> dict[int, tuple[set[int], set[int], int, int]]:
    """Parse 危险标准 rules:
    target:whitelist:blacklist:threshold:min_qq_level|...
    (legacy 3-part/4-part rules are accepted with min_qq_level=0). A valid
    rule needs at least one whitelist or blacklist group, a non-negative
    threshold up to 999, and a QQ level floor in 0-999."""
    result: dict[int, tuple[set[int], set[int], int, int]] = {}
    for raw in str(text or "").split("|"):
        rule = raw.strip()
        if not rule:
            continue
        try:
            parts = [p.strip() for p in rule.split(":")]
            if len(parts) == 3:
                target, white_raw, threshold_raw = parts
                black_raw, level_raw = "", "0"
            elif len(parts) == 4:
                target, white_raw, black_raw, threshold_raw = parts
                level_raw = "0"
            elif len(parts) == 5:
                target, white_raw, black_raw, threshold_raw, level_raw = parts
            else:
                raise ValueError(
                    "危险标准格式应为 目标群:白名单群,..:黑名单群,..:阈值:QQ等级下限"
                )
            if not target.isdigit() or int(target) <= 0:
                raise ValueError("目标群号必须是正整数")
            whitelist = _risk_group_ids(white_raw, strict=strict)
            blacklist = _risk_group_ids(black_raw, strict=strict)
            if not whitelist and not blacklist:
                raise ValueError("至少需要一个白名单或黑名单群聊")
            try:
                threshold = int(threshold_raw)
            except ValueError as exc:
                raise ValueError("阈值必须是整数") from exc
            if not 0 <= threshold <= 999:
                raise ValueError("阈值必须在 0-999 之间")
            if not str(level_raw).strip().isdigit():
                raise ValueError("QQ等级下限必须是 0-999 的整数")
            min_qq_level = int(str(level_raw).strip())
            if not 0 <= min_qq_level <= 999:
                raise ValueError("QQ等级下限必须在 0-999 之间")
            result[int(target)] = (
                whitelist,
                blacklist,
                threshold,
                min_qq_level,
            )
        except ValueError:
            if strict:
                raise
            continue
    return result


def format_join_risk_rules(
    rules: dict[int, tuple[set[int], set[int], int, int]],
) -> str:
    blocks: list[str] = []
    for gid in sorted(rules):
        whitelist, blacklist, threshold, min_qq_level = rules[gid]
        white = ",".join(str(x) for x in sorted(set(int(v) for v in whitelist)))
        black = ",".join(str(x) for x in sorted(set(int(v) for v in blacklist)))
        blocks.append(
            f"{int(gid)}:{white}:{black}:{int(threshold)}:{int(min_qq_level)}"
        )
    return "|".join(blocks)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # OneBot 11
    onebot_ws_url: str = "ws://127.0.0.1:3001"
    onebot_access_token: str = ""
    bot_qq: int = 0
    bot_name: str = "小助手"
    bot_aliases: str = "小助手,助手"
    admin_qqs: str = ""
    # 主人（把她带进这些群、这里算家的人是TA）：说话人匹配时，提示词会注明身份。
    owner_qqs: str = ""
    group_whitelist: str = ""
    # 非白名单群自动退群：只在白名单非空时生效（空名单沿用“所有群都可用”）。
    auto_leave_unlisted: bool = True
    # 定期巡检她当前所在的群是否都在白名单里（秒）
    auto_leave_check_seconds: int = 300

    # Behavior
    reply_random_prob: float = 0.02
    reply_question_prob: float = 0.15
    reply_keyword_prob: float = 1.0
    reply_keywords: str = "小助手,助手,机器人"
    blocked_keywords: str = (
        "开盒,人肉,真实身份,身份证号,家庭住址,线下,弄死,杀了你,威胁,裸照,约炮"
    )
    reply_cooldown_seconds: float = 5.0
    per_user_cooldown_seconds: float = 60.0
    max_replies_per_hour: int = 40
    max_direct_replies_per_hour: int = 60
    min_random_message_chars: int = 6
    random_reply_min_gap_seconds: int = 90
    max_message_age_seconds: int = 180

    # Poke / pat notices
    poke_enabled: bool = True
    poke_bot_prob: float = 1.0
    poke_other_prob: float = 0.03
    poke_cooldown_seconds: int = 30
    # 主动拍人：她也会偶尔反过来拍别人（静默群除外）
    active_poke_enabled: bool = True
    # 被某人拍完之后，反过来拍 TA 的概率
    poke_back_prob: float = 0.35
    # 每次成功回复之后，顺手拍一下对方（最后发言者）的概率
    active_poke_prob: float = 0.15
    # 同一个人在同一群里两次主动拍的最小间隔（秒）
    active_poke_min_gap_seconds: int = 600
    poke_reply_min_gap_seconds: int = 90

    # ===== 认真答疑模式：管理员 @/回复 机器人说“认真的”，接下来一段时间认真答疑 =====
    serious_mode_enabled: bool = True
    # 触发词（去掉首尾标点后全等比较）
    serious_trigger_text: str = "认真的"
    # 只有这些 QQ 能触发认真模式（逗号分隔）；留空 = ADMIN_QQS 里的所有管理员都能触发
    serious_trigger_qqs: str = ""
    # 模式持续秒数
    serious_mode_seconds: int = 300
    # 认真模式下：一次最多几条气泡、每条多少字；旧单条路径（BATCH_ENABLED=0 或兜底重答）的字数上限
    serious_bubble_max_chars: int = 150
    serious_max_bubbles: int = 6
    serious_max_reply_chars: int = 600

    # Stickers (表情包)
    sticker_enabled: bool = True
    # 留空表示放在数据库同目录下的 stickers/
    sticker_dir: str = ""
    # 有表情可用时，多少比例的回复会让模型挑选表情（0 表示不主动发表情）
    sticker_offer_prob: float = 0.25
    # 群友说到某个表情的触发词时，直接回那张表情的概率
    sticker_trigger_prob: float = 0.3
    # 两个表情之间的最小间隔（秒）
    sticker_min_gap_seconds: int = 180
    # 每小时最多发多少个表情
    sticker_max_per_hour: int = 8
    # 每次最多把多少个表情的描述告诉模型
    sticker_catalog_size: int = 20
    # 单个表情的最大字节数
    sticker_max_bytes: int = 4 * 1024 * 1024
    # 1 = 按 QQ 表情发送（小图），0 = 按普通图片发送
    sticker_as_face: bool = True
    # “存表情”之后等待图片的秒数
    sticker_teach_timeout_seconds: int = 180
    # 批量存表情时最多收多少张
    sticker_batch_limit: int = 30

    context_messages: int = 20
    max_context_chars: int = 1600
    max_reply_chars: int = 180
    reply_delay_min: float = 0.8
    reply_delay_max: float = 2.0

    # Human-like group chat: read a short burst, then decide whether to speak.
    batch_enabled: bool = True
    # 群里安静这么多秒后，把攒下的消息当成一轮对话处理
    batch_debounce_seconds: float = 6.0
    # 有人@/回复机器人时不用等这么久
    batch_direct_debounce_seconds: float = 1.5
    # 从这轮对话的第一条开始，最多等这么久就必须结算
    batch_max_wait_seconds: float = 20.0
    # 攒到这么多条就立刻结算
    batch_max_messages: int = 12
    # 一次开口最多连发几条短消息
    reply_max_bubbles: int = 3
    # 每条短消息最多多少字
    bubble_max_chars: int = 80
    # 连发之间的间隔（秒）
    bubble_delay_min: float = 0.8
    bubble_delay_max: float = 2.2
    # 没被叫到时，多大比例的回合会额外提示模型“可以自己决定插一句”
    chime_in_hint_prob: float = 0.35

    # 活跃度收紧的群（逗号分隔）。这些群额外加防刷规则，其他群完全不受影响。
    strict_group_ids: str = ""
    # 静默态：只收集信息，不 @ 不拍就绝不出声（也不吃关键词/表情触发）。
    silent_group_ids: str = ""
    # 装死档：消息照常记录，但群里只有主人叫她（@/回复/叫名字/拍她）才回应。
    dead_group_ids: str = ""
    # 记忆优先加强：这个群的记忆检索排序更靠前，整理队列里优先处理。
    memory_boost_group_ids: str = ""
    # 潜水·不看不记：不再读取/整理该群的新消息；新消息立即标记已处理，
    # 已有记忆保留可用（可与加强档叠加：旧记忆仍会优先召回）。
    memory_lurk_group_ids: str = ""
    # 自己的熟人小群：可以随便说话，硬限制只当兜底。
    free_group_ids: str = ""
    # 她自己当群的群（逗号分隔）：在里面由她自己禁言/踢人/设管/改群昵称。
    manage_group_ids: str = ""
    # 她只是管理员的群（逗号分隔）：同样的权限，但只有主人开口要求时才动手。
    manage_command_group_ids: str = ""
    # 总开关（急停）：关掉后她在所有群都不再执行管理操作，但照常聊天。
    manage_enabled: bool = True
    # 主人和他的管理员身份不可被动（禁言/改昵称也不行）。关掉后她可以
    # 禁言或改主人的群昵称——但踢人、撤管理对主人永远无效。
    manage_protect_owner: bool = True
    # 一次禁言最长多少分钟——只约束她自主出手的禁言之外的旧上限字段，
    # 现已不用于主人的命令（他的禁言时长不设上限，QQ 自己封顶 30 天）；
    # 她自主出手的禁言固定 1 分钟（见 manage.py AUTONOMOUS_MUTE_MINUTES）。
    manage_max_mute_minutes: int = 30
    manage_max_mutes_per_hour: int = 6
    manage_max_kicks_per_day: int = 2
    manage_max_admin_changes_per_day: int = 4
    manage_max_card_changes_per_hour: int = 8
    manage_max_renames_per_day: int = 3
    # 入群申请她怎么处理：known（默认）= 在她待的别的群里见过的人自动放行，
    # 陌生人留给主人，申请理由是广告的直接拒绝；all = 全由她判断；
    # off = 她不自动处理，只等主人发话。主人随时可以点名通过或拒绝。
    manage_join_policy: str = "known"
    # 入群危险标准：目标群:白名单群1,白名单群2,...:黑名单群1,黑名单群2,...:阈值:QQ等级下限
    # 多个规则用 | 分隔；算法：加入的白名单群数 - 加入的黑名单群数 >= 阈值，
    # 且 QQ 等级 >= 下限 → 自动通过，否则拒绝。广告仍然拒绝，QQ 风险申请留给主人。
    # 白名单群里的群主/管理员，以及下面的特许白名单，直接通过（不看阈值和等级）。
    # 例如："100001:100010,100009:123456:2:15"
    manage_join_risk_rules: str = ""
    # 入群特许白名单：QQ 号，逗号/空格/换行分隔；名单里的人申请进她管理的群时
    # 直接通过，不受危险标准和 QQ 等级限制。由主人亲自设置。
    manage_join_special_whitelist: str = ""
    # 入群申请防护：最近这么多天内加入过参考群的人，不自动通过，留给主人确认
    # （0 = 关闭这项限制）
    manage_join_recent_days: int = 7
    # 同一窗口内加入的参考群数量超过这个数时，会在目标群里 @所有管理员 提醒；
    # 同时该申请不自动通过（0 = 关闭这项提醒，短期加群限制仍按上面执行）
    manage_join_recent_max_groups: int = 2
    # 她能自主行使管理权的范围：True 时，任何群只要 QQ 说她在那里是群主/
    # 管理员，她就在那里管事（她自己的判断：禁言最多 1 分钟）；主人在场的
    # 回合仍按完整管理回合处理。False 时只有 MANAGE_GROUP_IDS 和
    # MANAGE_COMMAND_GROUP_IDS 里显式列出的群受管。
    manage_everywhere: bool = False
    # 收紧群里：同一个人两次被回复的最小间隔（@ 也算）
    strict_per_user_cooldown_seconds: int = 90
    # 收紧群里：主动回合每小时上限（本群独立配额，不占其他群）
    strict_max_replies_per_hour: int = 14
    # 收紧群里：@/回复机器人每小时上限（本群独立配额）。
    # 这是极端兜底，不是日常限制：被 @ 一定回复。
    strict_max_direct_replies_per_hour: int = 60
    # 收紧群里：一次开口最多几条短消息（被@也回，但只回一条）
    strict_max_bubbles: int = 1
    # 收紧群里：两次发言的全局最小间隔
    strict_reply_cooldown_seconds: int = 15
    # 收紧群里：没有正文的 @（空 @、纯符号、纯图片）不算叫人。
    # 默认关闭——被 @ 一定回复；只有想压掉“为好玩而空 @”时才打开。
    strict_require_text_for_direct: bool = False
    # 收紧群里：没被叫到时提示“可以自己决定插一句”的概率（克制档要低于普通群）
    strict_chime_in_hint_prob: float = 0.15
    # 按群覆盖关键词触发：格式 "群号:词1,词2|群号2:"。
    # 冒号后留空 = 这个群完全不用关键词触发（资讯推送群常用）；不在这个映射里的群用全局 REPLY_KEYWORDS。
    group_keyword_overrides: str = ""

    # ===== 语音回复（音色复刻 TTS）：聊天回复按概率随机发成语音 =====
    # 总开关；实际生效还需要 voice_id 非空。她在的任何群都可能语音
    # （voice_group_ids 群表已废弃，字段保留仅为兼容，不再参与判断）。
    voice_enabled: bool = True
    # 已废弃：曾经是逗号分隔的语音群号；现在只在任何群按概率/覆盖值生效。
    voice_group_ids: str = ""
    # 多大比例的（合格的）聊天回复会转成语音；其余保持文字。
    voice_reply_prob: float = 0.3
    # 按群覆盖语音概率：格式 "群号:0.2|群号2:0.15"；不在映射里的群用 voice_reply_prob。
    voice_prob_overrides: str = ""

    # ===== 场所感知：告诉她在「哪里」说话，决定放下多少防备 =====
    # 格式 "群号:bedroom|群号2:living_room"。
    # bedroom = 家里的卧室（什么都可以说）；living_room = 家里的客厅（是家但有客人）；
    # 没有列出的群都是 outside（外面，公共场合的分寸）。
    group_place_overrides: str = ""

    # 群号 -> 群昵称（提示词里展示「在哪认识的」用）："群号:名字|群号2:名字"
    group_names: str = ""
    # 音色复刻 API 的站点根（不带 /api/v1/...）。
    voice_base_url: str = ""
    # 已注册的音色 ID。
    voice_id: str = ""
    # 语音模型与语速（1.0 为原速，<1 更慢）。
    voice_model: str = "cosyvoice-v3-plus"
    voice_rate: float = 0.85
    # 回复总长超过这个字数就保持文字，不转语音。
    voice_max_chars: int = 200
    # 单次合成/下载的超时秒数；失败自动回退为文字。
    voice_request_timeout: int = 20

    # ===== 主动开话题：列出的群里，安静一阵后她可以自己起话头 =====
    # 逗号分隔的群号；留空 = 关闭这个功能。
    proactive_group_ids: str = ""
    # 每隔多久巡检一次
    proactive_check_seconds: int = 300
    # 群里这么久没人说话才算“安静”
    proactive_quiet_seconds: int = 600
    # 她两次主动搭话的最小间隔
    proactive_min_gap_seconds: int = 2700
    # 每个群每天最多主动搭话几次
    proactive_max_per_day: int = 8
    # 巡检时满足条件就按这个概率真的开口
    proactive_chance: float = 0.5
    # 主动开完话题后，顺手拍一下群里最近发言者的概率
    proactive_poke_prob: float = 0.25

    # 自由群的宽限制（只当安全网，主要靠模型自己判断）
    free_reply_cooldown_seconds: int = 3
    free_per_user_cooldown_seconds: int = 8
    free_max_replies_per_hour: int = 120
    free_max_direct_replies_per_hour: int = 150
    free_random_reply_min_gap_seconds: int = 0
    free_chime_in_hint_prob: float = 0.7

    # 环境感知：把最近一段时间的发言量告诉模型，让它自己判断话多不多
    self_awareness_window_minutes: int = 15
    # 自己的发言占这段对话的比例超过多少时，提醒它收敛
    self_awareness_bot_share: float = 0.35
    # 少于这么多条自己发言就还不值得提醒
    self_awareness_min_bot_messages: int = 4

    # Memory
    db_path: str = "./data/bot.db"
    memory_enabled: bool = True
    memory_associative: bool = False
    memory_encoder_dir: str = ""
    memory_group_aliases: str = ""
    memory_extract_hour: int = 3
    memory_extract_minute: int = 30
    memory_min_user_messages: int = 3
    # 边聊边整理：每条入库消息都进入按群合并的实时对话窗口，完整上下文抽取
    memory_live_enabled: bool = True
    # 群聊安静多少秒后合并成一个窗口做实时整理（太小调用频繁，太大不够实时）
    memory_live_window_seconds: float = 12.0
    # 热闹不停的群最多等多久就切一个窗口
    memory_live_window_max_wait_seconds: float = 45.0
    # 单个窗口最多带多少条新消息，超出就先切窗（下个窗口带上前文上下文）
    memory_live_window_max_messages: int = 60
    # 窗口开始前附带多少条更早消息作为理解上下文（不编号、不可引用）
    memory_live_context_messages: int = 12
    # 写入前再调用一次模型做证据复核（keep/fix/drop），控制新事实质量
    memory_live_verify: bool = True
    # 历史/补漏时按场景切分完整对话：多少秒静默算新场景、单场景最多条数和字数
    memory_scene_gap_seconds: int = 180
    memory_scene_max_messages: int = 120
    memory_scene_max_chars: int = 12000
    # 每次整理最多读取该用户多少条消息（防无限循环的保险丝；实际按块分批提取）
    memory_max_messages_per_user: int = 5000
    # 单次提取调用的分块：条数上限与正文字数上限，超出的部分下一批继续
    memory_extract_chunk_messages: int = 200
    memory_extract_chunk_chars: int = 9000
    memory_raw_retention_days: int = 90
    memory_max_facts: int = 20
    memory_sensitive_filter: bool = True
    # 回复前的按需回忆：她可以申请看原始记录，程序取证据后再让她回答。
    # directed = 只在被 @/被回复/被点名（含主人）的回合允许；all = 她准备发言的
    # 每个回合都允许；owner = 只在主人说话时允许。
    memory_recall_enabled: bool = True
    memory_recall_scope: str = "all"
    memory_recall_max_queries: int = 2
    memory_recall_max_lines: int = 6
    memory_recall_max_chars: int = 700
    # 查到的内容在该群继续留在手边的秒数（工作记忆）
    memory_recall_focus_ttl: int = 600
    # 强模型增量记忆复核：冲突/纠正/主线进展进入队列后由 review 路由处理
    memory_review_enabled: bool = True
    memory_review_interval_seconds: int = 300
    # 群内文字游戏：猜数字 / 24点 / 五子棋，不调用模型
    games_enabled: bool = True
    game_idle_seconds: int = 900
    group_timezone: str = "Asia/Shanghai"

    # 实时天气：Open-Meteo（无需 Key）；默认上海，每 15 分钟刷新并静默降级
    weather_enabled: bool = True
    weather_city: str = "上海"
    weather_latitude: float = 31.2304
    weather_longitude: float = 121.4737
    weather_api_url: str = "https://api.open-meteo.com/v1/forecast"
    weather_cache_seconds: int = 900
    weather_retry_seconds: int = 120
    weather_timeout_seconds: float = 5.0

    # Private chat (owner + friends she accepted) and friend requests
    private_chat_enabled: bool = True
    private_history_messages: int = 20
    private_reply_cooldown_seconds: float = 1.0
    private_max_replies_per_hour: int = 60
    friend_request_policy: str = (
        "all"  # all = she decides; known = only known faces; off
    )
    friend_auto_whitelist: bool = True

    # Recalled messages: keep recently received messages in memory for a short
    # window; when one is recalled in that window, forward its content (text
    # and pictures) to the owner's private chat through the bot account.
    # LLBot's own cache also lives about 120 seconds.
    recall_forward_enabled: bool = True
    recall_forward_seconds: int = 120
    # 防撤回归档群：优先用明确设置的群号；为 0 时按群名关键词自动识别。
    # 找到专用群就把撤回内容发到群里，找不到才回退私聊主人。
    recall_forward_group_id: int = 0
    recall_forward_group_names: str = "防撤回,防撤回存档,防撤回存档"

    # 群内「撅人」互动（纯本地随机，不经过模型）
    prank_enabled: bool = True
    prank_cooldown_seconds: float = 4.0

    # LLM
    providers_file: str = "./providers.json"
    persona_file: str = "./persona.md"
    # Optional limited rollout: leave the ordinary persona in every other group.
    trial_persona_file: str = ""
    trial_persona_group_ids: str = ""
    llm_mock: bool = False
    # 音色复刻 API 用的 key（.env 里已有 BAILIAN_API_KEY，这里声明后 pydantic 会自动读入）
    bailian_api_key: str = ""

    # Service
    health_host: str = "127.0.0.1"
    health_port: int = 8080
    # Token for the optional localhost /control management API.
    # Leave empty to disable control endpoints.
    control_token: str = ""
    log_level: str = "INFO"

    @field_validator("bot_qq", mode="before")
    @classmethod
    def _empty_bot_qq(cls, v):
        # Allow BOT_QQ= in .env; 0 means "learn it from get_login_info".
        if v is None or v == "":
            return 0
        return v

    @field_validator(
        "reply_random_prob",
        "reply_question_prob",
        "reply_keyword_prob",
        "poke_bot_prob",
        "poke_other_prob",
        "poke_back_prob",
        "active_poke_prob",
        "proactive_poke_prob",
        "sticker_offer_prob",
        "sticker_trigger_prob",
        "chime_in_hint_prob",
        "free_chime_in_hint_prob",
        "strict_chime_in_hint_prob",
        "voice_reply_prob",
    )
    @classmethod
    def _clamp_prob(cls, v: float) -> float:
        return max(0.0, min(1.0, v))

    @field_validator("memory_extract_hour")
    @classmethod
    def _valid_hour(cls, v: int) -> int:
        if not 0 <= v <= 23:
            raise ValueError("memory_extract_hour must be 0-23")
        return v

    @field_validator("voice_rate")
    @classmethod
    def _valid_voice_rate(cls, v: float) -> float:
        return max(0.5, min(2.0, v))

    @field_validator("memory_extract_minute")
    @classmethod
    def _valid_minute(cls, v: int) -> int:
        if not 0 <= v <= 59:
            raise ValueError("memory_extract_minute must be 0-59")
        return v

    @field_validator("max_reply_chars")
    @classmethod
    def _valid_reply_chars(cls, v: int) -> int:
        return max(20, min(1000, v))

    @field_validator("bubble_max_chars")
    @classmethod
    def _valid_bubble_chars(cls, v: int) -> int:
        return max(10, min(500, v))

    @field_validator("batch_max_messages", "reply_max_bubbles")
    @classmethod
    def _valid_counts(cls, v: int) -> int:
        return max(1, min(50, v))

    @field_validator("serious_mode_seconds")
    @classmethod
    def _serious_seconds(cls, v: int) -> int:
        return max(30, min(7200, int(v)))

    @field_validator("serious_bubble_max_chars")
    @classmethod
    def _serious_bubble_chars(cls, v: int) -> int:
        return max(20, min(500, int(v)))

    @field_validator("serious_max_bubbles")
    @classmethod
    def _serious_bubbles(cls, v: int) -> int:
        return max(1, min(50, int(v)))

    @field_validator("serious_max_reply_chars")
    @classmethod
    def _serious_reply_chars(cls, v: int) -> int:
        return max(100, min(2000, int(v)))

    @property
    def aliases(self) -> list[str]:
        return [x.strip() for x in self.bot_aliases.split(",") if x.strip()]

    @property
    def reply_keyword_list(self) -> list[str]:
        return [x.strip() for x in self.reply_keywords.split(",") if x.strip()]

    @property
    def blocked_keyword_list(self) -> list[str]:
        return [x.strip() for x in self.blocked_keywords.split(",") if x.strip()]

    @property
    def admin_qq_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.admin_qqs.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def serious_trigger_qq_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.serious_trigger_qqs.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def group_whitelist_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.group_whitelist.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def strict_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.strict_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def voice_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.voice_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def owner_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.owner_qqs.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def voice_prob_map(self) -> dict[int, float]:
        """Per-group voice probability overrides; missing groups use
        voice_reply_prob. Values are clamped to 0-1."""
        result: dict[int, float] = {}
        for part in self.voice_prob_overrides.split("|"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            gid, _, value = part.partition(":")
            gid = gid.strip()
            if not gid.isdigit():
                continue
            try:
                prob = float(value.strip())
            except ValueError:
                continue
            result[int(gid)] = max(0.0, min(1.0, prob))
        return result

    @property
    def group_place_map(self) -> dict[int, str]:
        """Group -> place (bedroom / living_room); unknown groups are
        "outside". Unrecognised place names are ignored."""
        allowed = {"bedroom", "living_room"}
        result: dict[int, str] = {}
        for part in self.group_place_overrides.split("|"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            gid, _, place = part.partition(":")
            gid = gid.strip()
            place = place.strip()
            if gid.isdigit() and place in allowed:
                result[int(gid)] = place
        return result

    @property
    def group_name_map(self) -> dict[int, str]:
        """Group -> display name used inside prompts."""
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
    def free_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.free_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def manage_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.manage_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def manage_command_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.manage_command_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def silent_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.silent_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def dead_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.dead_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def memory_boost_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.memory_boost_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def memory_lurk_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.memory_lurk_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def join_risk_rule_map(self) -> dict[int, tuple[set[int], set[int], int, int]]:
        """target group -> (whitelist, blacklist, threshold, min QQ level)."""
        return parse_join_risk_rules(self.manage_join_risk_rules)

    @property
    def join_special_whitelist_set(self) -> set[int]:
        """QQ numbers allowed straight through the join gate."""
        raw = str(self.manage_join_special_whitelist or "")
        for sep in ("，", ";", "；", "\n", "\r", "\t", " "):
            raw = raw.replace(sep, ",")
        result: set[int] = set()
        for item in raw.split(","):
            item = item.strip()
            if item.isdigit() and int(item) > 0:
                result.add(int(item))
        return result

    @property
    def group_keyword_map(self) -> dict[int, list[str]]:
        """Per-group keyword lists; a group missing from the map uses the
        global REPLY_KEYWORDS. An empty list disables keyword triggering in
        that group (mentions, replies and pokes are unaffected)."""
        result: dict[int, list[str]] = {}
        for part in self.group_keyword_overrides.split("|"):
            part = part.strip()
            if not part or ":" not in part:
                continue
            gid, _, keywords = part.partition(":")
            gid = gid.strip()
            if not gid.isdigit():
                continue
            result[int(gid)] = [
                item.strip() for item in keywords.split(",") if item.strip()
            ]
        return result

    @property
    def proactive_group_set(self) -> set[int]:
        result: set[int] = set()
        for item in self.proactive_group_ids.split(","):
            item = item.strip()
            if item.isdigit():
                result.add(int(item))
        return result

    @property
    def db_file(self) -> Path:
        return Path(self.db_path)

    @property
    def sticker_folder(self) -> Path:
        if self.sticker_dir:
            return Path(self.sticker_dir)
        return self.db_file.parent / "stickers"
