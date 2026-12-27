# 架构概览（v0.2.0）

面向群聊场景的长期对话记忆、每日日记与社交决策核心。单进程 asyncio + SQLite 持久化；消息接入与回复发送不在本仓库内，由调用方适配。

## 数据流

```
群聊消息（调用方适配器）
   │
   ▼
Store (SQLite)
   ├─ messages / member_names / member_roles / entities / edges / entity_mentions
   ├─ 实时窗口（按群合并，静默/等待/条数阈值）
   │      └─ build_window_memory_prompt → 校验 → build_window_verify_prompt
   └─ 历史/补漏场景（时间间隔/条数/字符上限）
          └─ build_scene_memory_prompt → 逐字 quote 校验 → build_scene_verify_prompt
                 ▼
        memory_scenes / person_memories / person_relationships /
        prospective_items / memory_threads / thread_events /
        memory_evidence / memory_links / profile_facets /
        shared_experiences / bot_commitments
                 ▼
召回：BGE-base ONNX 向量 + 关键词/图激活 + search/person/event/counter/context/diary
                 ▼
回复前上下文（调用方） ── app/social.py：Floor/互动状态/风险/时机/社会行动 JSON
                 │
         03:30 日记任务：采集当日群聊
           → 两轮自生成查询调用 memory 检索（旧日记优先）
           → 生成 title/mood/content → diaries（永久记录，无衰减）
                 │
         检索时：严格内容/日期门控；权重 1.0 与普通记忆平级
```

## 记忆分层（SQLite 表）

| 层 | 表 | 说明 |
|---|---|---|
| 原始消息 | `messages` | 群聊原文（唯一证据源）；按保留期清理 |
| 身份与群成员 | `member_names` / `member_roles` / `profiles` | QQ → 当前/历史称呼、群角色、人物摘要 |
| 情景记忆 | `memory_scenes` | 完整对话场景 + topic / summary / importance / participants |
| 语义记忆 | `person_memories` | 人物事实；status / salience / decay_class / visibility / allowed_groups / source_scope / confidence |
| 事件主线 | `memory_threads` / `thread_events` | 跨场景的 目标→进展→延期→结果 |
| 证据与关系 | `memory_evidence` / `memory_links` | 逐字 quote 绑定原文；supports / updates / corrects / contradicts |
| 关系与前瞻 | `person_relationships` / `prospective_items` / `shared_experiences` / `bot_commitments` | 稳定关系、计划/承诺、共同经历、待履行承诺 |
| 画像分面 | `profile_facets` | 人物结构化分面摘要 |
| 向量 | `memory_vectors` / `memory_vector_epoch` | BGE ONNX 量化编码器向量 + epoch 失效围栏 |
| 社交状态 | `social_candidates` / `interaction_state` / `self_stance` / `repairs` / `action_feedback` / `feedback_events` | 确定性社交决策与反馈 |
| 日记 | `diaries` | 每日永久日记（标题、正文、mood、写时联想、生成时间） |
| 复核（可选） | `memory_review_queue` / `memory_reviews` | 原子 claim、有限重试、SAVEPOINT 回写；默认关闭 |

## 记忆策略

- **可见性与群边界**：`visibility`（global/group/restricted）、`allowed_groups`、`origin_group_id`；lurk 群不看不记；silent 群内容收窄到本群；optout 与 `forgotten_before` 水位线过滤。
- **衰减**：`policy.effective_salience` 按 `decay_class`（temporary 1d / episode 30d / thread 90d / shared 180d / stable 365d）计算半衰期衰减；普通记忆衰减只降低召回优先级，不自动删除；回忆时强化 salience。
- **日记**：与普通记忆不同，日记是**永久写下的记录**，不做衰减/遗忘；仅在主动注入时按内容词重合（≥2 个内容词、IDF 覆盖率≥0.25）或明确日期锚点门控；明确问某天只打开那一天的页面；写入日志前做两轮记忆联想。
- **多值事实**：同一 key 的多值偏好/不同取值并存，只有在明确纠正或单值 key 更新时才 supersede 旧条目。
- **召回**：证据优先；相似度只负责找候选，结论必须有来源支持；六类算子与群可见范围过滤。
- **身份**：`identity.py` 将同一 QQ 的群名片、账号昵称、历史曾用名与 @ 提及归并为同一实体。

## 模型路由与成本

- `chat / extract / review` 三条有序降级链；连续失败熔断；`LLMRouter.apply_config` 支持运行时热切换；`providers_store` 支持环境变量/本地覆盖/密钥文件。
- 按群计量 token 用量（`group_llm_usage`），供上层做预算控制。
- `memory_review_enabled` 默认关闭；开启时才消费 `review` 路由做冲突/更正复核心。

## 社交决策层（确定性）

`app/social.py` 不调用模型，只根据可观测状态计算：
- 会话地板 Floor（谁被回应、是否在问问题、话题切换阈值、活跃参与者）；
- 互动状态（engagement/tension/energy 的泄漏积分与半衰期）；
- 风险特征与风险分（歧义、敏感、冲突、公开度等）；
- 发言时机（now/wait/cancel）与社会行动（pass/ack/support/answer/ask/repair）；
- 反馈事件、行动偏置、自我立场与修复记录；
- 记忆边界助手（`memory_allowed` / `memory_score` / 重建式回忆）。

调用方把它的输出块注入回复提示词，模型按 `app/prompts.py` 的 JSON 协议返回结构化决策。

## 隐私与遗忘

- `/forget`：删除该用户的派生记忆/关系/线程/场景/画像/消息，写入 `forgotten_before:<qq>`，`optouts` 停止后续记录；日记中的当前昵称/别名脱敏为“某人”。
- optout / forgotten 用户不进入 `shared_experiences`、`bot_commitments` 等派生写入，也不参与日记采集。
- 日记采集过滤 `GROUP_WHITELIST` 之外、`MEMORY_LURK_GROUP_IDS` 与 `SILENT_GROUP_IDS` 的群，避免观察群内容通过日记外泄。
- 提示词把群聊/网页内容明确标为不可信数据；模型输出经过 quote 逐字校验与二次复核后才入库。
- 本仓库不包含任何网络控制端点、部署脚本、服务器信息、真实数据或密钥；密钥仅从环境变量读取。

## 范围边界

本仓库有意保持聚焦：只包含记忆、日记、召回、社交决策与对应的提示/测试/离线脚本；QQ 接入、消息发送、群管理、表情/游戏/语音/天气/比赛提醒/补题计划/移动端等上层功能不在仓库中，使用方可以在适配层按需组合。
