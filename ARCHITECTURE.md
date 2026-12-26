# 架构概览（2026-12-23 快照）

面向群聊的对话长期记忆系统。单进程 asyncio 服务 + SQLite 持久化 + OneBot 11 协议端（LLBot）+ 多模型路由。

## 数据流

```
QQ 群消息 ──OneBot WS──▶ on_event
   ├─ 触发/档位/限流/黑名单/自动撤回 等前置闸门
   ├─ 落库 messages（逐字原文，作为唯一证据源）
   ├─ 实时窗口（静默 12s / 最长 45s / ≤60 条）──▶ HumanMemory 场景抽取
   └─ 回复决策（burst → turn focus → 模型 JSON + 正文）
每日 03:30 job ──▶ backlog 场景切分（间隔>180s / ≤120 条 / ≤12k 字符）──▶ 抽取
抽取输出 ──▶ 逐字 quote 校验 ──▶ 二次语义复核 ──▶ 分层入库
冲突/更正 ──▶ review 队列 ──▶ 强模型复核 ──▶ 原子回写
回复时 ──▶ 召回（BGE 向量 + 关键词/图激活 + 五类算子）──▶ 上下文注入
```

## 记忆分层（SQLite 表）

| 层 | 表 | 说明 |
|---|---|---|
| 工作记忆 | 实时窗口（内存） | 按群合并的短时段对话缓冲 |
| 情景记忆 | `memory_scenes` | 完整对话场景 + topic/summary/importance |
| 语义记忆 | `person_memories` | 人物稳定事实；status/salience/decay_class/visibility |
| 事件主线 | `memory_threads` / `thread_events` | 跨场景目标→进展→结果 |
| 证据 | `memory_evidence` / `memory_links` | 逐字 quote 绑定原文；supports/updates/corrects/contradicts |
| 画像/共享 | `profiles` / `profile_facets` / `shared_experiences` / `bot_commitments` / `prospective_items` | 摘要、 facets、共同经历、承诺、前瞻 |
| 向量 | `memory_vectors` / `memory_vector_epoch` | BGE-small-zh 量化 ONNX 向量 + epoch 失效围栏 |
| 复核 | `memory_review_queue` / `memory_reviews` | 原子 claim、≤3 次尝试、SAVEPOINT 回写 |

## 召回与衰减

- `policy.effective_salience`：base salience × 半衰期衰减（按 `decay_class`），参考 `last_reinforced_at / last_confirmed_at / last_seen_ts`。
- `recall.py`：证据优先；相似度只找候选，结论必须有来源支持；五类算子 `search/person/event/counter/context`。
- 可见性：`visibility / allowed_groups / origin_group_id`；silent 群内容收窄；opt-out 与 forget 水位线。
- 身份：`identity.py` 将同一 QQ 的昵称/群名片/历史别名归并为单一实体。

## 模型路由与成本

- `chat / extract / review` 三条有序降级链；连续失败 3 次熔断 120s；`LLMRouter.apply_config` 运行时热切换。
- 按群 token 计量（`group_llm_usage`）；按群记忆档位（优先/跟随/潜水）控制抽取范围。

## 控制面与安全

- 可选的 localhost `/control/*` 管理 API（token 鉴权）；不依赖任何外部客户端，可直接关闭。
- 群管理动作需模型声明意图 + 真实回合来源 + _roster 校验 + 执行回执确认；拒绝原因码化。

## 快照边界

本仓库不含安卓控制端与服务器部署脚本，按本地 Python 应用运行即可。本快照不含后续线上增量（语音转写、补题计划、比赛播报、BGE-base 升级、私聊多窗口限流等）。测试夹具与注释已匿名化；第三方素材许可见 NOTICE。
