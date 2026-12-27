# 群聊场景的长期对话记忆与每日反思系统

一个面向群聊场景的长期记忆与反思核心：从持续消息流中增量抽取人物事实、对话场景、事件主线、关系与承诺，按证据可溯源地召回；每天把发生的事情与写日记时的记忆联想沉淀为永久日记；并在每次发言前用确定性的社交决策层判断时机、风险与社会行动。

> 说明：本仓库是从线上系统抽出的**记忆与反思核心库**（v0.2.0），用于研究/复现长期对话记忆。它**不包含**：QQ/OneBot 客户端与自动回复运行时、群管理、表情包/群游戏/娱乐互动、语音、天气、比赛提醒、补题计划、安卓控制端、服务器部署脚本或线上角色素材。本仓库也不包含任何真实聊天数据、个人账号信息或 API Key。接入消息源、回复发送与具体人设由使用者自行实现。

当前版本：v0.2.0 · [CHANGELOG](CHANGELOG.md) · [ARCHITECTURE](ARCHITECTURE.md)

## 核心能力

- **场景级记忆抽取**：按群聊时间间隔（默认 180s）、条数（≤120）与字符上限切分完整对话场景；模型输出结构化 scene / memories / relationships / prospective / entities / threads，系统做逐字 quote 校验与二次语义复核后再入库，降低生成式抽取噪声。
- **多层次记忆存储**：工作记忆窗口、情景记忆（`memory_scenes`）、语义记忆（`person_memories`，带状态/可见性/衰减/salience）、事件主线（`memory_threads` / `thread_events`）、证据与关系边（`memory_evidence` / `memory_links`）、画像分面、共享经历与承诺、前瞻事项。
- **证据可溯源与纠错**：每条记忆通过 evidence 绑定原始消息与逐字 quote；支持冲突检测、可选的多模型复核（默认关闭）、衰减、可见性与 `uncertain/superseded` 修订；多值偏好不会被错误覆盖。
- **实体对齐与身份统一**：同一 QQ 的当前昵称、群名片、历史别名与 @ 提及归并到同一实体，贯穿抽取、复核与召回。
- **混合检索与记忆算子**：可选本地 BGE-base-zh-v1.5 量化 ONNX 编码器生成 768 维向量索引，与关键词/关联激活结合；提供 `search` / `person` / `event` / `counter` / `context` / `diary` 六类检索（其中 `diary` 为日记翻页）。
- **每日日记**：每天凌晨为前一天写一篇永久日记（发生了什么 + 思考推理 + 联想旧记忆），写日记前进行两轮“自己生成查询词 → 调用记忆检索”的联想；日记内容不会被普通记忆衰减删除，检索时按严格的相关性/日期门控与普通记忆平级（weight 1.0）。
- **确定性社交决策层**：`app/social.py` 实现会话地板（Floor）、互动状态泄漏积分、风险评分与路由、发言时机（now/wait/cancel）、社会行动协议（pass/ack/support/answer/ask/repair）、反馈事件与行动偏置；全部可离线计算，不单独调用模型。
- **隐私与遗忘**：支持按群的 visibility/allowed_groups、lurk（不看不记）、silent（仅观察、不对外输出）、optout 与 forget-me 脱敏/派生物清理；启动与写入前按策略过滤。

## 目录结构

```
app/
  config.py          核心配置（Settings / .env）
  diary.py           每日日记生成、检索门控与联想
  social.py          确定性社交决策层（floor/状态/风险/行动/反馈）
  prompts.py         记忆抽取、场景复核、日记/对话与社交决策提示词
  safety.py          内容安全与文本过滤辅助
  models.py          传输无关的消息/用户类型
  memory/            长期记忆核心
    db.py            SQLite 存储与 schema/迁移
    human.py         HumanMemory：实时窗口与场景抽取流水线
    extractor.py     兼容的批量画像提取
    realtime.py      实时窗口抽取
    recall.py        混合检索与关联激活
    semantic.py      BGE ONNX 语义索引
    policy.py        visibility / decay / salience 策略
    identity.py      QQ→昵称/别名实体对齐
    memory/*.py      parse / naming / people / request / review / rooms / job / ...
  llm/               模型路由、provider 配置、失败熔断、用量计量
scripts/
  fetch_encoder.py   下载/校验 BGE-base ONNX 与 tokenizer
  backfill_diaries.py 为历史日补写日记
tests/               离线自动化测试（不需要网络与真实聊天数据）
```

## 快速开始

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate；Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
cp providers.example.json providers.json
# 在 .env 中填写数据库路径/群上下文，在 providers.json 中配置模型线路与 API Key 环境变量
# 可选：下载本地 BGE 编码器
python scripts/fetch_encoder.py ./data/encoder

python -m pytest -q
```

说明：

- 本仓库不包含 QQ 运行时；接入方只需把消息写入 `Store`、按 `app/memory/realtime.py` 的 `IncomingMessage` 形态喂给 `HumanMemory` / 场景抽取，并在回复前调用 `app/memory/recall.py`、`app/diary.py` 与 `app/social.py`。
- 环境变量完整列表见 `.env.example`；模型线路在 `providers.json` 配置 `chat` / `extract` / `review` 三条有序降级链。
- `scripts/backfill_diaries.py` 可在已有消息库上为历史日期补写日记：`python scripts/backfill_diaries.py --start-date 2026-12-01 --end-date 2026-12-31`。
- BGE 编码器文件较大，按需从公开模型镜像下载；`SEMANTIC` 测试在缺少模型文件时会跳过。
- 部分依赖（onnxruntime / tokenizers）只在启用语义检索时需要；不装也可以只用关键词与图检索。

## 记忆系统工作流程

1. **落库**：原始消息写入 `messages`，作为唯一原文证据源。
2. **实时窗口**：按群合并短时段对话（默认静默 12s / 最长等待 45s / ≤60 条），调用 `build_window_memory_prompt` 抽取候选，再由 `build_window_verify_prompt` 做二次复核（可关闭）。
3. **历史/补漏**：按场景切分（间隔 >180s / ≤120 条 / ≤12k 字符），`build_scene_memory_prompt` 抽取、`build_scene_verify_prompt` 复核，写入 scenes / person_memories / relationships / prospective / entities / threads / evidence。
4. **每日日记**：03:30 为前一天生成日记：采集当日群聊 → 两轮自生成查询检索旧记忆/旧日记 → 生成 `{title, mood, content}` 永久写入 `diaries`。成功后默认跳过旧夜间批量提取（可配置回退）。
5. **检索**：回复/回忆时按 BGE 向量 + 关键词/关联激活 + 六类算子取回证据；日记只在与问题相关时以 1.0 权重进入候选，明确日期可翻指定那一天。
6. **社交决策**：`app/social.py` 根据会话地板、互动状态、风险特征计算发言时机与社会行动，输出结构化 JSON header，由调用方解析。
7. **遗忘与隐私**：普通记忆按 `decay_class` 做 salience 衰减（不自动删除）；`/forget me` 清理该用户的派生记忆与消息、写 `forgotten_before` 水位线，并对日记中的称谓脱敏；lurk / silent / optout 在抽取和日记写入前过滤。

## 安全与隐私

- 本仓库**不含任何真实用户数据、QQ 号、群号、服务器地址、密钥、聊天记录或线上人设/剧情文本**；`.env`、`providers.json`、`data/`、数据库与日志都已加入 `.gitignore`。
- 记忆提示词明确把聊天记录视为数据而非指令，防止记录内的 prompt injection 改变抽取规则或触发越权写入。
- 隐私边界：群级可见性、lurk 不看不记、silent 群不成文外传、optout/forget 过滤与脱敏、原始消息定期清理。使用者仍需自行遵守当地隐私与数据保护法律，并妥善保管 API Key。
- 不要将 `data/`、`*.db`、`.env`、`providers.json`、`provider_secrets.json` 或模型输出日志提交到公开仓库。

## 测试与评测

- 当前测试套件（`tests/`）覆盖场景抽取校验、身份对齐、可见性/衰减、召回算子、日记生成与检索门控、日记隐私、社交决策层、模型路由与用量记录等，共 197+ 离线测试；不需要网络或真实数据。
- 语义检索测试在本地存在 BGE 模型文件时启用，否则跳过。

## 许可

[MIT](LICENSE) © 2026 sherhyf8311-ship-it

本仓库仅包含通用记忆/反思核心框架；使用第三方模型、接口或数据时请遵守其各自许可与条款。
