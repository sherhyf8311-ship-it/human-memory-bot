# 面向群聊场景的对话长期记忆系统

一个面向群聊场景的长期对话记忆系统与聊天机器人：支持日常对话参与、用户与事件信息的长期记录、基于线索的证据溯源召回，以及将分散对话沉淀为可核验的知识条目。

> 术语说明：本项目的记忆分层参考认知科学中工作记忆、情景记忆、语义记忆等概念，用于工程化的对话记忆组织。

本仓库是整理后的公开版本：已移除个人部署信息、密钥与角色设定，只保留通用框架与示例配置。

> 快照说明：本仓库为 2026-12-23 的代码快照，线上后续演进未同步至此；测试夹具与注释均已匿名化。第三方素材许可见 [NOTICE](NOTICE)，架构概览见 [ARCHITECTURE.md](ARCHITECTURE.md)。

当前版本：[v0.1.0](https://github.com/sherhyf8311-ship-it/human-memory-bot/releases/tag/v0.1.0) · [CHANGELOG](CHANGELOG.md)

## 核心能力

- **场景级记忆抽取管线**：消息落库后按对话场景切分（时间间隔 / 条数 / 字符上限），每个场景对应一次模型调用；模型输出结构化记忆、关系、承诺、实体、事件进展与原文引用。系统对模型输出执行逐字引用校验（要求引用文本命中原文），再经二次语义校验后分层入库，以降低生成式抽取的噪声。
- **多层次记忆存储**：采用工作记忆窗口、情景记忆（会话场景）、语义记忆（人物画像与稳定事实）与事件线程（跨场景事件主线）的多层次组织；支持记忆巩固、时间衰减与冲突修订。
- **证据可溯源**：每条记忆通过 evidence 表关联原始消息与 quote，支持按需回溯原文；对玩笑、假设、转述、引用与临时信息进行过滤，不作为稳定事实。
- **实体对齐与身份统一**：同一 QQ 的账号名、各群名片与历史别名归并为同一实体，贯穿抽取、校验、复核与召回全链路。
- **混合检索与记忆算子**：可选本地 BGE-small-zh 量化 ONNX 编码器生成向量索引，结合关键词与关联激活，提供 `search` / `person` / `event` / `counter` / `context` 五类检索算子；另包含网页/私聊/群档位/主动搭话/表情包/群游戏/群管理/防撤回等扩展能力。
- **稳定性与成本控制**：按用途划分三条有序模型降级链，配备连续失败 3 次熔断 120 秒与运行时热切换；按场景批量整理，并按群的记忆档位控制处理范围与调用量。

> 本仓库不包含安卓控制端与服务器部署脚本；它是一个可直接本地运行的 Python 应用，按自己的需要选择运行方式即可。

## 目录结构

```
app/                机器人核心（OneBot 客户端、对话、记忆、群管、路由等）
app/memory/         对话记忆系统（场景切分、抽取校验、分层存储、召回、语义检索）
tests/              自动化测试
scripts/            记忆重建、评测、离线模拟脚本
providers.example.json  模型线路示例
persona.md          通用默认人设（可替换为自己的角色设定）
.env.example        配置示例
```

## 快速开始

1. 准备配置：
   ```bash
   cp .env.example .env
   cp providers.example.json providers.json
   # 填写 .env 中的 OneBot 地址/令牌、管理员 QQ 等
   # 在 providers.json 中配置模型线路与 API Key 环境变量
   ```
2. 安装依赖并运行：

```bash
pip install -r requirements.txt
python -m app.main
```

3. 配置 LLBot / OneBot 11 协议端并连接机器人（默认 `ONEBOT_WS_URL=ws://127.0.0.1:3001`）。
4. 运行测试：

```bash
python -m pytest -q
```

缺少 Pillow 或中文字体时，个别图片规范化测试会跳过/失败；这些依赖只在图片/表情相关功能需要。

## 配置说明

- 完整环境变量见 `.env.example`（含群白名单、四档发言权限：普通/收紧/静默/装死、记忆整理档位、模型路由等）。
- 模型线路在 `providers.json` 配置：`chat` / `extract` / `review` 三条有序降级链；`providers` 定义各 provider 的 `base_url`、`model`、`api_key_env`、超时与 token 上限。
- 默认 `persona.md` 为通用群友设定；可替换为自己的角色设定。
- 记忆整理支持按群档位（优先/跟随/潜水），可在配置或管理接口中调整。

## 记忆系统工作流程

1. 消息写入 SQLite；
2. 实时处理窗口（静默 12s / 最长等待 45s / 单批 ≤60 条）与每日批量任务双通道触发；
3. 按时间间隔 >180s / ≤120 条 / ≤12k 字符切分对话场景；
4. 模型结构化抽取 → 原文逐字校验 → 二次语义复核 → 分层写入（scenes / memories / threads / events / evidence / profiles）；
5. 回复阶段按线索召回：向量语义 + 关键词/关联激活 + 五类检索算子；
6. 冲突与更正进入强模型复核队列（可配置 review 路由），复核通过后回写。

## 安全与隐私提醒

- 不要把 `.env`、`providers.json`、`keys/`、`data/`、`control_overrides.json` 提交到仓库（已在 `.gitignore` 中忽略）。
- `providers.json` / `provider_secrets.json` 中的 API Key 只写在本地部署环境中；仓库只提供 `providers.example.json`。
- 记忆内容包含真实聊天数据，`data/`、数据库文件与日志均不应上传。

## 第三方素材与许可

- `app/assets/prank/0.png / 1.png / 2.png`（撅 meme 模板帧）来自 meme-generator-contrib（MIT），署名与许可全文见 [NOTICE](NOTICE)。
- 「吃」动画模板及其头像遮罩涉及受版权保护的角色美术，**不在本仓库分发**；模板缺失时该命令回退为文字回复，详见 [NOTICE](NOTICE)。

## 版本与维护

- 版本号遵循语义化版本（SemVer），当前 `v0.1.0`，以 `app/__init__.py` 的 `__version__` 为准。
- 每次发布同步更新 [CHANGELOG.md](CHANGELOG.md)，打 `vX.Y.Z` tag 并创建 GitHub Release。
- 公开仓库保持“干净历史”：不重写已发布历史，后续以正常提交递增版本。

## License

[MIT](LICENSE) © 2026 sherhyf8311-ship-it

第三方模型 / 表情素材的使用请同时遵守对应平台与服务条款。
