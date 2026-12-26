# Changelog

本项目的版本号遵循 [Semantic Versioning](https://semver.org/)；变更记录参考 [Keep a Changelog](https://keepachangelog.com/) 整理。当前版本号以 `app/__init__.py` 中的 `__version__` 为准。

## [0.1.0] - 2026-12-26

首个公开版本（代码快照对应 2026-12-23 的线上核心，后续线上增量未纳入本次快照）。

### 包含

- 场景级记忆抽取管线：消息落库 → 对话场景切分 → 模型结构化抽取 → 逐字引用校验 → 二次语义复核 → 分层入库。
- 多层次记忆存储：工作记忆窗口、情景记忆（会话场景）、语义记忆（人物稳定事实与画像）、事件线程、证据链接、承诺与前瞻记忆。
- 证据可溯源：evidence 表绑定原始消息与逐字 quote；支持冲突检测、复核队列与衰减（`decay_class` / salience / visibility）。
- 实体对齐：同一 QQ 的昵称、群名片、历史别名归并为同一实体。
- 混合检索：本地 BGE-small-zh 量化 ONNX 向量 + 关键词/关联激活 + `search/person/event/counter/context` 五类检索算子。
- 模型路由：`chat / extract / review` 三段有序降级链、连续失败熔断与运行时热切换；按群 token 计量。
- 群聊策略与扩展：四档发言权限、主动搭话、群管理意图协议、私聊模式、限流、表情互动（需自备模板）、网页搜索等。
- 可选的本机 `/control/*` 管理 API（token 鉴权；不依赖任何外部客户端）。
- 自动化测试套件与离线评测/回放脚本。

### 公开版清理

- 移除安卓控制台（`mobile/`）、服务器部署脚本（Dockerfile / docker-compose 等）及个人部署信息、密钥、角色设定。
- 测试夹具与注释匿名化。
- 移除受版权保护的角色动画模板，第三方 MIT 素材署名见 [NOTICE](NOTICE)。
- 新增 [ARCHITECTURE.md](ARCHITECTURE.md) 架构概览与 [NOTICE](NOTICE)。

### 已知边界

- 本仓库为纯 Python 应用快照，不含安卓客户端与服务器部署文件。
- 快照不含后续线上增量（语音转写、补题计划、比赛播报、BGE-base 升级、私聊多窗口限流等）。
