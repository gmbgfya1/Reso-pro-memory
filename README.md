# Astra-2 Pro v3.1p Rev2

核心指纹 `04bb426312b74f0a58d7c46cdbeaf78e8f793a4f43d6893a61f9af5c12f734ef`。参赛适配器指纹 `6ca5e408002d0b8d5831b991a6827db97480d76b5b1dfe4863a11c11e788e564`。

在工作树根目录运行，将官方 `benchmark-2.2/harness` 所在路径加入 `PYTHONPATH`。依赖固定于 `Astra2/external_bench_adapter/requirements.txt`。System 从 `Astra2/snapshots/pro_v3_1p_04bb426312b7` 验签，并按官方 `ingest / retrieve / mark / rewind` 接口接管当前可见数据。

提示词依次包含官方角色说明、归档召回和最近六轮。自然榜现场尾巴纳入本次可见近窗，回卷后随临时状态清除。系统 Flash 暂时不可用时由锁定核心回退，BGE 故障和官方封顶直接报错。

本地 BGE 服务入口为 `python -X utf8 -B -m Astra2.external_bench_adapter.embedding_service --port 18878`。网关配置 `BENCH22_LOCAL_URL=http://127.0.0.1:18878/v1`。评测器将其 `OPENAI_BASE_URL` 交给 System。BGE 以 `local:bge-small-zh-v1.5` 走 embeddings，全部对话走同一网关的 Flash。System 与评测器使用独立进程，只有评测器使用评测令牌。

官方 runner 和 natural 可在 `Astra2.external_bench_adapter.harness.registered_system()` 注册范围内运行，系统名 `astra2-pro-v31p`。模型及许可见 `model-manifest.json` 与 `licenses/FlagEmbedding-LICENSE`。本项目源码采用根目录 `LICENSE`（MIT License）开源发布，上游模型与 SDK 许可原件详见 `licenses/` 与 `model-manifest.json`。
