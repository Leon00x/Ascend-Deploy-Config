# DeepSeek V4.1 Flash W4A8 · ModelArts 部署交接

更新于 2026-12-18 · [代码仓库](https://github.com/Leon00x/Ascend-Deploy-Config) · 分支 `main`

**先验收 sv034，再单独测试 sv035。** 两版都部署在两台 Atlas A2 上，每台 8 张 NPU。P 负责预填充，D 负责解码。当前最大的未决问题是 sv035 能否在目标资源池以 TP1 加载 1214 权重。sv034 继续使用已有启动成功反馈的 TP2 配置。

## 1. 接手时先看这里

| 范围 | 交接时的状态 | 接手动作 |
| --- | --- | --- |
| Git 基线 | [74a7d7e](https://github.com/Leon00x/Ascend-Deploy-Config/commit/74a7d7e8897345fc79254d5f591dd5060870e59a) 已推送到 `main`，包含两版亲和开关、sv035 完整目录和交接文档 | 运行下方命令核对本地工作树与基线的差异 |
| [sv034 指南](./DeepSeek-V4.1-Flash-1017-W4A8-sv034/deploy-guide-v034.md) · [脚本](./DeepSeek-V4.1-Flash-1017-W4A8-sv034/scriptsv034/) | 1017 权重，TP2，会话亲和默认关闭 | 优先验收，记录实际部署的脚本版本 |
| [sv035 指南](./DeepSeek-V4.1-Flash-1214-W4A8-sv035/deploy-guide-v035.md) · [脚本](./DeepSeek-V4.1-Flash-1214-W4A8-sv035/scriptsv035/) | 1214 权重，TP1，会话亲和默认关闭 | 单独验证镜像、权重加载和新版代理 |

```bash
git status --short --branch --untracked-files=all
git log -1 --oneline
git diff 74a7d7e -- DeepSeek-V4.1-Flash-1017-W4A8-sv034/ DeepSeek-V4.1-Flash-1214-W4A8-sv035/
```

## 2. 两版默认配置

以下是工作树中的配置。实际部署时以对应版本指南中的环境变量、启动命令和探针为准。

| 配置 | sv034 · 交付主线 | sv035 · 验证方案 |
| --- | --- | --- |
| 参考教程 | [v0.34.0rc A2 1P1D](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) | [v0.35.0rc A2 1P1D](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) |
| 权重 / 镜像标签 | 1017 W4A8 / `v0.34.0rc1` | 1214 W4A8 / `v0.34.0rc1` |
| P 并行度 / 端口 | DP1 × TP2 × PCP4 / `8001` | DP2 × TP1 × PCP4 / `7100–7101` |
| D 并行度 / 端口 | DP4 × TP2 / `8002–8005` | DP8 × TP1 / `7100–7107` |
| P / D 每 rank 每轮 token 预算 | 4096 / 512 | 4096 / 512 |
| P / D 每 rank 最大序列数 | 16 / 72 | 16 / 72 |
| P 端 MegaMoE | `enable_fused_mc2=2` | 沿用框架默认值 |
| 代理 / DP RPC / 指标端口 | `8000` / `29500` / `9100` | `2999` / `12321` / `9100` |

两版都使用 Model Runner V2、PP1、最大上下文 1,048,576 token 和 DSpark 步长 5。P、D 分别固定 KV Cache 为 4,900,000,000 和 4,600,000,000 字节。单独修改 `--gpu-memory-utilization` 不会改变这两个值。

**sv035 的版本号指教程和代理版本。** 按上次确认的方案，镜像和端口沿用当时的官方教程，镜像仍选 `quay.io/ascend/vllm-ascend:v0.34.0rc1`。该镜像与 1214 权重及新版参数的兼容性待实测。

历史方案保留在 [original](./DeepSeek-V4.1-Flash-1017-W4A8-original/) 和 [sv032](./DeepSeek-V4.1-Flash-1017-W4A8-sv032/)。前者 P 为 DP1/TP8，D 为 DP4/TP2。后者使用 1017 权重，并行度与 sv035 相同。

## 3. 已确认的配置规则

- **部署拓扑由环境变量和启动器统一管理。** P、D 填同一套 `PREFILL_DP_SIZE`、`PREFILL_TP_SIZE`、`PREFILL_PCP_SIZE`、`DECODE_DP_SIZE`、`DECODE_TP_SIZE`，各自设置 `NODE_ROLE=prefill` 或 `decode`。P 的 DP × TP × PCP 和 D 的 DP × TP 都应等于 8。
- **入口仅保留八类拓扑参数。** `--tensor-parallel-size`、`--data-parallel-size`、`--prefill-context-parallel-size`、`--pipeline-parallel-size`、`--data-parallel-rank`、`--data-parallel-address`、`--data-parallel-rpc-port`、`--port` 及对应别名不能从 vLLM 启动参数覆盖。
- **调优使用 vLLM 原生参数。** 命令行覆盖模板默认值，JSON 传完整对象，未指定项沿用模板。其他选项直接透传，包括池化相关选项。参数兼容性由 vLLM 校验，不恢复旧的 `vllm_args.py` 白名单。
- **改端口时同步平台配置。** 两端保持 `PREFILL_PORT`、`DECODE_PORT` 一致，按需调整 `DP_RPC_PORT`。修改 `PROXY_PORT` 或 `METRICS_PORT` 后，同步修改 ModelArts 业务入口或自定义采集端口，并核对网络放通规则。
- **会话亲和默认关闭。** 仅 P 端可设 `ENABLE_PREFILL_AFFINITY=1`，未设或设为 `0` 都关闭。sv034 只有一个 P 引擎。sv035 测试亲和时，同一会话保持 `X-Session-Id` 不变，确认平台透传该头。D 端仍按负载分配。请求日志和缓存明细默认开启。

## 4. 启动、池化和监控

1. 两端挂载同一份权重和对应版本的完整脚本目录。ModelArts 的 P、D 单元都必须设置 `MODEL_PATH`。SFS 填 `/sfs/model/weight`。OBS 将脚本和权重分别挂载到 `/code/` 和 `/weight/`，填 `/weight/`。`entrypoint.sh` 调用 `get_ip.py` 解析 ModelArts Rank Table，`launch_online_dp.py` 按 rank 分配设备和端口，通过 `run_dp_template_p.sh` 或 `run_dp_template_d.sh` 启动 vLLM。
2. 默认 `ENABLE_MEMCACHE_POOL=0`，P、D 并行启动，仍通过 `MooncakeConnectorV2` 直传 KV Cache。启用池化时两端都设为 `1`。P 先启动 MetaService。D 确认 P 的 `5000`、`6000` 均可连接后即与 P 并行加载，无需等待 P 引擎就绪。池化模式下 D 默认关闭异步调度。纯 DRAM 方案每台预留约 200 GB，先核对对应指南的依赖、RDMA 和端口要求。
3. P 确认全部引擎 `/health` 返回 200 后才启动代理 `load_balance_proxy_server_example.py`。`check.sh` 执行启动、就绪、存活探针，P 就绪探针还检查代理 `/healthcheck`。
4. `prefill_cache_log.py` 异步输出缓存日志。用 `X-Request-Id` 在 P 容器或 LTS 查 `event=prefill_cache` 和 `request_id=<请求 ID>`。日志中的 `cached_tokens=0` 表示零命中，`missing` 表示 P 未给出有效值，后者也可能在响应中回填为 0。池化命中看 P 端的 `memcache_get_hits_dram_total`。sv034 使用 `:18000/metrics`，sv035 默认使用 `:8000/metrics`，可用 `MEMCACHE_METRICS_PORT` 调整 sv035 的端口。
5. `metrics_exporter.py` 在每次请求 `:9100/metrics` 时实时抓取本机各引擎，保留直方图和原标签，增加 `node_role`、`dp_rank`，各 rank 不求和。`vllm:` 改为 `vllm_`，过滤 `_created`。默认 `METRICS_MAX_BYTES=240000`，超限先移除 HELP，再整组裁剪。若目标平台仍限 32 KB，可改为 `32000` 并检查指标缺失情况。

## 5. 验证记录与下一步

2026-12-18 在 Python 3.12 隔离环境复测 `74a7d7e`，sv034 通过 25 项，sv035 通过 26 项。此前的模拟联调覆盖池化开关、代理、探针、指标、流式与非流式请求，以及亲和变量未设置、0、1 三种情况。真实权重加载、RDMA 和性能仍需实机验收。

从仓库根目录用 `uv` 创建临时隔离环境并运行测试。已有 Python 3.12 虚拟环境时，也可安装下列五个依赖后，在各版本目录运行 `python -B -m unittest discover -s tests`。

```bash
uv run --directory DeepSeek-V4.1-Flash-1017-W4A8-sv034 --isolated --no-project --python 3.12 \
  --with prometheus-client,httpx,regex,fastapi,uvicorn python -B -m unittest discover -s tests
uv run --directory DeepSeek-V4.1-Flash-1214-W4A8-sv035 --isolated --no-project --python 3.12 \
  --with prometheus-client,httpx,regex,fastapi,uvicorn python -B -m unittest discover -s tests
```

### 先验收 sv034

- [ ] 记录镜像摘要、权重版本、脚本差异、驱动和固件、启动命令及环境变量。保留旧服务或完整回退配置。按指南第 2、3 节核对两端各 8 卡和六项探针。
- [ ] 先从 P 容器请求代理，再从 ModelArts 业务入口验证。连续发送相同长前缀，每次更换 `X-Request-Id`，核对 P 日志与 `usage.prompt_tokens_details.cached_tokens`。流式请求加 `"stream_options":{"include_usage":true}` 并检查末尾 usage 帧。
- [ ] 两端检查 `vllm_engine_scrape_up`，P 应有 1 条、D 应有 4 条，值均为 1。记录 `vllm_exporter_payload_bytes`，确认 `vllm_exporter_families_dropped=0`，核对 AOM 实际入库的标签与指标。
- [ ] sv034 的 P 端在预算 8192 时，1M 上下文所需 KV 缓存为 4.85 GiB，超过固定预算 4.56 GiB。已将 P 预算恢复为 4096，D 保持 512。先验证 1M 容量和启动结果，再评估吞吐。

### 再验证 sv035

- [ ] 先按指南默认配置验证 1214 权重能否加载，核对 P 的 2 个和 D 的 8 个引擎。若 TP1 再次失败，保留首个报错的节点、rank 和完整日志，再评估 TP2。
- [ ] 历史四个 D rank 样本共 49 个指标族，合并后 224,487 字节，去掉 HELP 后 219,145 字节。重新测八个 D rank 的响应大小和裁剪数，确认关键指标在 AOM 可见。
- [ ] 亲和与池化分开测试。先对照亲和开关下的 `prefill_endpoint` 和缓存命中，再单独启用池化，检查 MetaService、D 启动顺序和 DRAM 命中。

### Engram 故障留档

新加坡 ModelArts 910B3 环境曾在 D 端 DP8/TP1 初始化 Engram 时出现 `aclrtHostRegisterV2 failed: rc=207001 size=12288533824`。同事反馈改为 DP4/TP2 后启动成功，后来 P 端也改为 TP2。**根因未确认。**

当时采样的是已经启动的 TP2 容器。`/dev/shm` 为 768 GiB 的 tmpfs，挂载参数未见 `huge=advise`，`ShmemHugePages` 和 `ShmemPmdMapped` 均为 0。可请 ModelArts 团队评估在创建测试 Pod 时为该挂载增加 `huge=advise`，保持容量不变做对照。现有数据无法证明缺少该选项导致 TP1 失败。

## 6. 后续维护

部署指南直接放在各版本目录，P、D 分列环境变量和可复制的启动命令，版本差异集中在末节。修改默认参数时同步核对模板、代理、探针、采集和指南。官方文档有歧义且会影响部署结果时，先确认再调整。公开仓库不写客户桶名、实际连接信息或凭据。
