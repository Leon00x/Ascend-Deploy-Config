# DeepSeek V4.1 Flash W4A8 · ModelArts 部署交接

更新于 2026-12-27 · [代码仓库](https://github.com/Leon00x/Ascend-Deploy-Config) · 分支 `main`

**香港局点 T 证券客户已完成 1017 / sv034 和 1214 / sv035 两版压测。** 第 5 节按相同档位对比 sv034 重新部署后的第二轮与 sv035。12 月 20 日的 sv034 直接启动报告另作历史基线。两版都使用两台 Atlas A2，每台 8 张 NPU，P 负责预填充，D 负责解码。

## 1. 接手时先看这里

| 范围 | 交接时的状态 | 接手动作 |
| --- | --- | --- |
| Git 基线 | [f0f3dfb](https://github.com/Leon00x/Ascend-Deploy-Config/commit/f0f3dfb8874d6a5c4a3e85fb5718b12ad8255069) 已归档 sv034 直接启动压测数据，保留 sv035 调整前的配置 | 运行下方命令核对本地工作树与基线的差异 |
| [sv034 指南](./DeepSeek-V4.1-Flash-1017-W4A8-sv034/deploy-guide-v034.md) · [脚本](./DeepSeek-V4.1-Flash-1017-W4A8-sv034/scriptsv034/) | 1017 权重，TP2，会话亲和默认关闭 | 对照 [12 月 20 日直接启动报告](./测试数据/DeepSeek-V4.1-Flash-W4A8-sv034-直接启动性能测试报告-2026-12-20.md) 复测 |
| [sv035 指南](./DeepSeek-V4.1-Flash-1214-W4A8-sv035/deploy-guide-v035.md) · [脚本](./DeepSeek-V4.1-Flash-1214-W4A8-sv035/scriptsv035/) | 1214 权重，TP2，会话亲和默认关闭 | 查阅 [香港局点 1214 压测报告](./测试数据/DeepSeek-V4.1-Flash-1214-W4A8-sv035-香港局点-T证券客户-性能测试报告-2026-12-27.md)，复核 KV 容量和捕图日志 |

```bash
git status --short --branch --untracked-files=all
git log -1 --oneline
git diff f0f3dfb -- DeepSeek-V4.1-Flash-1017-W4A8-sv034/ DeepSeek-V4.1-Flash-1214-W4A8-sv035/
```

## 2. 两版默认配置

以下是工作树中的配置。实际部署时以对应版本指南中的环境变量、启动命令和探针为准。

| 配置 | sv034 · 交付主线 | sv035 · 验证方案 |
| --- | --- | --- |
| 参考教程 | [v0.34.0rc A2 1P1D](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) | [v0.35.0rc A2 1P1D](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) |
| 权重 / 镜像标签 | 1017 W4A8 / `v0.34.0rc1` | 1214 W4A8 / `v0.35.0rc1` |
| P 并行度 / 端口 | DP1 × TP2 × PCP4 / `8001` | DP1 × TP2 × PCP4 / `7100` |
| D 并行度 / 端口 | DP4 × TP2 / `8002–8005` | DP4 × TP2 / `7100–7103` |
| P / D 每 rank 每轮 token 预算 | 4096 / 512 | 8192 / 512 |
| P / D 每 rank 最大序列数 | 16 / 72 | 16 / 72 |
| P 端 MegaMoE | `enable_fused_mc2=2` | `enable_fused_mc2=2` |
| P / D 显存利用率参数 | `0.97` / `0.97` | `0.92` / `0.95` |
| P / D KV Cache | 固定 `4900000000` / `4600000000` 字节 | 两端自动测算 |
| D 端 DSpark `enforce_eager` | `false` | `false` |
| P / D `ACLNN_CACHE_LIMIT` | 默认 `100000`，可通过环境变量覆盖 | 默认 `100000`，可通过环境变量覆盖 |
| 代理 / DP RPC / 指标端口 | `8000` / `29500` / `9100` | `2999` / `12321` / `9100` |

两版都使用 Model Runner V2、PP1、最大上下文 1,048,576 token 和 DSpark 步长 5。升级 sv035 时，在 ModelArts 两个单元同步更新五个拓扑变量和启动命令，移除旧的 `--kv-cache-memory-bytes`。显式指定该参数会覆盖自动分配策略。

sv035 按[官方 A2 教程第 4.1 节](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#41-docker-image-installation)选用 `quay.io/ascend/vllm-ascend:v0.35.0rc1`。同步到 SWR 后，P、D 两端使用同一份镜像。1214 权重和 TP2 调优配置仍需在 ModelArts 上实测。

历史方案保留在 [original](./DeepSeek-V4.1-Flash-1017-W4A8-original/) 和 [sv032](./DeepSeek-V4.1-Flash-1017-W4A8-sv032/)。前者 P 为 DP1/TP8，D 为 DP4/TP2。后者使用 1017 权重，P 为 DP2/TP1/PCP4，D 为 DP8/TP1。

## 3. 已确认的配置规则

- **部署拓扑由环境变量和启动器统一管理。** P、D 填同一套 `PREFILL_DP_SIZE`、`PREFILL_TP_SIZE`、`PREFILL_PCP_SIZE`、`DECODE_DP_SIZE`、`DECODE_TP_SIZE`，各自设置 `NODE_ROLE=prefill` 或 `decode`。P 的 DP × TP × PCP 和 D 的 DP × TP 都应等于 8。
- **入口仅保留八类拓扑参数。** `--tensor-parallel-size`、`--data-parallel-size`、`--prefill-context-parallel-size`、`--pipeline-parallel-size`、`--data-parallel-rank`、`--data-parallel-address`、`--data-parallel-rpc-port`、`--port` 及对应别名不能从 vLLM 启动参数覆盖。
- **调优使用 vLLM 原生参数。** 命令行覆盖模板默认值，JSON 传完整对象，未指定项沿用模板。其他选项直接透传，包括池化相关选项。参数兼容性由 vLLM 校验，不恢复旧的 `vllm_args.py` 白名单。
- **改端口时同步平台配置。** 两端保持 `PREFILL_PORT`、`DECODE_PORT` 一致，按需调整 `DP_RPC_PORT`。修改 `PROXY_PORT` 或 `METRICS_PORT` 后，同步修改 ModelArts 业务入口或自定义采集端口，并核对网络放通规则。
- **会话亲和默认关闭。** 仅 P 端可设 `ENABLE_PREFILL_AFFINITY=1`，未设或设为 `0` 都关闭。两版默认都只有一个 P 引擎。调整为多个 P 引擎后测试亲和时，同一会话保持 `X-Session-Id` 不变，确认平台透传该头。D 端仍按负载分配。请求日志和缓存明细默认开启。

## 4. 启动、池化和监控

1. 两端挂载同一份权重和对应版本的完整脚本目录。ModelArts 的 P、D 单元都必须设置 `MODEL_PATH`。SFS 填 `/sfs/model/weight`。OBS 将脚本和权重分别挂载到 `/code/` 和 `/weight/`，填 `/weight/`。`entrypoint.sh` 调用 `get_ip.py` 解析 ModelArts Rank Table，`launch_online_dp.py` 按 rank 分配设备和端口，通过 `run_dp_template_p.sh` 或 `run_dp_template_d.sh` 启动 vLLM。
2. 默认 `ENABLE_MEMCACHE_POOL=0`，P、D 并行启动，仍通过 `MooncakeConnectorV2` 直传 KV Cache。启用池化时两端都设为 `1`。P 先启动 MetaService。D 确认 P 的 `5000`、`6000` 均可连接后即与 P 并行加载，无需等待 P 引擎就绪。池化模式下 D 默认关闭异步调度。纯 DRAM 方案每台预留约 200 GB，先核对对应指南的依赖、RDMA 和端口要求。
3. P 确认全部引擎 `/health` 返回 200 后才启动代理 `load_balance_proxy_server_example.py`。`check.sh` 执行启动、就绪、存活探针，P 就绪探针还检查代理 `/healthcheck`。
4. `prefill_cache_log.py` 异步输出缓存日志。用 `X-Request-Id` 在 P 容器或 LTS 查 `event=prefill_cache` 和 `request_id=<请求 ID>`。日志中的 `cached_tokens=0` 表示零命中，`missing` 表示 P 未给出有效值，后者也可能在响应中回填为 0。池化命中看 P 端的 `memcache_get_hits_dram_total`。sv034 使用 `:18000/metrics`，sv035 默认使用 `:8000/metrics`，可用 `MEMCACHE_METRICS_PORT` 调整 sv035 的端口。
5. `metrics_exporter.py` 在每次请求 `:9100/metrics` 时实时抓取本机各引擎，保留直方图和原标签，增加 `node_role`、`dp_rank`，各 rank 不求和。`vllm:` 改为 `vllm_`，过滤 `_created`。默认 `METRICS_MAX_BYTES=240000`，超限先移除 HELP，再整组裁剪。若目标平台仍限 32 KB，可改为 `32000` 并检查指标缺失情况。

## 5. 验证记录与下一步

2026-12-26 在 Python 3.12 隔离环境复测，sv034 通过 30 项，sv035 通过 31 项。sv035 另用模拟引擎、HTTP 响应、代理和指标进程验证了默认入口、五个 rank 的设备和端口分配、代理后端列表及采集数量。香港局点的实机压测结果见下文。RDMA、1M 上下文容量和 DSpark 捕图仍需结合运行日志验收。

从仓库根目录用 `uv` 创建临时隔离环境并运行测试。已有 Python 3.12 虚拟环境时，也可安装下列五个依赖后，在各版本目录运行 `python -B -m unittest discover -s tests`。

```bash
uv run --directory DeepSeek-V4.1-Flash-1017-W4A8-sv034 --isolated --no-project --python 3.12 \
  --with prometheus-client,httpx,regex,fastapi,uvicorn python -B -m unittest discover -s tests
uv run --directory DeepSeek-V4.1-Flash-1214-W4A8-sv035 --isolated --no-project --python 3.12 \
  --with prometheus-client,httpx,regex,fastapi,uvicorn python -B -m unittest discover -s tests
```

### sv034 香港局点 · T 证券客户

[2026-12-26 两轮性能测试报告](./测试数据/DeepSeek-V4.1-Flash-W4A8-sv034-香港局点-T证券客户-两轮性能测试报告-2026-12-26.md) 记录了香港局点重新部署前后的结果。第一轮完成 20 档 cold 和 2 次单请求测试，共 322 个正式请求。第二轮完成 24 档 cold、24 档 cache90 和 5 档 69.5k 工作负载，共 892 个正式请求。两轮纳入统计的请求全部成功。

两轮可直接对比的 20 档 cold 输出吞吐均有提升，变化中位数为 **+39.2%**，平均 TPOT 的变化中位数为 **−32.2%**。重部署前已同步 `f208d3a` 的两项模板改动，P、D 默认 `ACLNN_CACHE_LIMIT=100000`，D 端 DSpark 默认 `enforce_eager=false`。两轮结果无法单独量化任一参数的影响，草稿模型捕图情况仍需查运行日志确认。

### sv035 香港局点 · T 证券客户

[2026-12-27 性能测试报告](./测试数据/DeepSeek-V4.1-Flash-1214-W4A8-sv035-香港局点-T证券客户-性能测试报告-2026-12-27.md) 记录了升级到 1214 权重和 `v0.35.0rc1` 镜像后的结果。53 档全部完成，892 个正式请求全部成功，另有 262 个预热请求。下表按各档输出吞吐相对同局点 sv034 第二轮的变化计算中位数。

| 场景 | 吞吐提升档数 / 总档数 | 吞吐变化中位数 |
| --- | ---: | ---: |
| cold | 6 / 24 | −7.0% |
| cache90 | 10 / 24 | −1.7% |
| 69.5k 输入、658 输出 | 4 / 5 | +10.1% |
| 全部 | 20 / 53 | −3.4% |

69.5k 输入、并发 32 时，输出吞吐从 442.6 升至 667.1 tok/s，平均 TTFT 从 20.8 秒降至 7.5 秒，平均 TPOT 从 16.38 升至 21.27 毫秒。权重、镜像、P 端 token 预算和 KV 分配策略均有变化，单批测试无法分离各项改动的影响。

### sv034 基线复测

- [ ] 记录镜像摘要、权重版本、脚本差异、驱动和固件、启动命令及环境变量。保留旧服务或完整回退配置。按指南第 2、3 节核对两端各 8 卡和六项探针。
- [ ] 先从 P 容器请求代理，再从 ModelArts 业务入口验证。连续发送相同长前缀，每次更换 `X-Request-Id`，核对 P 日志与 `usage.prompt_tokens_details.cached_tokens`。流式请求加 `"stream_options":{"include_usage":true}` 并检查末尾 usage 帧。
- [ ] 两端检查 `vllm_engine_scrape_up`，P 应有 1 条、D 应有 4 条，值均为 1。记录 `vllm_exporter_payload_bytes`，确认 `vllm_exporter_families_dropped=0`，核对 AOM 实际入库的标签与指标。
- [ ] sv034 的 P 端在预算 8192 时，1M 上下文所需 KV 缓存为 4.85 GiB，超过固定预算 4.56 GiB。已将 P 预算恢复为 4096，D 保持 512。先验证 1M 容量和启动结果，再评估吞吐。

### sv035 实机验证

- [ ] 按指南验证 1214 权重加载、P 的 1 个引擎和 D 的 4 个引擎就绪、代理流式和非流式推理。记录两端自动分配的 KV 容量、1M 上下文容量检查和 HBM 峰值。
- [ ] 核对 P 端 MegaMoE 和 D 端 DSpark 捕图日志。若 P 端显存不足，先改回 4096 复测。若 D 端捕图失败，单独将 DSpark 的 `enforce_eager` 改回 `true`。
- [ ] 历史四个 D rank 样本共 49 个指标族，合并后 224,487 字节，去掉 HELP 后 219,145 字节。重新测四个 D rank 的响应大小和裁剪数，确认关键指标在 AOM 可见。
- [x] 香港局点已完成 48 组常规场景和 69,500 输入、658 输出、约 85% 缓存命中的五档并发测试，并与 sv034 第二轮对比。
- [ ] 另测池化时检查 MetaService、D 启动顺序和 DRAM 命中。

### Engram 故障留档

新加坡 ModelArts 910B3 环境曾在 D 端 DP8/TP1 初始化 Engram 时出现 `aclrtHostRegisterV2 failed: rc=207001 size=12288533824`。同事反馈改为 DP4/TP2 后启动成功，后来 P 端也改为 TP2。**根因未确认。**

当时采样的是已经启动的 TP2 容器。`/dev/shm` 为 768 GiB 的 tmpfs，挂载参数未见 `huge=advise`，`ShmemHugePages` 和 `ShmemPmdMapped` 均为 0。可请 ModelArts 团队评估在创建测试 Pod 时为该挂载增加 `huge=advise`，保持容量不变做对照。现有数据无法证明缺少该选项导致 TP1 失败。

## 6. 后续维护

部署指南直接放在各版本目录，P、D 分列环境变量和可复制的启动命令，版本差异集中在末节。修改默认参数时同步核对模板、代理、探针、采集和指南。官方文档有歧义且会影响部署结果时，先确认再调整。公开仓库不写客户桶名、实际连接信息或凭据。
