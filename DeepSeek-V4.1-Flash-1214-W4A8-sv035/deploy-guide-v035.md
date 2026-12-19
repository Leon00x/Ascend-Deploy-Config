# ModelArts 部署指南（v0.35.0rc / Model Runner V2）

在 ModelArts 上部署 DeepSeek V4.1 Flash 1214 W4A8，使用两台各 8 张 NPU 的 Atlas A2 实例，分别运行预填充（P）和解码（D）。配置基于 [vLLM Ascend A2 1P1D 示例](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment)。

## 0. 部署架构

| 节点 | 并行配置 | 引擎端口 | 每个 rank 每轮 token 预算 | 每个 rank 最大序列数 |
| --- | --- | --- | --- | --- |
| P | DP2 / TP1 / PCP4 / PP1 | `7100–7101` | `4096` | `16` |
| D | DP8 / TP1 / PP1 | `7100–7107` | `512` | `72` |

ModelArts 将请求转发到 P 端代理 `2999`。代理先调用 P 引擎，再选择一个 D 引擎解码并返回结果。P、D 引擎通过 `MooncakeConnectorV2` 直传 KV Cache。

### 启动顺序

1. P、D 分别执行 `entrypoint.sh`，由 `get_ip.py` 从 Rank Table 解析两端 IP。
2. 默认 P、D 并行加载模型。启用池化后，P 先启动 MetaService。D 确认 P 的 `5000`、`6000` 端口均可连接后即开始加载，无需等待 P 引擎就绪。
3. 启动引擎时，`launch_online_dp.py` 按 rank 调用 `run_dp_template_p.sh` 或 `run_dp_template_d.sh`，模板直接执行 `vllm serve`。
4. P 确认全部 10 个引擎的 `/health` 返回 HTTP 200 后，启动代理 `load_balance_proxy_server_example.py`。

## 1. 环境准备

### 镜像

按 [0.35rc 官方 A2 教程](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#41-docker-image-installation) 拉取镜像并同步到 ModelArts 可访问的 SWR 仓库。**该教程当前指定的镜像版本是 `v0.34.0rc1`**，目录名 sv035 表示采用 0.35rc 教程和代理。

```bash
docker pull quay.io/ascend/vllm-ascend:v0.34.0rc1
```

P、D 使用同一份镜像。两端执行 `npu-smi info` 和 `python3 -m pip show vllm vllm-ascend mooncake-transfer-engine-npu`，核对 8 张 NPU 及组件版本。该镜像搭配 1214 权重和 0.35rc 代理仍待 ModelArts 实机验证。切换流量前，按第 5 节确认权重加载成功、10 个引擎就绪，且经代理的流式和非流式请求均成功。

按官方 A2 说明，两端使用宿主机 IPC 或提供至少 320 GiB 的 `/dev/shm`。在容器内用 `df -h /dev/shm` 核对容量。

### 网络

确认 ModelArts 注入的 Rank Table 中有两个不同的节点 IP，P、D 内网互通。P 需能访问 D 的 `7100–7107`。两端分别预留 DP RPC 端口 `12321`，并放通 [Mooncake](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/features/pd_disaggregation_mooncake_multi_node.html) 的基础端口（P `30000`、D `30100`）及派生端口。

P、D 使用不同的节点 IP，起始端口可以相同。默认无需填写以下变量。改端口时，在 ModelArts 环境变量中设置，并同步更新网络放通规则。

| 环境变量 | 默认值 | 设置位置 |
| --- | --- | --- |
| `PREFILL_PORT` / `DECODE_PORT` | 均为 `7100` | P、D 两端填写同一套起始端口，探针和采集脚本自动跟随 |
| `DP_RPC_PORT` | `12321` | P、D 各自的 DP 通信端口 |
| `PROXY_PORT` | `2999` | P 端，另需修改 ModelArts 业务入口的容器端口 |
| `METRICS_PORT` | `9100` | 两端，另需修改 ModelArts 自定义指标采集端口 |

### Memcache 池化（可选）

默认关闭。如需启用，在第 2、3 节将 P、D 的 `ENABLE_MEMCACHE_POOL` 都设为 `1`。

- **依赖**　P、D 镜像均需安装 `memfabric-hybrid` 和 `memcache-hybrid`（发布分支使用 1.3.1），并支持 RDMA。
- **资源**　每个 worker 默认使用 25 GB DRAM，每台预留约 200 GB。D 需能访问 P 的 MetaService 端口 `5000` 和 `6000`。
- **启动参数**　池化时保留脚本生成的 `--kv-transfer-config` 和 D 端的 `--no-async-scheduling`。手动覆盖可能导致池化失效或 D 端卡住。
- **验收**　查看 P 日志中的 `Memcache MetaService ready` 和 D 日志中的 `Starting pooled decode engines`。在 P 的 `:8000/metrics` 查看 `memcache_get_hits_dram_total`。若代理改用 `8000`，请在 P 端将 `MEMCACHE_METRICS_PORT` 改为其他空闲端口（如 `18000`）。仅命中 P 本地缓存时该计数不会增加。[社区验收说明](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5334-startup-and-verification)

### 权重下载

在准备机上下载 [W4A8 权重](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8)。使用 SFS 时，将 `MODEL_ROOT` 设为 SFS 挂载路径。使用 OBS 时，设为本地下载目录，下载后将权重上传至 OBS。

```bash
python -m pip install modelscope
MODEL_ROOT='<准备机上的实际路径>'
modelscope download --model Eco-Tech/DeepSeek-V4.1-Flash-1214-w4a8 \
  --local_dir "$MODEL_ROOT/deepseek-v4.1-flash-1214-w4a8/model/weight"
```

下载完成后，确认 `model/weight/` 下直接包含 `config.json` 和权重分片。

### 文件挂载

P、D 两端选择同一种挂载方式，使用同一份权重和配套脚本。在 ModelArts 的 P、D 两个单元中都要设置 `MODEL_PATH`，填写容器内直接包含 `config.json` 的权重目录。未设置或值为空时，启动脚本会报错退出。第 2、3 节的启动命令和三类健康检查按挂载方式选用。

#### OBS 挂载

将脚本和权重分别上传到两个 OBS 目录。P、D 各配置以下两条挂载。

| OBS 源目录 | 镜像目标目录 | 容器内检查路径 |
| --- | --- | --- |
| `scriptsv035/`，包含该目录下的全部文件 | `/code/` | `/code/entrypoint.sh`、`/code/check.sh` |
| `model/weight/`，直接包含配置和权重分片 | `/weight/` | `/weight/config.json` |

选择直接包含上述文件的源目录，避免多套一层子目录。两端均填 `MODEL_PATH=/weight/`。

#### SFS 挂载

将完整的 `scriptsv035/` 目录放在 `/deepseek-v4.1-flash-1214-w4a8/` 下，与 `model/` 同级。两端将该 SFS 目录挂载到 `/sfs`，确认能读取 `/sfs/scriptsv035/entrypoint.sh`、`/sfs/scriptsv035/check.sh` 和 `/sfs/model/weight/config.json`。两端均填 `MODEL_PATH=/sfs/model/weight`。

升级前备份两端的脚本、镜像地址、环境变量、启动命令和探针命令。清除指向旧目录的 `SCRIPTS_DIR`、`PROXY_SCRIPT`，入口脚本会自动从自身所在目录加载其他脚本。

## 2. P 节点配置

在 ModelArts 页面选择「多角色分离」。P 单元的单元副本数和单副本资源实例数均填 `1`，每实例分配 8 张 NPU，保留平台注入的 `GLOBAL_RANK_TABLE_FILE_PATH`。[ModelArts 多机 PD 分离配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 环境变量

| 变量名 | 值 |
| --- | --- |
| `PREFILL_DP_SIZE` | `2` |
| `PREFILL_TP_SIZE` | `1` |
| `PREFILL_PCP_SIZE` | `4` |
| `DECODE_DP_SIZE` | `8` |
| `DECODE_TP_SIZE` | `1` |
| `NODE_ROLE` | `prefill` |
| `MODEL_PATH` | **必填**。OBS 挂载填 `/weight/`，SFS 挂载填 `/sfs/model/weight`。 |
| `ENABLE_PREFILL_AFFINITY` | 可选，默认 `0`。仅 P 端设置，填 `1` 开启会话亲和。 |
| `ENABLE_MEMCACHE_POOL` | `0`（默认，关闭池化）。启用时 P、D 两个单元都填 `1`。 |

### 启动命令

按挂载方式选一条，整行粘贴到 ModelArts P 单元的「启动命令」栏。

**SFS 挂载**

```bash
bash /sfs/scriptsv035/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4900000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
```

**OBS 挂载**

```bash
bash /code/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4900000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
```

P、D 的 vLLM 参数可直接追加到启动命令，未指定的沿用模板默认值。JSON 参数请传完整对象。TP、DP、PCP 在环境变量中设置，PP 固定为 1。Rank、DP 通信地址和端口由脚本分配。

示例已用 `--kv-cache-memory-bytes` 固定 KV 缓存大小，单独调整 `--gpu-memory-utilization` 不会改变该值。

### 业务入口配置

在 ModelArts 的[部署管理配置](https://support.huaweicloud.com/bestpractice-modelarts/modelarts_10_3121.html)中，将业务入口指向 P 单元的代理。

| 页面字段 | 填写值 |
| --- | --- |
| 容器协议 | `HTTP` |
| 容器端口 | `2999` |
| 更多配置 > 部署超时时间 | `120` 分钟 |

P 端脚本默认等待后端就绪 3600 秒（`HEALTH_CHECK_TIMEOUT_S`），与平台部署超时分别设置。

### 负载均衡（Load Balancing）

P 端代理（`2999`）将请求交给本机两个 P 引擎之一（`7100–7101`）进行预填充，再按负载从 8 个 D 引擎（`7100–7107`）中选择一个解码。

#### 会话亲和

默认按负载分配给两个 P 引擎。开启 `ENABLE_PREFILL_AFFINITY=1` 后，代理将同一会话路由到固定的可用 P 引擎。请保持同一会话的 `X-Session-Id` 不变，并确认 ModelArts 透传该请求头。D 端仍按负载分配。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | SFS 探针命令 | OBS 探针命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv035/check.sh startup` | `bash /code/check.sh startup` | 本容器 `7100–7101` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv035/check.sh readiness` | `bash /code/check.sh readiness` | P 引擎的 `/health` 和本机代理的 `/healthcheck` 均返回 HTTP `200` | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv035/check.sh liveness` | `bash /code/check.sh liveness` | 本容器 `7100–7101` 的 `/health` 均返回 HTTP `200` | 20 秒 / 30 秒 / 5 秒 / 5 次 |

## 3. D 节点配置

在同一个 ModelArts 服务中添加 D 单元。单元副本数和单副本资源实例数均填 `1`，每实例分配 8 张 NPU，保留平台注入的 `GLOBAL_RANK_TABLE_FILE_PATH`。

### 环境变量

| 变量名 | 值 |
| --- | --- |
| `PREFILL_DP_SIZE` | `2` |
| `PREFILL_TP_SIZE` | `1` |
| `PREFILL_PCP_SIZE` | `4` |
| `DECODE_DP_SIZE` | `8` |
| `DECODE_TP_SIZE` | `1` |
| `NODE_ROLE` | `decode` |
| `MODEL_PATH` | **必填**。OBS 挂载填 `/weight/`，SFS 挂载填 `/sfs/model/weight`。 |
| `ENABLE_MEMCACHE_POOL` | `0`（默认，关闭池化）。启用时 P、D 两个单元都填 `1`。 |

### 启动命令

按挂载方式选一条，整行粘贴到 ModelArts D 单元的「启动命令」栏。

**SFS 挂载**

```bash
bash /sfs/scriptsv035/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 512 --max-num-seqs 72 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4600000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}'
```

**OBS 挂载**

```bash
bash /code/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 512 --max-num-seqs 72 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4600000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}'
```

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | SFS 探针命令 | OBS 探针命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv035/check.sh startup` | `bash /code/check.sh startup` | 本容器 `7100–7107` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv035/check.sh readiness` | `bash /code/check.sh readiness` | 同上 | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv035/check.sh liveness` | `bash /code/check.sh liveness` | 同上 | 20 秒 / 30 秒 / 5 秒 / 5 次 |

启动探针的重试时间应覆盖权重加载和引擎初始化。[ModelArts 健康检查参数说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0095.html)

## 4. 指标采集与聚合

在 ModelArts 开启「自定义监控采集指标」，P、D 两端的采集端口均填 `9100`。[ModelArts 监控采集配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

- **采集**　每次 ModelArts 请求 `9100/metrics` 时，`metrics_exporter.py` 实时抓取本机 vLLM 的 `/metrics`。P 端并发抓取 `7100–7101`，D 端并发抓取 `7100–7107`。
- **聚合**　将各引擎的 `vllm:` 指标合并到一次响应中，前缀改为 `vllm_`，过滤 `_created`。保留原始标签和直方图桶，增加 `node_role`、`dp_rank` 标签，各 rank 的值不求和。
- **大小限制**　`METRICS_MAX_BYTES` 默认 `240000` 字节。超限时先去掉 `HELP` 文本，仍超限则按整组移除指标。若平台限额为 32 KB，设为 `32000`。

## 5. 部署验收与回退

### 推理验证

新服务就绪后，在 **P 容器**执行以下命令，确认响应包含 `choices` 和 `usage`。

```bash
curl -fsS --noproxy '*' http://127.0.0.1:2999/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Request-Id: check-001' -H 'X-Session-Id: check-session' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":false}'
```

切换流量前，再从 ModelArts 服务入口调用同一接口，确认能收到生成结果。长上下文业务按实际输入长度压测，输入和输出合计不超过 `1048576` token。

### 缓存与日志

在 P 容器日志或 LTS 搜索 `event=prefill_cache` 和 `request_id=check-001`，确认请求已到达代理。验证本地缓存命中时，连续两次发送相同的长前缀，每次更换 `X-Request-Id`，并核对两次日志的 `prefill_endpoint` 是否相同。以下为长请求日志示例。

```text
event=prefill_cache request_id=check-003 prefill_endpoint=192.0.2.1:7100 prompt_tokens=4096 cached_tokens=3072
```

`cached_tokens=0` 表示 P 返回零命中，`missing` 表示 P 未返回有效命中数，此时代理在已有的 `usage` 中回填 `0`。非流式请求查看 `usage.prompt_tokens_details.cached_tokens`，流式请求加 `"stream_options":{"include_usage":true}` 后查看末尾的 `usage` 帧。

### 指标验证

在 **P、D 容器**各执行一次以下命令。确认 `vllm_engine_scrape_up` 在 P 有 2 条、D 有 8 条，值均为 `1`。`vllm_exporter_families_dropped` 为 `0` 表示未因超限丢弃指标组。

```bash
curl -fsS --noproxy '*' http://127.0.0.1:9100/metrics | grep -E '^vllm_(engine_scrape_up|exporter_payload_bytes|exporter_families_dropped)\{'
```

### 回退

若保留了旧服务，将流量切回旧服务。原地升级时，同时恢复 P、D 的旧镜像、权重挂载路径、脚本目录、环境变量、启动命令和健康检查命令，重新部署并验证推理。

## 6. sv035 部署说明

- **启动参数**　沿用官方 A2 1P1D 的并行度和 token 预算。脚本只拦截由部署管理的并行度、Rank、DP 通信地址和端口参数，其余透传给 vLLM。
- **权重加载**　若权重加载较慢导致 CPU 通信组超时，可在 P、D 启动命令中追加 `--cpu-distributed-timeout-seconds` 和秒数，取值应覆盖最长加载时间。Gloo 默认超时为 1800 秒，另需核对探针和平台超时。[vLLM 0.34 参数说明](https://docs.vllm.ai/en/v0.34.0/cli/serve/#-cpu-distributed-timeout-seconds)
- **ModelArts**　旧版使用 TP1 时曾在 Engram 加载阶段报 `aclrtHostRegisterV2 rc=207001`。本版按社区 TP1 配置验证，遇到同类问题先保留日志，再评估 TP2。
- **KV 池化**　默认关闭。启用时 P 启动 MetaService，使用官方纯 DRAM 配置。教程省略 D 的异步调度开关，脚本显式传 `--no-async-scheduling` 避免自动开启。
- **代理与监控**　P 额外开启 `--enable-log-requests` 和 `--enable-prompt-tokens-details`。使用 [0.35rc 代理](https://github.com/vllm-project/vllm-ascend/blob/33b9d64d6de92cfddbadf891655dd5954d2cff11/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)，默认 4 个 worker。保留按请求 ID 的缓存日志和按 rank 的实时指标采集。
