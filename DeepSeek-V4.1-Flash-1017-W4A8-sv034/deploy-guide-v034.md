# ModelArts 部署指南（v0.34.0rc / Model Runner V2）

在 ModelArts 上部署 DeepSeek V4.1 Flash 1017 W4A8，使用两台各 8 张 NPU 的 Atlas A2 实例，分别运行预填充（P）和解码（D）。配置基于 [vLLM Ascend A2 1P1D 示例](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment)。

## 0. 部署架构

**sv034 在 ModelArts 上采用 TP2。** 官方 A2 示例使用 P 端 DP2/TP1/PCP4、D 端 DP8/TP1。本方案调整了并行度和端口，部署时按下表配置。调整原因与验证范围见第 6 节。

| 节点 | 并行配置 | 引擎端口 | 每个 rank 每轮 token 预算 | 每个 rank 最大序列数 |
| --- | --- | --- | --- | --- |
| P | DP1 / TP2 / PCP4 | `8001` | `4096` | `16` |
| D | DP4 / TP2 | `8002–8005` | `512` | `72` |

ModelArts 将请求转发到 P 端代理 `8000`。代理先调用 P 引擎，再选择一个 D 引擎解码并返回结果。P、D 引擎通过 `MooncakeConnectorV2` 直传 KV Cache。

### 启动顺序

1. P、D 分别执行 `entrypoint.sh`，由 `get_ip.py` 从 Rank Table 解析两端 IP。
2. 默认 P、D 并行加载模型。启用池化后，P 先启动 MetaService。D 确认 P 的 `5000`、`6000` 端口均可连接后即开始加载，无需等待 P 引擎就绪。
3. 启动引擎时，`launch_online_dp.py` 按 rank 调用 `run_dp_template_p.sh` 或 `run_dp_template_d.sh`，模板直接执行 `vllm serve`。
4. P 确认全部 5 个引擎的 `/health` 返回 HTTP 200 后，启动代理 `load_balance_proxy_server_example.py`。

## 1. 环境准备

### 镜像

在能访问 Quay 的机器上拉取官方 A2 镜像。[vLLM Ascend v0.34.0rc · Docker 镜像安装](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#41-docker-image-installation)

```bash
docker pull quay.io/ascend/vllm-ascend:v0.34.0rc1
```

将镜像推送到 ModelArts 可访问的 SWR 仓库，在 P、D 单元选择同一镜像。

| 组件 | 0.34 A2 验证版本 |
| --- | --- |
| P、D 宿主机 HDK | `26.2.RC1`，由 ModelArts 资源池提供驱动和固件 |
| 镜像内 CANN Toolkit + Ops | `9.3.0_20261128161700` |
| 镜像内 `mooncake-transfer-engine-npu` | `0.3.14.post1` |

使用自定义镜像时，在 P、D 容器里用 `npu-smi info`、`vllm --version` 和 `python3 -m pip show mooncake-transfer-engine-npu` 核对设备和运行时。两端各应能看到 8 张健康 NPU。 [0.34 官方安装指南](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/getting_started/installation.html)

### 网络

确认 ModelArts 注入的 Rank Table 中有两个不同的节点 IP，P、D 内网互通。P 需能访问 D 的 `8002–8005`。预留 D 端 DP RPC 端口 `29500`，并放通 [Mooncake](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/features/pd_disaggregation_mooncake_multi_node.html) 的基础端口（P `30000`、D `30100`）及派生端口。

下表为 sv034 的端口规划。沿用默认值时可省略这些环境变量。改端口时请同步更新网络放通规则，并在下文验收命令中替换相应端口。

| 环境变量 | 默认值 | 在 ModelArts 中设置 |
| --- | --- | --- |
| `PREFILL_PORT` | `8001` | P、D 两端填写相同的 P 引擎起始端口 |
| `DECODE_PORT` | `8002` | P、D 两端填写相同的 D 引擎起始端口。DP4 连用 4 个端口 |
| `PROXY_PORT` | `8000` | P 端设置，同步修改业务入口的容器端口 |
| `DP_RPC_PORT` | `29500` | D 端用于 DP 通信。P 端在 DP 大于 1 时使用 |
| `METRICS_PORT` | `9100` | 两端设置，同步修改自定义监控采集端口 |

探针和指标采集脚本会按环境变量计算引擎端口，P 端就绪探针还会读取 `PROXY_PORT`。

### Memcache 池化（可选）

默认关闭。如需启用，在第 2、3 节将 P、D 的 `ENABLE_MEMCACHE_POOL` 都设为 `1`。

- **依赖**　P、D 镜像均需安装 `memfabric-hybrid` 和 `memcache-hybrid`（均 ≥ 1.3.0），并支持 RDMA。
- **资源**　每个 worker 默认使用 25 GB DRAM，每台预留约 200 GB。D 需能访问 P 的 MetaService 端口 `5000` 和 `6000`。
- **启动参数**　池化时保留脚本生成的 `--kv-transfer-config` 和 D 端的 `--no-async-scheduling`。手动覆盖可能导致池化失效或 D 端卡住。
- **验收**　查看 P 日志中的 `Memcache MetaService ready` 和 D 日志中的 `Starting pooled decode engines`。在 P 的 `:18000/metrics` 查看 `memcache_get_hits_dram_total`。仅命中 P 本地缓存时该计数不会增加。[社区验收说明](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5334-startup-and-verification)

### 权重下载

在准备机上下载 [W4A8 权重](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8)。`MODEL_ROOT` 仅用于准备机。使用 SFS 时，填 SFS 根目录在准备机上的挂载点（例如 `/mnt/sfs`）。使用 OBS 时，填本地下载目录。下方命令会自动追加 `deepseek-v4.1-flash-1017-w4a8/model/weight`，填写时避免重复。

```bash
python -m pip install modelscope
MODEL_ROOT='<准备机上的实际路径>'
modelscope download --model Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8 \
  --local_dir "$MODEL_ROOT/deepseek-v4.1-flash-1017-w4a8/model/weight"
```

下载后，将本版完整的 `scriptsv034/` 复制到 `$MODEL_ROOT/deepseek-v4.1-flash-1017-w4a8/`，与 `model/` 同级。使用 OBS 时，将整理好的 `deepseek-v4.1-flash-1017-w4a8/` 目录连同内容上传到桶中。

### 文件挂载

**SFS 和 OBS 二选一。P、D 两个推理单元分别配置相同的挂载。** 在 ModelArts 中，「源目录」选存储端的目录，「镜像目标目录」填容器内的挂载点。两端都必须设置 `MODEL_PATH`，指向容器内直接包含 `config.json` 的目录。留空会导致启动失败。

| 每个单元的配置 | SFS | OBS |
| --- | --- | --- |
| 挂载条数 | 1 条，脚本和权重共用 | 2 条，脚本和权重分开 |
| 镜像目标目录 | `/sfs` | 脚本 `/code/`，权重 `/weight/` |
| `MODEL_PATH` | `/sfs/model/weight` | `/weight/` |
| 启动脚本 | `/sfs/scriptsv034/entrypoint.sh` | `/code/entrypoint.sh` |
| 三类探针共用脚本 | `/sfs/scriptsv034/check.sh` | `/code/check.sh` |

#### 挂载前的存储目录

以下示例从 SFS 根目录或 OBS 桶根目录开始。若实际存放在其他前缀下，选择源目录时补上该前缀，镜像目标目录保持不变。

```text
deepseek-v4.1-flash-1017-w4a8/    ← SFS 选这一层
├── scriptsv034/                  ← OBS 脚本选这一层
│   ├── entrypoint.sh
│   ├── check.sh
│   └── 其余配套脚本
└── model/
    └── weight/                   ← OBS 权重选这一层
        ├── config.json
        └── *.safetensors
```

#### SFS 挂载（P、D 各 1 条）

| SFS 源目录 | 镜像目标目录 |
| --- | --- |
| `/deepseek-v4.1-flash-1017-w4a8/` | `/sfs` |

挂载后，容器内的 `/sfs` 下应直接看到 `scriptsv034/` 和 `model/`。

```text
/sfs/
├── scriptsv034/
│   ├── entrypoint.sh
│   └── check.sh
└── model/
    └── weight/
        └── config.json
```

如果看到 `/sfs/deepseek-v4.1-flash-1017-w4a8/scriptsv034/`，说明源目录选高了一层。将源目录从 SFS 根目录改为上表中的模型目录。

#### OBS 挂载（P、D 各 2 条）

将 `<bucket>` 替换为实际桶名。分别选择直接包含 `entrypoint.sh` 和 `config.json` 的目录。

| OBS 源目录示例 | 镜像目标目录 |
| --- | --- |
| `obs://<bucket>/deepseek-v4.1-flash-1017-w4a8/scriptsv034/` | `/code/` |
| `obs://<bucket>/deepseek-v4.1-flash-1017-w4a8/model/weight/` | `/weight/` |

挂载后，容器内应能直接访问下列文件。

```text
/
├── code/
│   ├── entrypoint.sh
│   └── check.sh
└── weight/
    └── config.json
```

如果看到 `/code/scriptsv034/entrypoint.sh` 或 `/weight/weight/config.json`，检查上传时是否多套了一层目录，并按上表重新选择对应的源目录。

#### 容器内检查

第 2、3 节的启动命令和三类探针均选用对应挂载方式的示例。进入 P、D 容器后，分别在 Bash 中执行以下命令，核对 `MODEL_PATH` 以及关键文件是否可读。

```bash
(
  case "${MODEL_PATH:-}" in
    /sfs/model/weight|/sfs/model/weight/) scripts=/sfs/scriptsv034 ;;
    /weight|/weight/) scripts=/code ;;
    *) echo "请检查 MODEL_PATH=${MODEL_PATH:-未设置}" >&2; exit 1 ;;
  esac
  for file in "$scripts/entrypoint.sh" "$scripts/check.sh" "${MODEL_PATH%/}/config.json"; do
    [[ -f "$file" && -r "$file" ]] || { echo "文件缺失或不可读 $file" >&2; exit 1; }
    echo "可读 $file"
  done
)
```

#### 升级已有服务

升级前备份两端的脚本、镜像地址、环境变量、启动命令和探针命令。清除指向旧目录的 `SCRIPTS_DIR`、`PROXY_SCRIPT`，入口脚本会自动从自身所在目录加载其他脚本。

更新两端模板后，检查 ModelArts 已保存的 D 端启动命令。若显式传入 `--speculative-config`，请按第 3 节更新完整 JSON，将 `enforce_eager` 设为 `false`，否则旧值会覆盖模板默认值。启动后从 D 端日志核实 DSpark 草稿模型是否成功捕图。

## 2. P 节点配置

在 ModelArts 页面选择「多角色分离」。P 单元的单元副本数和单副本资源实例数均填 `1`，每实例分配 8 张 NPU，保留平台注入的 `GLOBAL_RANK_TABLE_FILE_PATH`。[ModelArts 多机 PD 分离配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 环境变量

| 变量名 | 值 |
| --- | --- |
| `PREFILL_DP_SIZE` | `1` |
| `PREFILL_TP_SIZE` | `2` |
| `PREFILL_PCP_SIZE` | `4` |
| `DECODE_DP_SIZE` | `4` |
| `DECODE_TP_SIZE` | `2` |
| `ACLNN_CACHE_LIMIT` | 可选，默认 `100000`，可通过环境变量覆盖。 |
| `NODE_ROLE` | `prefill` |
| `MODEL_PATH` | **必填**。OBS 挂载填 `/weight/`，SFS 挂载填 `/sfs/model/weight`。 |
| `ENABLE_PREFILL_AFFINITY` | 可选，默认 `0`。仅 P 端设置，填 `1` 开启会话亲和。 |
| `ENABLE_MEMCACHE_POOL` | `0`（默认，关闭池化）。启用时 P、D 两个单元都填 `1`。 |

### 启动命令

按挂载方式选一条，整行粘贴到 ModelArts P 单元的「启动命令」栏。

**SFS 挂载**

```bash
bash /sfs/scriptsv034/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 16 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4900000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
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
| 容器端口 | `8000` |
| 更多配置 > 部署超时时间 | `120` 分钟 |

P 端脚本默认等待后端就绪 3600 秒（`HEALTH_CHECK_TIMEOUT_S`），与平台部署超时分别设置。

### 负载均衡（Load Balancing）

P 端代理（`8000`）将请求交给本机 P 引擎（`8001`）预填充，再按负载从 4 个 D 引擎（`8002–8005`）中选择一个解码。

#### 会话亲和

当前只有 1 个 P 引擎，保持默认即可。开启 `ENABLE_PREFILL_AFFINITY=1` 后，代理将同一会话路由到固定的可用 P 引擎。请保持同一会话的 `X-Session-Id` 不变，并确认 ModelArts 透传该请求头。D 端仍按负载分配。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | SFS 探针命令 | OBS 探针命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv034/check.sh startup` | `bash /code/check.sh startup` | 本容器 `8001` 的 `/health` 返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv034/check.sh readiness` | `bash /code/check.sh readiness` | P 引擎的 `/health` 和本机代理的 `/healthcheck` 均返回 HTTP `200` | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv034/check.sh liveness` | `bash /code/check.sh liveness` | 本容器 `8001` 的 `/health` 返回 HTTP `200` | 20 秒 / 30 秒 / 5 秒 / 5 次 |

## 3. D 节点配置

在同一个 ModelArts 服务中添加 D 单元。单元副本数和单副本资源实例数均填 `1`，每实例分配 8 张 NPU，保留平台注入的 `GLOBAL_RANK_TABLE_FILE_PATH`。

### 环境变量

| 变量名 | 值 |
| --- | --- |
| `PREFILL_DP_SIZE` | `1` |
| `PREFILL_TP_SIZE` | `2` |
| `PREFILL_PCP_SIZE` | `4` |
| `DECODE_DP_SIZE` | `4` |
| `DECODE_TP_SIZE` | `2` |
| `ACLNN_CACHE_LIMIT` | 可选，默认 `100000`，可通过环境变量覆盖。 |
| `NODE_ROLE` | `decode` |
| `MODEL_PATH` | **必填**。OBS 挂载填 `/weight/`，SFS 挂载填 `/sfs/model/weight`。 |
| `ENABLE_MEMCACHE_POOL` | `0`（默认，关闭池化）。启用时 P、D 两个单元都填 `1`。 |

### 启动命令

按挂载方式选一条，整行粘贴到 ModelArts D 单元的「启动命令」栏。

**SFS 挂载**

```bash
bash /sfs/scriptsv034/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 512 --max-num-seqs 72 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4600000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}'
```

**OBS 挂载**

```bash
bash /code/entrypoint.sh --max-model-len 1048576 --max-num-batched-tokens 512 --max-num-seqs 72 --gpu-memory-utilization 0.97 --kv-cache-memory-bytes 4600000000 --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}'
```

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | SFS 探针命令 | OBS 探针命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv034/check.sh startup` | `bash /code/check.sh startup` | 本容器 `8002–8005` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv034/check.sh readiness` | `bash /code/check.sh readiness` | 同上 | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv034/check.sh liveness` | `bash /code/check.sh liveness` | 同上 | 20 秒 / 30 秒 / 5 秒 / 5 次 |

启动探针的重试时间应覆盖权重加载和引擎初始化。[ModelArts 健康检查参数说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0095.html)

## 4. 指标采集与聚合

在 ModelArts 开启「自定义监控采集指标」，P、D 两端的采集端口均填 `9100`。[ModelArts 监控采集配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

- **采集**　每次 ModelArts 请求 `9100/metrics` 时，`metrics_exporter.py` 实时抓取本机 vLLM 的 `/metrics`。P 端抓取 `8001`，D 端并发抓取 `8002–8005`。
- **聚合**　将各引擎的 `vllm:` 指标合并到一次响应中，前缀改为 `vllm_`，过滤 `_created`。保留原始标签和直方图桶，增加 `node_role`、`dp_rank` 标签，各 rank 的值不求和。
- **大小限制**　`METRICS_MAX_BYTES` 默认 `240000` 字节。超限时先去掉 `HELP` 文本，仍超限则按整组移除指标。若平台限额为 32 KB，设为 `32000`。

## 5. 部署验收与回退

### 推理验证

新服务就绪后，在 **P 容器**执行以下命令，确认响应包含 `choices` 和 `usage`。

```bash
curl -fsS --noproxy '*' http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -H 'X-Request-Id: check-001' \
  -d '{"model":"dsv41","messages":[{"role":"user","content":"你好"}],"max_tokens":64,"stream":false}'
```

切换流量前，再从 ModelArts 服务入口调用同一接口，确认能收到生成结果。长上下文业务按实际输入长度压测，输入和输出合计不超过 `1048576` token。

### 缓存与日志

在 P 容器日志或 LTS 搜索 `event=prefill_cache` 和 `request_id=check-001`，确认请求已到达代理。验证缓存命中时，连续两次发送相同的长前缀，每次更换 `X-Request-Id`。以下为长请求日志示例。

```text
event=prefill_cache request_id=check-003 prefill_endpoint=192.0.2.1:8001 prompt_tokens=4096 cached_tokens=3072
```

`cached_tokens=0` 表示 P 返回零命中，`missing` 表示 P 未返回有效命中数，此时代理在已有的 `usage` 中回填 `0`。非流式请求查看 `usage.prompt_tokens_details.cached_tokens`，流式请求加 `"stream_options":{"include_usage":true}` 后查看末尾的 `usage` 帧。

### 指标验证

在 **P、D 容器**各执行一次以下命令。确认 `vllm_engine_scrape_up` 在 P 有 1 条、D 有 4 条，值均为 `1`。`vllm_exporter_families_dropped` 为 `0` 表示未因超限丢弃指标组。

```bash
curl -fsS --noproxy '*' http://127.0.0.1:9100/metrics | grep -E '^vllm_(engine_scrape_up|exporter_payload_bytes|exporter_families_dropped)\{'
```

### 回退

若保留了旧服务，将流量切回旧服务。原地升级时，同时恢复 P、D 的旧镜像、脚本目录、环境变量、启动命令和健康检查命令，重新部署并验证推理。

## 6. sv034 主要改动

当前 ModelArts 环境中，D 端以 TP1 加载 Engram 表时曾出现共享内存注册失败（`aclrtHostRegisterV2 rc=207001`）。现网暂用 TP2 启动，根因仍待确认。

- **Token 预算**　P 每个 rank 采用官方的 `4096`，D 保持 `512`。P 端使用 TP2 时，需实机确认固定 KV 缓存能否支持 1M 上下文。
- **MegaMoE**　P 端模板在 `--additional-config` 中设置 `"enable_fused_mc2": 2`，启用 CANN MegaMoE。官方 A2 示例沿用默认值 `0`。[官方 A2 参数说明](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5225-key-parameter-descriptions)
- **启动参数**　P、D 仅拦截部署脚本管理的并行度、Rank、DP 通信地址和端口参数，其余参数透传给 vLLM。
- **KV 池化**　默认关闭。启用后，MetaService 就绪即可并行加载 P、D，D 默认关闭异步调度。
- **日志与监控**　P 端额外开启 `--enable-log-requests` 和 `--enable-prompt-tokens-details`。代理按请求 ID 记录缓存命中数，并回填到流式和非流式响应。两端按 rank 实时汇聚指标。
