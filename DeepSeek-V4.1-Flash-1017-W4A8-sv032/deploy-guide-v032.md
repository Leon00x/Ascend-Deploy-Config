# ModelArts 部署指南（v0.32.0rc / Model Runner V2）

本指南用于在 ModelArts 上部署 DeepSeek V4.1 Flash 1017 W4A8 的 1P1D 服务。本地新版脚本位于 `scriptsv032/`。P、D 各用一台 8 NPU 实例，均使用 Model Runner V2。引擎参数采用官方 A2 W4A8 示例，挂载、业务入口和指标采集按本指南配置。[vLLM Ascend A2 1P1D 示例](https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd)

## 0. 部署架构

### 脚本一览

推理请求从 ModelArts 进入 P 端代理，依次触发 P 端预填充和 D 端解码，生成结果由 P 端代理返回。下表先按这条请求路径列出相关脚本，再列出容器启动、健康检查和指标采集脚本。

| 环节 | 脚本 | 运行位置 | 作用 |
| --- | --- | --- | --- |
| 推理入口与响应返回 | `load_balance_proxy_server_example.py` | P | 在 `8000` 接收请求，先调用 P 引擎，再携带 KV 传输参数调用一个 D rank，最后将生成结果返回给客户端。 |
| 预填充 | `run_dp_template_p.sh` | P | 启动监听 `8001–8002` 的 2 个预填充引擎。被选中的 P rank 处理请求，并向 D rank 直传 KV Cache。 |
| 解码 | `run_dp_template_d.sh` | D | 启动监听 `8002–8009` 的 8 个解码引擎。被选中的 D rank 生成结果并返回给 P 代理。 |
| 容器启动 | `entrypoint.sh` | P、D | 读取节点角色，后台启动本机 DP 启动器和指标进程。P 在全部后端就绪后启动代理，D 等待本机启动器退出。 |
| 节点地址解析 | `get_ip.py` | P、D | 从 ModelArts 注入的 Rank Table 解析 P、D 节点 IP，供入口脚本配置引擎和代理。 |
| 引擎进程管理 | `launch_online_dp.py` | P、D | 每个 DP rank 分配 `TP × PCP` 张 NPU 和一个 HTTP 端口，执行对应的模板，监控并回收引擎进程。 |
| 平台探针 | `check.sh` | P、D | 并行检查本容器各引擎的 `/health`。P 端就绪探针还检查代理的 `/healthcheck`。 |
| 指标采集 | `metrics_exporter.py` | P、D | 监听 `9100/metrics`，按需抓取并汇聚本容器各引擎的指标。页面配置见第 4 节。 |

### 推理请求与 KV Cache

```text
客户端
  |
  +-- POST /v1/chat/completions --> ModelArts 推理入口
      |
      +--> P 容器 :8000（load_balance_proxy_server_example.py）
           |
           +-- [1] 预填充请求 --> 选中的 P rank :8001–8002（DP2/TP1/PCP4）
           |       代理 <-- KV 传输参数 <-- 选中的 P rank
           |
           +-- [2] 携带 KV 传输参数，调用一个 D rank :8002–8009（DP8/TP1）

[3] P 引擎 -- KV Cache 直传（MooncakeHybridConnector）--> 选中的 D 引擎
    KV 基础端口：P 30000，D 30100
[4] D 引擎 -- 生成结果 --> P 代理 :8000 --> ModelArts --> 客户端
```

推理代理只在 P 容器运行，负责转发 HTTP 请求、KV 传输参数和生成结果。P、D 引擎通过 `MooncakeHybridConnector` 直接传输 KV Cache。

每个引擎的 HTTP 端口等于本角色的起始端口加本机 rank 编号。P、D 使用各自的容器 IP，因此都可以监听 `8002`。两端各自使用 `29500` 作为默认 DP RPC 端口。

### 启动脚本与进程

```text
P 容器（NODE_ROLE=prefill）
/sfs/scripts/entrypoint.sh
  +-- get_ip.py：解析 P、D IP
  +-- launch_online_dp.py
  |   +-- run_dp_template_p.sh（执行 2 次）--> vllm serve :8001–8002
  +-- 等 P :8001–8002 和 D :8002–8009 的 /health 全部返回 200
      +-- load_balance_proxy_server_example.py :8000

D 容器（NODE_ROLE=decode）
/sfs/scripts/entrypoint.sh
  +-- get_ip.py：解析 P、D IP
  +-- launch_online_dp.py
      +-- run_dp_template_d.sh（执行 8 次）--> vllm serve :8002–8009
```

`entrypoint.sh` 默认启动镜像内置的 `/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py`。如需使用 SFS 上的代理副本，在 P 容器将 `PROXY_SCRIPT` 设为该文件的容器内路径。

## 1. 环境准备

### 镜像

两个单元使用同一个支持 Model Runner V2 和该模型的 vLLM Ascend A2 镜像。官方 A2 示例镜像标签为 `v0.32.0rc1`，可在能访问 Quay 的机器上拉取。[vLLM Ascend v0.32.0rc · Docker 镜像安装](https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#41-docker)

```bash
docker pull quay.io/ascend/vllm-ascend:v0.32.0rc1
```

将镜像推送到 ModelArts 可访问的 SWR 仓库，在 P、D 单元选择同一个镜像地址和标签。使用自定义镜像时，确认支持表中的 V2、PCP 和 SWA 参数。部署前确认镜像包含 `bash`、`curl`、`vllm` 以及 P 侧使用的代理脚本。启用指标采集时，确认 Python 能导入 `httpx` 和 `prometheus_client`。

### Engram 共享内存

P、D 都通过 `cpu_offload=true` 将 Engram 表放在主机内存，并启用 `dp_shared_memory=true` 供本机 DP rank 共享。社区 A2 示例要求宿主机 IPC（Docker 的 `--ipc=host`）或容器内至少 **320 GiB 的 `/dev/shm`**。在 ModelArts 上确认两端实例实际具备这项条件，可在容器内运行 `df -h /dev/shm` 查看挂载容量。Engram 共享内存与 Memcache KV Cache Pool 的 HugePages 分别配置。 [社区 0.32 A2 参数说明](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment)

### 权重下载

在能够访问 ModelScope 并写入 SFS 的准备机上，下载 `Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8`。下面将权重直接下载到挂载的 SFS，运行前将 `<SFS 挂载路径>` 替换为准备机上的实际挂载路径。[ModelScope · DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8)

```bash
python -m pip install modelscope
SFS_ROOT='<SFS 挂载路径>'
modelscope download --model Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8 \
  --local_dir "$SFS_ROOT/deepseek-v4.1-flash-1017-w4a8/model/weight"
```

下载完成后，确认 `model/weight/` 下直接包含 `config.json` 和权重分片。若先下载到本地，将模型目录的内容完整同步到该路径。两个容器共用这一份权重。

### 文件挂载

用本地 `scriptsv032/` 中的脚本替换 SFS 上 `/deepseek-v4.1-flash-1017-w4a8/scripts/` 里的对应文件。容器通过现有的 `/sfs/scripts/` 路径读取新版脚本。

| 适用节点 | ModelArts 页面 · 文件系统 | ModelArts 页面 · 文件系统目录 | ModelArts 页面 · 容器挂载路径 |
| --- | --- | --- | --- |
| P、D | 选择存放脚本和权重的同一个 SFS 文件系统 | `/deepseek-v4.1-flash-1017-w4a8` | `/sfs` |

每个容器配置上表的一条 SFS 挂载。脚本与模型都从 `/sfs` 下读取，确保容器用户有读取权限。若已配置 `SCRIPTS_DIR`，将其设为 `/sfs/scripts`。

| 内容 | SFS 内路径 | 容器内路径 |
| --- | --- | --- |
| 启动入口 | `/deepseek-v4.1-flash-1017-w4a8/scripts/entrypoint.sh` | `/sfs/scripts/entrypoint.sh` |
| 健康检查 | `/deepseek-v4.1-flash-1017-w4a8/scripts/check.sh` | `/sfs/scripts/check.sh` |
| 配套脚本 `get_ip.py`、`launch_online_dp.py`、`run_dp_template_p.sh`、`run_dp_template_d.sh`、`metrics_exporter.py` | `/deepseek-v4.1-flash-1017-w4a8/scripts/` | `/sfs/scripts/` |
| 模型权重 | `/deepseek-v4.1-flash-1017-w4a8/model/weight/` | `/sfs/model/weight/` |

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

从旧版切换时，P、D 两个单元的并行度环境变量都要更新为表中的值，也可删除旧值并使用脚本默认值。

### 关键参数

以下为 `scriptsv032/run_dp_template_p.sh` 和入口脚本的默认配置。

| 参数 | 值 | 作用 |
| --- | --- | --- |
| 并行度与引擎端口 | `DP2/TP1/PCP4`，`8001–8002` | 2 个预填充 rank 各使用 4 张 NPU，设备分别为 `0–3` 和 `4–7`。 |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | 使用 Model Runner V2。 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `36000` 秒 | vLLM 引擎初始化超时。 |
| `--max-model-len` | `1048576` | 输入和输出的总 token 上限。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | `4096` / `16` | 每个 DP rank 的批处理和调度上限。 |
| `--quantization` / `--block-size` | `ascend` / `128` | 加载昇腾 W4A8 量化权重，配置 KV Cache 分块大小。 |
| `--gpu-memory-utilization` | `0.97` | 设备显存利用率预算。 |
| `HCCL_BUFFSIZE` / `HCCL_CONNECT_TIMEOUT` | `1024` / `1200` 秒 | 设置通信缓冲区和建链超时。 |
| `--enforce-eager` / `--swa-bounded-replay` / `--enable-prefix-caching` | 均开启 | 以 eager 模式预填充，使用 SWA bounded replay 和本地前缀缓存。 |
| `--speculative-config` | `dspark`，`num_speculative_tokens=5` | 启用 DSpark。 |
| Engram CPU 卸载 | `cpu_offload=true`、`dp_shared_memory=true` | 将 Engram 表卸载到主机内存，供同机 DP rank 共享。 |
| `--additional-config` | `enable_fused_mc2=1`、`enable_flashcomm1=false`、`enable_shared_expert_dp=true` | 设置专家通信。SWA bounded replay 要求关闭 FlashComm1。 |
| `--kv-transfer-config` | `MooncakeHybridConnector`、`kv_producer`、基础端口 `30000`、`engine_id=0` | 生成 KV Cache 并供 D 端获取。 |

### 业务入口配置

在 ModelArts 在线推理服务的部署页面，进入「部署管理配置」，按下表填写。业务流量应转发到 P 推理单元的代理，D 推理单元由代理在容器间调用。 [ModelArts 部署配置说明](https://support.huaweicloud.com/bestpractice-modelarts/modelarts_10_3121.html)

| 页面字段 | 填写值 |
| --- | --- |
| 容器协议 | `HTTP` |
| 容器端口 | `8000`（P 端代理的默认监听端口） |
| 更多配置 > 部署超时时间 | `120` 分钟 |

若在 P 容器设置了 `PROXY_PORT`，页面的「容器端口」填写相同的值。P 引擎用 `8001–8002`，D 引擎用 `8002–8009`，监控端口在第 4 节配置。部署超时覆盖资源调度、镜像拉取和模型冷启动。P 端后端探活的等待时间由 `HEALTH_CHECK_TIMEOUT_S` 单独控制。[ModelArts 部署管理配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 会话亲和

P 代理启动时启用 `--enable-prefill-affinity`。当可用后端列表稳定时，同一会话会被路由到同一 P rank，提高前缀缓存的复用机会。D 端继续按负载选择 rank。

客户端可以在每轮请求中发送相同的 `X-Session-Id`，并确认 ModelArts 将该请求头透传到代理。代理优先使用这个头，其次使用请求体的 `user`，再尝试根据模型名、首条用户消息及其之前的系统和开发者指令推导会话键。若使用自定义镜像或代理副本，请确认代理的 `--help` 中有 `--enable-prefill-affinity`。[v0.32.0rc1 代理源码](https://github.com/vllm-project/vllm-ascend/blob/v0.32.0rc1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L220)

### 启动命令

    bash /sfs/scripts/entrypoint.sh

P 端等待 P `8001–8002` 和 D `8002–8009` 上全部 10 个引擎的 `/health` 返回 HTTP `200`，然后启动 `8000` 代理。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | 健康检查命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- |
| 启动 | `bash /sfs/scripts/check.sh startup` | 本容器 `8001–8002` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scripts/check.sh readiness` | 两个引擎的 `/health` 和本机代理的 `/healthcheck` 均返回 HTTP `200` | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scripts/check.sh liveness` | 本容器 `8001–8002` 的 `/health` 均返回 HTTP `200` | 20 秒 / 30 秒 / 5 秒 / 5 次 |

代理检查使用 `PROXY_PORT`，默认访问 `http://127.0.0.1:8000/healthcheck`。入口在全部 P、D 引擎就绪后才启动代理，P 的就绪探针会等到代理实际返回 HTTP `200`。运行期间，D 端各引擎的健康状态由 D 端探针检查。P 就绪后，通过 ModelArts 服务入口验证跨节点推理链路。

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

P、D 节点的五项并行度取值保持一致。D 引擎的 PCP 由入口脚本设为 `1`。两端的启动脚本和探针都从各自单元的容器环境读取 `NODE_ROLE`。修改引擎端口时，同步更新两端配置。

### 关键参数

以下为 `scriptsv032/run_dp_template_d.sh` 和入口脚本的默认配置。

| 参数 | 值 | 作用 |
| --- | --- | --- |
| 并行度与引擎端口 | `DP8/TP1/PCP1`，`8002–8009` | 8 个解码 rank 各使用 1 张 NPU。 |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | 使用 Model Runner V2。 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `36000` 秒 | vLLM 引擎初始化超时，包含图准备。 |
| `--max-model-len` | `1048576` | 输入和输出的总 token 上限。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | `512` / `72` | 每个 DP rank 的批处理和调度上限。 |
| `--quantization` / `--block-size` | `ascend` / `128` | 加载昇腾 W4A8 量化权重，配置 KV Cache 分块大小。 |
| `--gpu-memory-utilization` / `--kv-cache-memory-bytes` | `0.97` / `4600000000` | 显式固定每设备的 KV Cache 预算为约 `4.28 GiB`。 |
| `HCCL_BUFFSIZE` / `HCCL_CONNECT_TIMEOUT` | `1800` / `1200` 秒 | 设置通信缓冲区和建链超时。 |
| `--async-scheduling` / `--compilation-config` | 异步调度，`cudagraph_mode=FULL_DECODE_ONLY` | 对解码路径启用图执行。 |
| `--speculative-config` | `dspark`，`num_speculative_tokens=5`、`enforce_eager=true` | DSpark 草稿模型使用 eager 模式。 |
| `--no-enable-prefix-caching` / `--no-swa-bounded-replay` | 均开启 | D 端关闭本地前缀缓存和 SWA bounded replay。 |
| Engram CPU 卸载 | `cpu_offload=true`、`dp_shared_memory=true` | 将 Engram 表卸载到主机内存，供同机 DP rank 共享。 |
| `--additional-config` | `enable_flashcomm1=false`、`multistream_overlap_shared_expert=true`、`recompute_scheduler_enable=true` | 设置专家通信和解码重计算调度。 |
| `--kv-transfer-config` | `MooncakeHybridConnector`、`kv_consumer`、基础端口 `30100`、`engine_id=1` | 接收本次请求的预填充 KV Cache。 |

两端连接器配置中的 P 布局为 `dp_size=2`、`tp_size=1`，D 布局为 `dp_size=8`、`tp_size=1`。P 侧的 `PCP4` 单独由 `--prefill-context-parallel-size` 传入引擎。

### 启动命令

    bash /sfs/scripts/entrypoint.sh

D 节点的入口脚本在后台启动 DP 启动器，由启动器拉起 8 个解码引擎。入口脚本等待启动器退出。引擎异常退出时，启动器停止同容器内的关联引擎进程，入口脚本传递启动器的退出状态。

在 ModelArts 容器日志中确认两端 Rank Table 解析成功，P 端 2 个、D 端 8 个引擎启动，并显示使用 Model Runner V2。引擎和代理日志由容器标准输出和标准错误采集。Rank Table 解析默认等待 120 秒，P 入口等待后端健康默认 3600 秒，可分别通过 `RANK_TABLE_TIMEOUT_S` 和 `HEALTH_CHECK_TIMEOUT_S` 调整。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | 健康检查命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- |
| 启动 | `bash /sfs/scripts/check.sh startup` | 本容器 `8002–8009` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scripts/check.sh readiness` | 同上 | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scripts/check.sh liveness` | 同上 | 20 秒 / 30 秒 / 5 秒 / 5 次 |

P、D 两端的启动、就绪和存活探针均填写 30 秒延时。就绪和存活探针在启动探针通过后才执行。按 ModelArts 的参数规则，检查周期大于延时时会忽略延时，因此启动探针的 60 秒周期下，30 秒延时可能被忽略。 [ModelArts 健康检查参数说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0095.html)

P、D 的探针通过 `127.0.0.1` 并行检查本容器的各个端点。每个 HTTP 请求最多 1 秒，任一端点失败就返回非零，由 ModelArts 重试。若页面可配置探针执行超时，可填 5 秒。启动探针的累计容忍时间应覆盖 Rank Table 等待、权重加载和引擎初始化。

探针脚本随 SFS 挂载到 `/sfs/scripts/`。ModelArts 实际执行这六条探针命令的结果待实机验证。

## 4. 可观测

### ModelArts 页面配置

在 ModelArts 推理服务的部署页面开启「自定义监控采集指标」，在「采集端口」字段填写 **`9100`**。平台通过 HTTP 分别抓取 P、D 容器的 `/metrics`。[ModelArts 监控采集配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 采集链路与验证

P、D 的 `entrypoint.sh` 各自在后台启动本机 DP 启动器后，随即后台启动 `metrics_exporter.py`。汇聚脚本使用镜像内的 `httpx` 和 `prometheus_client`，收到采集请求时才抓取本容器的引擎指标。

```text
ModelArts HTTP :9100/metrics
  +-- P 容器 metrics_exporter.py --> 并发抓取本机 :8001–8002 的 /metrics
  +-- D 容器 metrics_exporter.py --> 并发抓取本机 :8002–8009 的 /metrics
```

响应保留各引擎的原始指标值，并附加 `node_role` 和 `dp_rank`。在 AOM 查询 `vllm_engine_scrape_up`，默认应看到 `prefill` 的 2 条时序和 `decode` 的 8 条时序，正常时值均为 `1`。模型加载期间或单个引擎抓取失败时，对应时序为 `0`，其余可抓取的引擎继续上报。指标进程独立运行，服务退出时由入口脚本统一回收。

每次 `/metrics` 响应的正文最多为 **32,000 字节（32 KB）**。超过上限时，汇聚脚本将同一轮抓取结果按完整的指标组分片，并在后续请求中依次返回。每片都可以独立解析，并包含各引擎的 `vllm_engine_scrape_up`。响应头 `X-Metrics-Part` 显示当前分片与总片数。轮完一遍后，下次请求重新抓取引擎指标。手动请求该地址也会推进分片。

两端可用 `METRICS_PORT` 覆盖默认值，页面端口随之调整。自定义端口需避开推理、DP RPC 和 KV 传输使用的端口。设为 `0` 可禁用指标汇聚。

### 参考资料

- [华为云 ModelArts 最佳实践 · 从 vLLM-Ascend 开源社区获取模型部署在 ModelArts 推理平台](https://support.huaweicloud.com/bestpractice-modelarts/modelarts_10_3121.html)
- 镜像、W4A8 权重和 1P1D 部署示例见 [vLLM Ascend v0.32.0rc · DeepSeek-V4.1-Flash 模型教程](https://docs.vllm.ai/projects/ascend/zh-cn/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)。
- [部署验收与遗留问题](deploy-issues.md#scriptsv032)。

## 注意点

P 端的 `scriptsv032/run_dp_template_p.sh` 已开启以下两个参数。更新部署脚本后，需要重新启动 P 实例才能生效。

- `--enable-log-requests` 开启请求详情日志。在 ModelArts 的 P 容器日志中按请求 ID 排查请求是否到达。INFO 级别记录请求 ID 和参数，DEBUG 级别可能记录输入文本和 token ID。生产环境建议使用 INFO。这个开关不会逐条记录缓存命中数。
- `--enable-prompt-tokens-details` 让 P 在内部响应中返回 `usage.prompt_tokens_details.cached_tokens`。支持转发该字段的 P/D 代理会把 P 的命中数写入客户端响应。单条请求的前缀缓存命中率为 `cached_tokens / usage.prompt_tokens × 100%`。现有镜像中的代理在 P 缺少该字段时会填 `0`，排查时应先确认 P 已加载新参数。

部署后用同一份较长的输入连续发两次非流式请求，比较两次响应的 `usage`。多 P rank 部署要确认两次命中同一个 P rank，才能验证本地前缀复用。对未收到 `usage` 的超时请求，只能从已有的逐请求命中记录确认。AOM 的汇总指标无法反推该请求的命中率。
