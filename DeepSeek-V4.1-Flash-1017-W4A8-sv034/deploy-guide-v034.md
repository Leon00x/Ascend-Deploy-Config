# ModelArts 部署指南（v0.34.0rc / Model Runner V2）

本指南用于在 ModelArts 上部署 DeepSeek V4.1 Flash 1017 W4A8 的 1P1D 服务。本地新版脚本位于 `scriptsv034/`。P、D 各用一台 8 NPU 实例，均使用 Model Runner V2。本方案在官方 A2 W4A8 示例基础上调整了并行度和每轮 token 预算。P 默认使用 DP1/TP2/PCP4，D 默认使用 DP4/TP2。每个 DP rank 的 token 预算分别为 8192 和 1024。[vLLM Ascend A2 1P1D 示例](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment)

## 0. 部署架构

### 脚本一览

推理请求从 ModelArts 进入 P 端代理，依次触发 P 端预填充和 D 端解码，生成结果由 P 端代理返回。下表先按这条请求路径列出相关脚本，再列出容器启动、健康检查和指标采集脚本。

| 环节 | 脚本 | 运行位置 | 作用 |
| --- | --- | --- | --- |
| 推理入口与响应返回 | `load_balance_proxy_server_example.py` | P | 在 `8000` 接收请求，先调用 P 引擎，再携带 KV 传输参数调用一个 D rank，最后将生成结果返回给客户端。 |
| 预填充 | `run_dp_template_p.sh` | P | 启动 1 个预填充引擎，监听 `8001`，向选中的 D rank 直传 KV Cache。 |
| 解码 | `run_dp_template_d.sh` | D | 启动监听 `8002–8005` 的 4 个解码引擎。被选中的 D rank 生成结果并返回给 P 代理。 |
| 容器启动 | `entrypoint.sh` | P、D | 读取节点角色，启动本机 DP 启动器和指标进程。启用池化时由 P 启动并监控 MetaService，D 等 MetaService 和 P 引擎就绪。P 在全部后端就绪后启动代理。 |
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
           +-- [1] 预填充请求 --> P 引擎 :8001（DP1/TP2/PCP4）
           |       代理 <-- KV 传输参数 <-- P 引擎
           |
           +-- [2] 携带 KV 传输参数，调用一个 D rank :8002–8005（DP4/TP2）

[3] P 引擎 -- KV Cache 直传（MooncakeConnectorV2）--> 选中的 D 引擎
    KV 基础端口：P 30000，D 30100
[4] D 引擎 -- 生成结果 --> P 代理 :8000 --> ModelArts --> 客户端
```

推理代理只在 P 容器运行，负责转发 HTTP 请求、KV 传输参数和生成结果。P、D 引擎通过 `MooncakeConnectorV2` 以批量 pull 模式直接传输 KV Cache。P 使用本地前缀缓存。默认采用无池化 1P1D，也可按第 1 节启用 Memcache 池化，让 P、D 引擎通过 `AscendStoreConnector` 访问共享 KV Cache。

每个引擎的 HTTP 端口等于本角色的起始端口加本机 DP rank 编号。DP 大于 1 时使用 DP RPC 端口，默认值为 `29500`。默认拓扑下只有 D 端使用该端口。

### 启动脚本与进程

```text
P 容器（NODE_ROLE=prefill）
/sfs/scriptsv034/entrypoint.sh
  +-- get_ip.py：解析 P、D IP
  +-- [启用池化时] 启动 MetaService，等 5000、6000、18000 就绪
  +-- launch_online_dp.py
  |   +-- run_dp_template_p.sh（执行 1 次）--> vllm serve :8001
  +-- 等 P :8001 和 D :8002–8005 的 /health 全部返回 200
      +-- load_balance_proxy_server_example.py :8000

D 容器（NODE_ROLE=decode）
/sfs/scriptsv034/entrypoint.sh
  +-- get_ip.py：解析 P、D IP
  +-- [启用池化时] 等 P 的 MetaService 和 P 引擎就绪
  +-- launch_online_dp.py
      +-- run_dp_template_d.sh（执行 4 次）--> vllm serve :8002–8005
```

`entrypoint.sh` 默认启动同目录下的 `load_balance_proxy_server_example.py`，基于社区 `v0.34.0rc1`，加入 P 端缓存日志，并移植了[上游 PR #14036 的非流式响应修复](https://github.com/vllm-project/vllm-ascend/pull/14036)。`prefill_cache_log.py` 与代理放在同一目录。若从旧环境继承了 `PROXY_SCRIPT`，清除该设置或指向 `/sfs/scriptsv034/load_balance_proxy_server_example.py`，更新挂载的代理脚本后重启 P 实例，使修复生效。

## 1. 环境准备

### 镜像

两个单元使用同一个支持 Model Runner V2 和该模型的 vLLM Ascend A2 镜像。官方 A2 示例镜像标签为 `v0.34.0rc1`，可在能访问 Quay 的机器上拉取。[vLLM Ascend v0.34.0rc · Docker 镜像安装](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#41-docker-image-installation)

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

### Engram 共享内存与网络

P、D 都使用主机内存保存 Engram 表，并在本机共享对应的 TP 分片。社区 A2 示例要求宿主机 IPC（Docker 的 `--ipc=host`）或容器内至少 **320 GiB 的 `/dev/shm`**。在 ModelArts 中向资源池管理员确认两端实例的 IPC、共享内存和主机内存预算，可在容器内用 `df -h /dev/shm` 查看挂载容量。这个条件用于 Engram，同无池化 1P1D 一起验收。 [社区 A2 1P1D 说明](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment)

确认 Rank Table 中的 P、D IP 走同一服务网络。脚本根据到对端的路由选择网卡，平台有多个可用网卡时可用 `NET_INTERFACE` 指定。确保引擎端口、DP RPC 和 Mooncake 基础端口及其派生端口可达。 [0.34 Mooncake 多机传输说明](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/features/pd_disaggregation_mooncake_multi_node.html)

### 启用 Memcache KV Cache 池化

在 P、D 两个单元的镜像中预装与运行时兼容的 `memfabric-hybrid` 和 `memcache-hybrid`。0.34 的 Memcache 后端指南要求两者均至少为 `1.3.0`。在两个单元同时设置 `ENABLE_MEMCACHE_POOL=1`，使用原启动命令。默认值 `0` 运行无池化部署。 [Memcache 后端依赖](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/user_guide/feature_guide/kv_cache_pool_ascend_store.html#scenario-2-memcache-backend)

池化使用 A2 的 `device_rdma` 和 DRAM。按官方示例，`MEMCACHE_DRAM_GB_PER_WORKER` 默认 `25`，每台机器 8 个 worker，需为池单独预算约 200 GiB 主机内存。启用前确认两台机器有足够的 DRAM 同时容纳 Memcache、Engram、模型加载和系统开销，并确认容器能使用 RDMA。可以按两个实例的实际内存预算调整该变量。 [A2 池化内存配置](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5331-prepare-memcache)

P 容器从 Rank Table 取得的 `PREFILL_IP` 上运行一个 MetaService。D 容器须能访问 `PREFILL_IP:5000` 和 `PREFILL_IP:6000`。MetaService 指标位于 `http://<PREFILL_IP>:18000/metrics`。两端会在容器临时目录生成 `mmc-local.conf`，各 worker 通过继承的 `MMC_LOCAL_CONFIG_PATH` 读取。入口脚本会记录 `Starting Memcache MetaService`、`Memcache MetaService ready`，以及端口冲突、进程退出或就绪超时的错误信息。

验证池化时，用长 prompt 填充缓存，然后重复同一前缀并更换后缀，从 P 引擎的 `/metrics` 查看 `vllm:external_prefix_cache_hits_total`，同时从 MetaService 查看 `memcache_get_hits_dram_total`。P 本地缓存也可能满足该请求。若要单独验证外部池，在专门的验证部署里暂时关闭 P 的本地前缀缓存，测试完成后恢复。 [A2 池化启动与验收](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#5334-startup-and-verification)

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

将本地 `scriptsv034/` 上传到 SFS 上同名的独立目录。P、D 的启动命令和探针都要指向 `/sfs/scriptsv034/`。切换前保留原服务的镜像地址、启动命令和探针命令，用于回退。

| 适用节点 | ModelArts 页面 · 文件系统 | ModelArts 页面 · 文件系统目录 | ModelArts 页面 · 容器挂载路径 |
| --- | --- | --- | --- |
| P、D | 选择存放脚本和权重的同一个 SFS 文件系统 | `/deepseek-v4.1-flash-1017-w4a8` | `/sfs` |

每个容器配置上表的一条 SFS 挂载。脚本与模型都从 `/sfs` 下读取，确保容器用户有读取权限。若已配置 `SCRIPTS_DIR`，将其设为 `/sfs/scriptsv034`。

| 内容 | SFS 内路径 | 容器内路径 |
| --- | --- | --- |
| 启动入口 | `/deepseek-v4.1-flash-1017-w4a8/scriptsv034/entrypoint.sh` | `/sfs/scriptsv034/entrypoint.sh` |
| 健康检查 | `/deepseek-v4.1-flash-1017-w4a8/scriptsv034/check.sh` | `/sfs/scriptsv034/check.sh` |
| 配套脚本（含代理和 `prefill_cache_log.py`） | `/deepseek-v4.1-flash-1017-w4a8/scriptsv034/` | `/sfs/scriptsv034/` |
| 模型权重 | `/deepseek-v4.1-flash-1017-w4a8/model/weight/` | `/sfs/model/weight/` |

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
| `NODE_ROLE` | `prefill` |
| `METRICS_PORT` | `9100`，设为 `0` 关闭采集。 |
| `METRICS_MAX_BYTES` | `240000`，单次响应正文的字节上限。若服务限额为 32 KB，填 `32000`。 |

从旧版切换时，P、D 两个单元的并行度环境变量都要更新为表中的值，也可删除旧值并使用脚本默认值。

### 关键参数

以下为 `scriptsv034/run_dp_template_p.sh` 和入口脚本的默认配置。

| 参数 | 值 | 作用 |
| --- | --- | --- |
| 并行度与引擎端口 | `DP1/TP2/PCP4`，`8001` | 1 个预填充引擎使用全部 8 张 NPU（`0–7`）。 |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | 使用 Model Runner V2。 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `36000` 秒 | vLLM 引擎初始化超时。 |
| `--max-model-len` | `1048576` | 输入和输出的总 token 上限。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | `8192` / `16` | 每个 DP rank 的批处理和调度上限。 |
| `--quantization` / `--block-size` | `ascend` / `128` | 加载昇腾 W4A8 量化权重，配置 KV Cache 分块大小。 |
| `--gpu-memory-utilization` / `--kv-cache-memory-bytes` | `0.97` / `4900000000` | 固定每设备的 KV Cache 预算约为 `4.56 GiB`。 |
| `HCCL_OP_EXPANSION_MODE` | `AIV` | P、D 使用相同的 HCCL 展开模式。 |
| `HCCL_BUFFSIZE` / `HCCL_CONNECT_TIMEOUT` | `1024` / `1200` 秒 | 设置通信缓冲区和建链超时。 |
| `--enforce-eager` / `--swa-bounded-replay` / `--enable-prefix-caching` | 均开启 | 以 eager 模式预填充，使用 SWA bounded replay 和本地前缀缓存。 |
| `--speculative-config` | `dspark`，`num_speculative_tokens=5` | 启用 DSpark。 |
| Engram CPU 卸载 | `cpu_offload=true`、`dp_shared_memory=true` | 将 Engram 表卸载到主机内存，同机 DP 或 PCP rank 共享对应的 TP 分片。 |
| `--additional-config` | `enable_fused_mc2=2`、`enable_flashcomm1=false`、`enable_shared_expert_dp=true` | 使用 A2 的 CANN MegaMoE。SWA bounded replay 要求关闭 FlashComm1。 |
| `--kv-transfer-config` | `MooncakeConnectorV2`、`kv_producer`、基础端口 `30000`、`pull_transfer_mode=batch` | 生成 KV Cache 并供 D 端获取。启用池化时由 `MultiConnector` 组合 `MooncakeConnectorV2` 和 `AscendStoreConnector`。 |

KV Cache 预算以每张卡的字节数计。固定预算后，`--gpu-memory-utilization` 仍参与其他显存预算。[社区 A2 1P1D 示例](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html#52-1p1d-pd-disaggregated-deployment) 在 1M 上下文下验证的 P 端预算为每个 DP rank 4096 token。本方案将预算提高到 8192，可能增加激活和工作区显存占用。上线前请在 TP2 下验证长请求的显存峰值和吞吐。

### 业务入口配置

在 ModelArts 在线推理服务的部署页面，进入「部署管理配置」，按下表填写。业务流量应转发到 P 推理单元的代理，D 推理单元由代理在容器间调用。 [ModelArts 部署配置说明](https://support.huaweicloud.com/bestpractice-modelarts/modelarts_10_3121.html)

| 页面字段 | 填写值 |
| --- | --- |
| 容器协议 | `HTTP` |
| 容器端口 | `8000`（P 端代理的默认监听端口） |
| 更多配置 > 部署超时时间 | `120` 分钟 |

若在 P 容器设置了 `PROXY_PORT`，页面的「容器端口」填写相同的值。P 引擎用 `8001`，D 引擎用 `8002–8005`，监控端口在第 4 节配置。部署超时覆盖资源调度、镜像拉取和模型冷启动。P 端后端探活的等待时间由 `HEALTH_CHECK_TIMEOUT_S` 单独控制。[ModelArts 部署管理配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 会话亲和

P 代理启动时启用 `--enable-prefill-affinity`。当可用后端列表稳定时，同一会话会被路由到同一 P rank，提高前缀缓存的复用机会。D 端继续按负载选择 rank。

客户端可以在每轮请求中发送相同的 `X-Session-Id`，并确认 ModelArts 将该请求头透传到代理。代理优先使用这个头，其次使用请求体的 `user`，再尝试根据模型名、首条用户消息及其之前的系统和开发者指令推导会话键。若使用自定义镜像或代理副本，请确认代理的 `--help` 中有 `--enable-prefill-affinity`。[v0.34.0rc1 代理源码](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py#L330)

### 启动命令

    bash /sfs/scriptsv034/entrypoint.sh

P 端等待 P `8001` 和 D `8002–8005` 上全部 5 个引擎的 `/health` 返回 HTTP `200`，然后启动 `8000` 代理。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | 健康检查命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv034/check.sh startup` | 本容器 `8001` 的 `/health` 返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv034/check.sh readiness` | P 引擎的 `/health` 和本机代理的 `/healthcheck` 均返回 HTTP `200` | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv034/check.sh liveness` | 本容器 `8001` 的 `/health` 返回 HTTP `200` | 20 秒 / 30 秒 / 5 秒 / 5 次 |

代理检查使用 `PROXY_PORT`，默认访问 `http://127.0.0.1:8000/healthcheck`。入口在全部 P、D 引擎就绪后才启动代理，P 的就绪探针会等到代理实际返回 HTTP `200`。运行期间，D 端各引擎的健康状态由 D 端探针检查。P 就绪后，通过 ModelArts 服务入口验证跨节点推理链路。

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
| `NODE_ROLE` | `decode` |
| `METRICS_PORT` | `9100`，设为 `0` 关闭采集。 |
| `METRICS_MAX_BYTES` | `240000`，单次响应正文的字节上限。若服务限额为 32 KB，填 `32000`。 |

P、D 节点的五项并行度取值保持一致。D 引擎的 PCP 由入口脚本设为 `1`。两端的启动脚本和探针都从各自单元的容器环境读取 `NODE_ROLE`。修改引擎端口时，同步更新两端配置。

### 关键参数

以下为 `scriptsv034/run_dp_template_d.sh` 和入口脚本的默认配置。

| 参数 | 值 | 作用 |
| --- | --- | --- |
| 并行度与引擎端口 | `DP4/TP2/PCP1`，`8002–8005` | 4 个解码引擎各使用 2 张 NPU，设备依次为 `0–1`、`2–3`、`4–5`、`6–7`。 |
| `VLLM_USE_V2_MODEL_RUNNER` | `1` | 使用 Model Runner V2。 |
| `VLLM_ENGINE_READY_TIMEOUT_S` | `36000` 秒 | vLLM 引擎初始化超时，包含图准备。 |
| `--max-model-len` | `1048576` | 输入和输出的总 token 上限。 |
| `--max-num-batched-tokens` / `--max-num-seqs` | `1024` / `72` | 每个 DP rank 的批处理和调度上限。 |
| `--quantization` / `--block-size` | `ascend` / `128` | 加载昇腾 W4A8 量化权重，配置 KV Cache 分块大小。 |
| `--gpu-memory-utilization` / `--kv-cache-memory-bytes` | `0.97` / `4600000000` | 显式固定每设备的 KV Cache 预算为约 `4.28 GiB`。 |
| `HCCL_OP_EXPANSION_MODE` | `AIV` | P、D 使用相同的 HCCL 展开模式。 |
| `HCCL_BUFFSIZE` / `HCCL_CONNECT_TIMEOUT` | `1800` / `1200` 秒 | 设置通信缓冲区和建链超时。 |
| `--async-scheduling` / `--compilation-config` | 无池化时启用异步调度，`cudagraph_mode=FULL_DECODE_ONLY` | 对解码路径启用图执行。池化时使用 `--no-async-scheduling`，避免 A2 的 Memcache `MultiConnector` 在解码时卡住。 |
| `--speculative-config` | `dspark`，`num_speculative_tokens=5`、`enforce_eager=true` | DSpark 草稿模型使用 eager 模式。 |
| `--no-enable-prefix-caching` / `--no-swa-bounded-replay` | 均开启 | D 端关闭本地前缀缓存和 SWA bounded replay。 |
| Engram CPU 卸载 | `cpu_offload=true`、`dp_shared_memory=true` | 将 Engram 表卸载到主机内存，同机 DP 或 PCP rank 共享对应的 TP 分片。 |
| `--additional-config` | `enable_flashcomm1=false`、`multistream_overlap_shared_expert=true`、`recompute_scheduler_enable=true` | 设置专家通信和解码重计算调度。 |
| `--kv-transfer-config` | `MooncakeConnectorV2`、`kv_consumer`、基础端口 `30100`、`pull_transfer_mode=batch` | 接收本次请求的预填充 KV Cache。启用池化时由 `MultiConnector` 加入 `AscendStoreConnector`，配置 `save_decode_cache=true`。 |

P、D 的 DP、TP、PCP 由各自引擎启动参数传入。按 0.34 A2 示例，连接器配置使用角色、基础端口和批量 pull 模式。两端一起切换镜像和脚本，使用同一版本的连接器。

D 端显式使用 `AIV`，避免默认 `AI_CPU` 路径可能导致的 DP AllGather 卡住。社区在默认逐请求 pull 下观察到空闲 DP rank 的图回放可能出现 `507001`，因此两端使用批量 pull。

### 启动命令

    bash /sfs/scriptsv034/entrypoint.sh

D 节点的入口脚本在后台启动 DP 启动器，由启动器拉起 4 个解码引擎。入口脚本等待启动器退出。引擎异常退出时，启动器停止同容器内的关联引擎进程，入口脚本传递启动器的退出状态。

在 ModelArts 容器日志中确认两端 Rank Table 解析成功，P 端 1 个、D 端 4 个引擎启动，并显示使用 Model Runner V2。引擎和代理日志由容器标准输出和标准错误采集。Rank Table 解析默认等待 120 秒，P 入口等待后端健康默认 3600 秒，可分别通过 `RANK_TABLE_TIMEOUT_S` 和 `HEALTH_CHECK_TIMEOUT_S` 调整。

### 健康检查

在「单元配置 > 健康检查」中，三类探针均选择「执行命令检查」。

| 探针 | 健康检查命令 | 通过条件 | 推荐配置（周期 / 延时 / 超时 / 最大失败次数） |
| --- | --- | --- | --- |
| 启动 | `bash /sfs/scriptsv034/check.sh startup` | 本容器 `8002–8005` 的 `/health` 均返回 HTTP `200` | 60 秒 / 30 秒 / 5 秒 / 75 次 |
| 就绪 | `bash /sfs/scriptsv034/check.sh readiness` | 同上 | 10 秒 / 30 秒 / 5 秒 / 3 次 |
| 存活 | `bash /sfs/scriptsv034/check.sh liveness` | 同上 | 20 秒 / 30 秒 / 5 秒 / 5 次 |

P、D 两端的启动、就绪和存活探针均填写 30 秒延时。就绪和存活探针在启动探针通过后才执行。按 ModelArts 的参数规则，检查周期大于延时时会忽略延时，因此启动探针的 60 秒周期下，30 秒延时可能被忽略。 [ModelArts 健康检查参数说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0095.html)

P、D 的探针通过 `127.0.0.1` 并行检查本容器的各个端点。每个 HTTP 请求最多 1 秒，任一端点失败就返回非零，由 ModelArts 重试。若页面可配置探针执行超时，可填 5 秒。启动探针的累计容忍时间应覆盖 Rank Table 等待、权重加载和引擎初始化。

探针脚本随 SFS 挂载到 `/sfs/scriptsv034/`。ModelArts 实际执行这六条探针命令的结果待实机验证。

## 4. 可观测

### ModelArts 页面配置

在 ModelArts 推理服务的部署页面开启「自定义监控采集指标」，在「采集端口」字段填写 **`9100`**。平台通过 HTTP 分别抓取 P、D 容器的 `/metrics`。[ModelArts 监控采集配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

### 采集链路与验证

P、D 的 `entrypoint.sh` 各自在后台启动本机 DP 启动器后，随即后台启动 `metrics_exporter.py`。汇聚脚本使用镜像内的 `httpx` 和 `prometheus_client`，收到采集请求时才抓取本容器的引擎指标。

```text
ModelArts HTTP :9100/metrics
  +-- P 容器 metrics_exporter.py --> 抓取本机 :8001 的 /metrics
  +-- D 容器 metrics_exporter.py --> 并发抓取本机 :8002–8005 的 /metrics
```

端口范围按本机起始端口和 DP 数量计算。上图是默认配置。每次请求都并发抓取本机各引擎，返回本轮数据。单个引擎抓取失败时，对应的 `vllm_engine_scrape_up` 为 `0`，其他引擎照常返回。指标进程由入口脚本统一回收。

脚本收集 `vllm:` 前缀下除 `_created` 外的业务指标，前缀转为 `vllm_`。各 Rank 的原始样本、直方图桶以及 `engine`、`model_name`、`position` 等原有标签均保留，另加 `node_role`、`dp_rank`。同一指标的 HELP 和 TYPE 各保留一份。需要查看总吞吐量时，在 AOM 中先对各条 Counter 计算速率再求和，例如 `sum(rate(vllm_generation_tokens_total{node_role="decode"}[5m]))`。同一实例接入多个服务时，查询需加服务过滤条件。

[ModelArts 国际站多机 PD 分离文档](https://support.huaweicloud.com/intl/en-us/inference-modelarts/inference2.0-modelarts-0086.html)列出的采集周期为 30 秒，单次响应上限为 240 KB。部署前按实际服务限额设置两端的 `METRICS_MAX_BYTES`，端口保持与页面配置一致。指标进程直接读取容器环境变量，命令行 `--max-bytes` 优先。

单次响应超限时先省去业务指标的 HELP 文本。仍超限时按整组移除指标，先移除普通直方图，再移除核心时延直方图，最后处理其他指标。同一优先级先移除较大的组，保留的指标包含所有采集成功的 Rank 和完整桶。脚本记录 `Metrics overflow` 和移除的组名，下一次请求重新抓取。DP8 或标签较长的配置可能超限，需实际验证。

### 不占用 9100 端口的单次检查

在容器内使用新版脚本加 `--check`，可在切换前将脚本单独放在 `/tmp/metrics_exporter.py`。以下命令适用于 D 端 DP4。D 端 DP8 将 `--dp-size` 改为 `8`，P 端默认用 `--role prefill --start-port 8001 --dp-size 1`。

```bash
python3 /tmp/metrics_exporter.py --check --role decode --start-port 8002 --dp-size 4 --max-bytes 240000
```

`engines_up` 应等于配置的 DP 数，`families` 是抓到的业务指标组数，`full_bytes` 为完整正文大小，`payload_bytes` 为限制后的实际正文大小。检查时出现引擎失败或 `families_dropped` 大于零，命令退出码为 1。此命令只验证本机输出，不能验证 AOM 接收限额。上线后同时检查 AOM 的 `vllm_engine_scrape_up`、`vllm_exporter_payload_bytes` 和 `vllm_exporter_families_dropped`。

### 参考资料

- [华为云 ModelArts 最佳实践 · 从 vLLM-Ascend 开源社区获取模型部署在 ModelArts 推理平台](https://support.huaweicloud.com/bestpractice-modelarts/modelarts_10_3121.html)
- 镜像、W4A8 权重和 1P1D 部署示例见 [vLLM Ascend v0.34.0rc · DeepSeek-V4.1-Flash 模型教程](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)。

## 5. 升级验收与回退

先在独立的 0.34 服务验证，再切换业务流量。在同一个服务内，P、D 使用配套镜像和脚本。

| 验收项 | 检查方式 |
| --- | --- |
| 冷启动和探针 | 确认两端满足 Engram 共享内存要求，并分别看到 1 个 P 和 4 个 D 引擎就绪。P 代理应在全部后端通过 `/health` 后就绪。 |
| P→D 链路 | 从 ModelArts 入口调用 `POST /v1/chat/completions`，指定 `model=dsv41`。确认生成结果、P/D 两端日志和 KV 传输状态。 |
| 长上下文 | 用 16K、128K 和接近 1M 的输入验证。输入 token 数加输出预算须在 `1048576` 以内。观察 TTFT、TPOT、P/D 显存和 D 端图回放。 |
| 缓存回传 | 对同一会话重复同一长前缀，用请求 ID 核对 P 端 `prefill_cache` 日志。分别将非流式 JSON 和流式末尾 `usage` 帧的 `cached_tokens` 与对应请求日志核对。流式请求加 `"stream_options":{"include_usage":true}`。 |
| 指标 | 在有流量时确认响应未超限、`vllm_exporter_families_dropped` 为 0，各 Rank 的 `vllm_engine_scrape_up` 均为 1，时序数与各端 DP 数一致。 |

需要回退时，将 P、D 一起改回已记录的 0.32 SWR 镜像和启动、探针路径，并核对 `SCRIPTS_DIR` 与 `PROXY_SCRIPT` 的覆盖值。

### 请求与缓存排查

P 端代理在第一次预填充响应返回后、调用 D 之前，按请求记一条 INFO 纯文本日志。可在 ModelArts 容器日志或 LTS 搜索 `event=prefill_cache` 和 `request_id=<请求 ID>`。客户端可通过 `X-Request-Id` 传自己的 ID，前提是平台将该头透传给代理。

```text
event=prefill_cache request_id=req-123 prefill_endpoint=192.0.2.1:8001 prompt_tokens=4096 cached_tokens=3072
```

`cached_tokens=0` 表示 P 返回了零命中，`cached_tokens=missing` 表示 P 原始响应缺少有效的命中数。后台线程将日志写到容器 stderr。每个代理进程的队列最多保留 4096 条，满时丢弃新增日志，恢复后用 `event=prefill_cache_log_dropped` 报告丢弃条数。

P 端的 `scriptsv034/run_dp_template_p.sh` 已开启以下两个参数。更新部署脚本后，需要重新启动 P 实例才能生效。

- `--enable-log-requests` 开启请求详情日志。在 ModelArts 的 P 容器日志中按请求 ID 排查请求是否到达。INFO 级别记录请求 ID 和参数，DEBUG 级别可能记录输入文本和 token ID。生产环境建议使用 INFO。这个开关不会逐条记录缓存命中数。
- `--enable-prompt-tokens-details` 让 P 在内部响应中返回 `usage.prompt_tokens_details.cached_tokens`。单条请求的前缀缓存命中率可用日志里的 `cached_tokens / prompt_tokens × 100%` 计算。

在 `/v1/chat/completions` 或 `/v1/completions` 上用同一份较长输入连续请求两次。每次使用不同的 `X-Request-Id`，确认请求落在同一 P rank。非流式请求检查完整 JSON 中的 `usage.prompt_tokens_details.cached_tokens`，流式请求启用 `stream_options.include_usage` 后检查末尾的 `usage` 帧。两者都取首次预填充的命中数，D 返回的其他 Token 统计保持不变。P 缺少缓存字段时，代理在已有的 `usage` 中回填 `0`，日志仍显示 `missing`。若 D 的非流式响应为空、JSON 被截断或只有统计信息，代理返回 HTTP 502 和 `decode_backend_incomplete`。
