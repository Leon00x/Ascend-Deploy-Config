# GLM-5.3-Flash W8A8 · ModelArts A2 四机 PD 分离部署

使用 4 台 Atlas A2，每台 8 张 64 GB NPU。两台做 Prefill，两台做 Decode，对外模型名为 `glm-5.3-flash`。镜像和引擎参数参考官方 GLM 模型教程的 A2 安装示例和 §5.3 四机部署。P0 同时运行业务代理。P0 的内部 DP 调度负责在两台 Prefill 之间选 rank。 [官方 A2 部署示例](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/docs/source/tutorials/models/GLM5.3-Flash.md#glm53-flash-5-3-a2)

## 1. OBS 挂载

四台容器使用同一份权重和代码。在部署页面的「模型配置」挂载公共权重，并在三个单元各自的「文件存储挂载」中挂载同一份代码。把下表中的 `<OBS_BUCKET>` 替换为本次部署选用的 OBS 桶名。

| ModelArts 页面项 | OBS 地址 | 容器挂载路径 |
| --- | --- | --- |
| 模型配置 → 模型来源「自定义模型」→ 存储类型「对象存储 OBS - 对象桶」 | `obs://<OBS_BUCKET>/models/GLM-5.3-Flash-w8a8/` | `/weight/` |
| 单元配置 → 文件存储挂载 → 文件存储 → 存储类型「对象存储 OBS - 对象桶」 | `obs://<OBS_BUCKET>/code/glm53-a2-pd/` | `/code/` |

权重来源为 `Eco-Tech/GLM-5.3-Flash-w8a8`。将模型目录的内容直接放入权重前缀，使容器能读取 `/weight/config.json`、权重索引和 `/weight/*.safetensors`。把本地 [scripts/](scripts/) 内的文件直接上传到代码前缀，使容器能读取 `/code/start.sh`、`/code/check.sh`、`/code/launch_online_dp.py` 和其余配套文件。入口使用 Bash，OBS 文件可读即可。 [GLM-5.3-Flash W8A8 权重](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8)

控制台如果分开选择桶和目录，两处均选择本次部署使用的桶。权重目录选 `models/GLM-5.3-Flash-w8a8/`，代码目录选 `code/glm53-a2-pd/`。在对应的「挂载路径」分别填 `/weight/`、`/code/`。

## 2. 镜像和宿主机核对

三个推理单元使用官方 GLM 教程 §4 的同一份 A2 镜像。已有同步到 SWR 的 ARM64 镜像时，三个单元直接填写该 SWR 地址。需要为这批 ARM64 节点重新同步镜像时，在构建机上显式指定目标架构，即使构建机本身是 x86。 [官方 GLM 安装示例](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/tutorials/models/GLM5.3-Flash.md#4-installation)

```bash
export IMAGE=quay.io/ascend/vllm-ascend:nightly-releases-v0.32.0rc
docker pull --platform linux/arm64 "$IMAGE"
```

Quay 上当前的 A2 nightly 镜像配置显示上游 vLLM 为 `v0.32.0`，CANN 路径为 `/usr/local/Ascend/cann-9.2.1`。宿主机已查到 Driver `24.1.0.3`、Firmware `7.5.0.5.220` 和 `Compatibility: OK`，这项检查确认了已装驱动与固件的配对。使用该 nightly 镜像时，仍需在目标节点验证 NPU、HCCL 和 KV 传输。 [Quay 镜像标签](https://quay.io/repository/ascend/vllm-ascend?tab=tags)

容器运行后，可通过 ModelArts Cloud Shell 执行[第 8 节的镜像和挂载检查](#8-检查与维护)。

## 3. ModelArts 控制台配置

### 打开部署页面

在控制台进入「模型推理 → 在线推理」，找到目标服务，选择「更多 → 添加部署」，也可以从服务详情的「部署」页签添加。按以下顺序配置。 [ModelArts 多角色部署页面说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

| 页面位置 | 字段 | 填写值 |
| --- | --- | --- |
| 基础信息 | 部署名称 | 例如 `glm53-a2-pd` |
| 资源配置 | 资源池类型 / 资源池 | 选择「专属资源池」及目标 Atlas A2 资源池，准备 4 台 8 卡节点 |
| 资源配置 | 部署副本数 | `1` |
| 模型配置 | 模型来源 / 存储类型 / 存储地址 / 挂载路径 | 按[第 1 节](#1-obs-挂载)添加公共权重，挂载到 `/weight/` |
| 单元配置 | 部署方式 | 「多角色分离」 |

### 添加 P0、P1 和 Decode 单元

按顺序创建三个单元。每个单元内的「环境变量」新增一行，变量名填 `NODE_ROLE`，值按下表填写。

| 单元名称 | 角色 | 单元副本数 | 单副本资源实例数 | `NODE_ROLE` 的值 |
| --- | --- | ---: | ---: | --- |
| `role-0` | P0，Prefill 协调节点和业务代理 | 1 | 1 | `p0` |
| `role-1` | P1，headless Prefill | 1 | 1 | `p1` |
| `role-2` | Decode，脚本分配 D0/D1 | 1 | 2 | `decode` |

在三个单元分别填写以下相同配置。

| 单元内字段 | 填写值 |
| --- | --- |
| 规格类型 / 单元实例规格 | 选择目标资源池中每实例 8 张 64 GB NPU 的 A2 规格 |
| 镜像类型 / 镜像来源 | 使用 SWR 时选「自定义镜像 → 容器镜像服务（SWR）」，三个单元选同一个[第 2 节](#2-镜像和宿主机核对)的 A2 镜像 |
| 文件存储挂载 | 按[第 1 节](#1-obs-挂载)添加代码，挂载到 `/code/` |
| 启动命令 | `/bin/bash /code/start.sh` |
| 健康检查 | 勾选，按[第 6 节](#6-探针和验收)填写三类探针 |

`POD_IP` 和 `GLOBAL_RANK_TABLE_FILE_PATH` 由平台注入。脚本最多等待 Rank Table 完成 `300` 秒，要求组 `0/1/2` 各有 `1/1/2` 个 Pod。Decode 组内 NPU `rank_id` 为 `0–7` 的 Pod 分到 D0，为 `8–15` 的 Pod 分到 D1。若实际 Rank Table 布局不同，可在所有单元填写同一组 `P0_IP`、`P1_IP`、`D0_IP`、`D1_IP` 覆盖映射。Pod IP 变化后同步更新显式映射。 [ModelArts Rank Table 字段](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0080.html)

脚本优先用 `ip -4 route get <对端 Pod IP>` 的 `dev` 选通信网卡。镜像缺少 `ip` 时，脚本用 Python 查询到对端的路由源地址，并通过镜像自带的 `psutil` 找到网卡。也可在单元中设置 `NIC_NAME` 指定网卡。检查 Pod IP、网卡和 NPU RoCE 互通，放通引擎 HTTP、DP RPC、Mooncake 控制及传输端口、HCCL 和 vLLM 协调进程所需的内部端口。表中的 KV 端口为基址，实际连接还会使用 rank 偏移和运行时端口。 [vLLM Ascend 多机互联检查](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html#installation-multi-node-interconnect)

### 配置业务端口、部署超时和指标

| 页面位置 | 字段 | 填写值 |
| --- | --- | --- |
| 部署管理配置 → 端口 | 主端口 / 容器内监听端口 | `8081` |
| 部署管理配置 → 端口 | 主端口协议类型 | `HTTP` |
| 部署管理配置 → 更多配置 | 部署超时时间（分钟） | **`120`** |
| 高级配置 | 自定义监控采集指标 | 开启，指标采集端口填 `9100`，采集路径为 HTTP `/metrics` |

本方案的业务入口是首个单元 `role-0`（P0）的 `8081`。提交前用「预览部署」核对 1 个部署副本下有 3 个单元，资源实例数为 `1 + 1 + 2`。三个单元一起提交部署，首次用服务地址执行[第 6 节](#6-探针和验收)的推理请求并核对 P0 代理日志。 [ModelArts 端口与指标配置](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0086.html)

## 4. Prefill 关键参数

| 配置 | 值 |
| --- | --- |
| 全局并行度 | DP2 / TP1 / PCP8，每台 1 个 DP rank，占本机 8 张卡 |
| P0，rank 0 | HTTP `9081`，`--api-server-count 1` |
| P1，rank 1 | `--headless --data-parallel-start-rank 1`，通过 P0 提供服务 |
| DP RPC | P0 `12321`，P0/P1 使用同一协调地址 |
| Model Runner / 量化 | V2 / `ascend` W8A8 / KV 和 indexer cache INT8 |
| 序列数 / 批处理 token / 最大模型长度 | `64` / `4096` / `1048576` |
| 显存利用率 / FlashComm1 | `0.90` / 开启 |
| MTP | `deepseek_mtp`，3 token，MTP `enforce_eager=true` |
| KV 传输 | `MooncakeConnectorV2`，`kv_producer`，基础端口 `36000` |

## 5. Decode 关键参数

| 配置 | 值 |
| --- | --- |
| 全局并行度 | DP8 / TP2 / PCP1，每台 4 个 DP rank，每个 rank 占 2 张卡 |
| D0 | 全局 rank `0–3`，本机 HTTP `9900–9903` |
| D1 | 全局 rank `4–7`，本机 HTTP `9900–9903` |
| DP RPC | D0 `12325`，D0/D1 使用同一协调地址 |
| Model Runner / 量化 | V2 / `ascend` W8A8 / KV 和 indexer cache INT8 |
| 序列数 / 批处理 token / 最大模型长度 | `40` / `240` / `1048576` |
| 显存利用率 / 图模式 | `0.92` / `FULL_DECODE_ONLY` |
| MTP | `deepseek_mtp`，3 token，MTP `enforce_eager=false` |
| KV 传输 | `MooncakeConnectorV2`，`kv_consumer`，基础端口 `30100` |
| HCCL socket 端口范围 | 每个全局 rank 一段，从 `60000 + rank × 100` 起共 100 个端口 |

两端均启用专家并行、分块预填充、前缀缓存和异步调度。KV 连接器使用 `use_ascend_direct=true`，并在两端声明同一套 P/D 全局拓扑。 [官方 A2 参数](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/docs/source/tutorials/models/GLM5.3-Flash.md#glm53-flash-5-3-a2)

## 6. 探针和验收

在每个单元的「单元配置 → 健康检查」中开启三类探针，「检查方式」均选「执行命令检查」。三个单元使用下表相同的命令和时间设置。 [ModelArts 健康检查字段说明](https://support.huaweicloud.com/inference-modelarts/inference2.0-modelarts-0095.html)

| 探针 | 健康检查命令 | 健康检查周期（秒） | 延时时间（秒） | 超时时间（秒） | 最大失败次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 启动 | `/bin/bash /code/check.sh startup` | 30 | 30 | 5 | 240 |
| 就绪 | `/bin/bash /code/check.sh readiness` | 10 | 30 | 5 | 3 |
| 存活 | `/bin/bash /code/check.sh liveness` | 20 | 30 | 5 | 5 |

启动和就绪探针按节点检查。P0 检查代理、P0 引擎和 8 个 Decode HTTP 端点。P1 检查本机启动器和 P0 Prefill API。D0、D1 各自检查本机 4 个引擎。存活探针检查本机 DP 启动器，工作进程退出时由入口脚本回收进程并退出容器。

P0 入口最多等待后端 `6900` 秒，后端健康后启动 `8081` 代理。vLLM 的内部 DP 启动流程会等待远端引擎完成启动握手。首次实机部署结合 P1 的初始化日志和端到端推理确认 P1 入组。 [vLLM DP 启动握手源码](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/engine/utils.py)

所有节点就绪后在 P0 容器内运行。

```bash
curl --fail --silent --show-error http://127.0.0.1:8081/healthcheck
curl --fail --silent --show-error http://127.0.0.1:8081/v1/models
curl --fail --silent --show-error http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"请用一句话介绍你自己。"}],"max_tokens":128,"temperature":0,"stream":false}'
```

预期代理报告 1 个 Prefill API 和 8 个 Decode 端点，`/v1/models` 返回模型 ID `glm-5.3-flash`，推理请求返回 HTTP 200 及 `choices`。随后用配置好的 ModelArts 服务地址按同样的请求体测试业务路由。

## 7. 指标

四台都监听 HTTP `9100/metrics`。P0 采集本机 `9081` 原样导出的 vLLM rank 标签，D0/D1 分别采集本机 `9900–9903` 并附加全局 `dp_rank`。P1 只报告 exporter 存活，P0 是否通过自身 `/metrics` 导出 P1 的 rank 指标以目标镜像实测为准。引擎响应缺少 vLLM 指标时，对应端点的 `glm_modelarts_engine_scrape_up` 为 `0`。

指标返回 OpenMetrics 文本。脚本把响应限制在 240,000 字节内，优先保留请求、token、延迟及 KV 使用率，超限时按指标族省略并通过 `glm_modelarts_metrics_dropped_families` 报告数量。 [ModelArts 自定义指标限制](https://support.huaweicloud.com/intl/en-us/inference-modelarts/inference2.0-modelarts-0004.html)

```bash
curl --fail --silent --show-error http://127.0.0.1:9100/metrics | grep '^glm_modelarts_'
```

## 8. 检查与维护

### 用 Cloud Shell 定位启动失败

正常启动时，`start.sh` 按顺序检查权重挂载、解析四个 Pod 的地址、启动本机 DP 启动器和指标进程。日志带 UTC 时间和节点名，`DP launcher started` 表示进程已启动。P0 继续检查 1 个 Prefill API 和 8 个 Decode API，等待期间约每 30 秒输出仍未通过的地址和 HTTP 状态。全部通过后启动代理，`PD proxy is ready` 表示本机 `8081/healthcheck` 已返回 HTTP 200。

如果正常启动后容器反复退出，先用 `sleep infinity` 保持容器运行，再进入 Web Shell。ModelArts 控制台的页签名称为「Cloud Shell」。 [ModelArts 容器启动故障排查](https://support.huaweicloud.com/trouble-modelarts/ModelArts%20%E6%95%85%E9%9A%9C%E6%8E%92%E9%99%A4-pdf.pdf#page=156)

1. 在服务详情的「部署」页签选择调试部署，单击「升级」。首次创建调试部署时，从「添加部署」进入同一个配置页。在对应的「单元配置」中，将「启动命令」填为 `sleep infinity`，临时取消勾选「健康检查」。镜像、A2 规格、OBS 挂载和环境变量按正常启动填写。已有业务流量时，使用独立的调试部署。
2. 等状态变为「运行中」，在服务详情页打开「Cloud Shell」，选择对应的容器实例。如果容器仍无法拉起，先在「事件」页签查看镜像拉取、资源调度和 OBS 挂载报错。
3. 执行下方检查命令。需要复现四机启动时，在 P0、P1、D0、D1 四个容器的终端分别执行 `/bin/bash /code/start.sh`，观察各节点的启动日志。四台都拉起后再检查 P0 的健康接口。
4. 排查结束后，把启动命令恢复为 `/bin/bash /code/start.sh`，重新开启[第 6 节](#6-探针和验收)的探针并重新部署。

### 容器内检查

进入 Cloud Shell 后，检查挂载、共享内存、NPU、软件版本及启动依赖。vLLM 与 `python3` 使用同一个 Python 环境。

```bash
ls -l /weight/config.json /code/start.sh /code/check.sh
df -h /dev/shm
npu-smi info
npu-smi info -t board -i 0
printf 'ASCEND_TOOLKIT_HOME=%s\n' "${ASCEND_TOOLKIT_HOME:-unset}"
command -v bash python3 vllm curl
python3 -m pip show vllm vllm-ascend transformers mooncake-transfer-engine-npu
python3 -c 'import httpx, prometheus_client, psutil'
test -r /etc/hccn.conf || echo '无法读取 /etc/hccn.conf'
proxy_script=/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py
test -r "$proxy_script" || echo "无法读取 $proxy_script"
vllm serve --help | grep -E -- 'device-ids|prefill-context-parallel-size|prefix-cache-retention-interval'
```
