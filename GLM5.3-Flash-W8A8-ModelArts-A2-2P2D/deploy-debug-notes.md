# GLM-5.3-Flash A2 四机调试变更记录

范围为 ModelArts 上的 GLM-5.3-Flash W8A8 四机 P/D 分离部署。P0、P1 组成 Prefill 组，D0、D1 组成 Decode 组。记录截至 2026 年 12 月 5 日本轮调试。

## 1. 镜像缺少 `ip` 时自动识别网卡

- **问题**　P0 已从 Rank Table 正确读出四个 Pod 的 IP，随后在 `start.sh` 调用 `ip -4 route get` 时因 `ip: command not found` 退出。
- **改法**　现场先用 `NIC_NAME=eth0` 指定实际网卡。脚本保留 `ip` 路由查询，并在无法拿到网卡名时调用 `get_ip.py --interface`。Python 根据访问对端时系统选中的本地源 IP，用镜像已有的 `psutil` 匹配网卡。遇到多网卡地址有歧义时，可以显式填 `NIC_NAME`。[GitHub 提交 `f40feac`](https://github.com/Leon00x/glm-5.3-flash-w8a8-modelarts-a2-2p2d/commit/f40feac8f1b72c18b01ed11e01260af6a2cb6b9f)
- **潜在影响**　网卡查询只在启动时执行，对稳态推理吞吐的影响预计可忽略。手工指定时应核对网卡是否能访问对端 Pod。NPU RoCE 链路仍需单独验证。
- **验证**　缺少 `ip` 的 Linux 容器能自动识别 `eth0`，四角色模拟启动通过。ModelArts 现场本轮通过手工指定 `eth0` 继续启动。

## 2. MoE 专家分发从普通 MC2 切到 `ALLGATHER`

- **问题**　D1 的 CANN 日志明确记录 `MoeDistributeDispatchV2` 触发 `507034`，即 Vector Core 执行超时。P0 和 P1 也生成了该算子的 MC2 异常 dump。D1 的 `/dev/shm` 当时有 768G，只使用 336K。EngineCore 的共享内存等待提示反映了 worker 尚未返回。[CANN 错误码](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1345.html)
- **改法**　在 P0、P1、D0、D1 的调试容器内，临时把 `ascend_forward_context.py` 的 A2 通信选择函数中返回 `MC2` 的分支改为 `ALLGATHER`，原文件保存为 `ascend_forward_context.py.before-allgather`。两组继续使用 EP16，MTP 和图配置沿用原值，重跑时使用新编译缓存。A2 EP16 上已有相同算子和错误码的社区记录。该案例为单机双 HCCS 环，本次为跨机部署。[v0.32 A2 通信选择源码](https://github.com/vllm-project/vllm-ascend/blob/releases/v0.32.0rc/vllm_ascend/ascend_forward_context.py#L312-L330) · [社区案例 #20051](https://github.com/vllm-project/vllm-ascend/issues/20051)
- **潜在影响**　P、D 两侧的通信开销及峰值设备内存可能变化。建议对照 TTFT、Prefill 吞吐、Decode 每 token 延迟（TPOT）和显存峰值。四台容器内的补丁在 Pod 重建后需要重新应用。
- **验证**　D0、D1 的 8 个 HTTP 健康接口在这一轮通过。P0、P1 继续启动后在 `capture_end` 报 `507903`，P0 的 `9081` 未就绪。普通 MC2 超时的底层触发条件仍待确认。

## 3. Prefill 主模型临时启用 eager

- **问题**　切换到 `ALLGATHER` 后，P0 和 P1 在同一时段报 `capture_end / 507903`，表示图捕获在结束前已被某个错误判为无效。日志还没有定位触发捕获失效的具体算子或事件。[CANN 错误码](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1345.html)
- **改法**　在 P0、P1 的 Cloud Shell 中，把 `/code` 的脚本复制到各自的 `/tmp/glm-p-eager.*` 目录，给临时 Prefill 模板加顶层 `--enforce-eager`，再重启这两台的推理进程。顶层参数关闭主模型的 `torch.compile` 和图捕获，MTP 配置内原有的 `enforce_eager=true` 则作用于 draft。此时 P 组使用 `ALLGATHER + eager`，D 组继续使用 `ALLGATHER + FULL_DECODE_ONLY`。新日志写到各 P 容器的 `/tmp/glm-p-eager.log`。[vLLM eager 调试说明](https://docs.vllm.ai/en/v0.32.0/design/debug_vllm_compile/)
- **潜在影响**　失去图重放对算子提交开销的优化后，Prefill 的 TTFT 可能升高、吞吐可能下降。量化时应在相同 `ALLGATHER` 配置、输入长度和并发下，对比 P 组的 TTFT P50/P95 和 Prefill 吞吐。
- **验证**　临时模板的参数插入和 Bash 语法已本地验证。2026 年 12 月 5 日 17:35（UTC+8），P0 日志显示等待 362 秒后，1 个 Prefill API 和 8 个 Decode API 全部通过健康检查。随后 P0 在 `8081` 启动代理，本机 `/healthcheck` 返回 HTTP 200，日志出现 `PD proxy is ready`。P1 日志也确认 eager 模式已生效。
- **端到端推理**　首次请求超时，原因尚未定位。随后在 P0 容器内请求 `127.0.0.1:8081/v1/chat/completions`，`max_tokens=128` 的请求返回了思考内容并以 `finish_reason=length` 截断。将 `max_tokens` 提到 `1024` 后，`glm-5.3-flash` 返回完整正文，`finish_reason=stop`，共生成 192 个 token，其中 160 个为思考 token。容器内的 P/D 代理推理验证通过。ModelArts 对外入口及性能仍待实测。

## 重试时的端口冲突

D0 上一轮的启动器和指标进程仍在运行，导致新一轮指标进程绑定 `9100` 失败，入口脚本随即退出。通过给旧的 `start.sh` 发 `TERM` 释放端口后，再启动 D0。这个问题发生在重试阶段，与前述 NPU 算子故障分开记录。
