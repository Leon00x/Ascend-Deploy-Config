# ModelArts 1P1D 部署验收与遗留问题

## scriptsv032

在 ModelArts 服务的「预测」页通过业务入口调用 `POST /v1/chat/completions`。下面的请求应返回 HTTP `200` 和生成内容，再结合 P、D 容器日志确认两个阶段都参与了本次推理。

```json
{
  "model": "dsv41",
  "messages": [{"role": "user", "content": "请用一句话说明什么是数据并行。"}],
  "temperature": 0,
  "max_completion_tokens": 1024
}
```

在 P、D 容器内测量各分片的 HTTP 响应正文，确认每片不超过 `32000` 字节。通过响应头 `X-Metrics-Part` 确认已测完一轮。

```bash
(
  set -o pipefail
  curl -fsS -D /dev/stderr http://127.0.0.1:9100/metrics | wc -c
)
```

| 项目 | 当前状态与验收方式 |
| --- | --- |
| 首次放流与端到端推理 | 本地模拟已验证 P、D 分卡、2 个 P 引擎和 8 个 D 引擎的启动参数、代理等待及探针行为。模型加载、跨节点 KV 传输和生成结果待实机验证。 |
| 运行期 D 故障 | P 端就绪探针检查本机引擎和代理。D rank 后续掉线时，由 D 端探针检测，P 端仍可能报告就绪。暂保留当前行为。 |
| OpenMetrics 输出 | 确认 ModelArts 接受 `9100/metrics` 返回的 OpenMetrics 文本，并将指标写入 AOM。严格解析和平台采集待验证。 |
| 汇聚响应大小 | 用上面的命令测量 D 端八路汇聚的每个分片，确认单次正文不超过 32 KB，并在 AOM 验证跨分片的指标能被采集。 |
| 指标验收与空响应 | 引擎返回 HTTP `200` 但正文为空时，汇聚脚本目前仍会标记抓取成功。AOM 验收须同时看到 P 端 2 条、D 端 8 条 `vllm_engine_scrape_up` 以及各 rank 的实际 vLLM 指标。 |
| 自定义镜像 | 在 P、D 容器核对 vLLM Ascend 版本以及 V2、PCP、SWA 参数是否可用。需要采集指标时，在两端验证 `python3 -c 'import httpx, prometheus_client'` 并确认本机汇聚端点可访问。 |
| Rank Table 地址匹配 | `POD_IP` 与 Rank Table 的 `server_ip` 不一致时，入口可能退出。部署后核对两端解析出的角色和地址，并确认 P、D 之间的 HTTP 与 KV 通信可达。 |
| 自定义端口冲突 | 默认采集端口 `9100`。调整端口时须避开引擎、代理、DP RPC 和完整的 KV 传输端口范围。入口脚本会检查 KV 基础端口，其他 KV 端口需按实际镜像和并行度核对。 |
