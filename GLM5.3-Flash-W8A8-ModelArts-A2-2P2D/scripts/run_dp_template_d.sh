#!/usr/bin/env bash
set -euo pipefail

: "${LOCAL_IP:?Set LOCAL_IP in start.sh}"
: "${NIC_NAME:?Set NIC_NAME in start.sh}"
: "${MODEL_PATH:?Set MODEL_PATH in start.sh}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
# Reserve disjoint HCCL port ranges per DP rank so multiple engines on
# one node never share host/NPU socket ports.
export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export PYTHONHASHSEED=0

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm-5.3-flash \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "enable_shared_expert_dp": true,
    "scheduler_config": {
      "recompute_scheduler_enable": true
    },
    "enable_flashcomm1": false,
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
    }
  }' \
  --prefix-cache-retention-interval None
