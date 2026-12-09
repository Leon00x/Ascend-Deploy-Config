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
export PYTHONHASHSEED=0

if [[ "$4" == 0 ]]; then
    role_args=(--api-server-count 1)
else
    role_args=(--headless --data-parallel-start-rank "$4")
fi

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --prefill-context-parallel-size "$8" \
  --enforce-eager \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm-5.3-flash \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true
  }' \
  "${role_args[@]}" \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_producer",
    "engine_id": "0",
    "kv_port": "36000",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
    }
  }' \
  --prefix-cache-retention-interval None
