#!/usr/bin/env bash
set -euo pipefail
unset https_proxy http_proxy
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export HCCL_BUFFSIZE=1800
export HCCL_CONNECT_TIMEOUT=1200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$1"
export HCCL_INTRA_ROCE_ENABLE=1

dp_args=()
if (( $3 > 1 )); then
    dp_args=(--data-parallel-size "$3" --data-parallel-rank "$4"
        --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi

exec vllm serve /sfs/model/weight \
    --host 0.0.0.0 \
    --port "$2" \
    "${dp_args[@]}" \
    --tensor-parallel-size "$7" \
    --prefill-context-parallel-size "$8" \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name dsv41 \
    --max-model-len 1048576 \
    --max-num-batched-tokens 512 \
    --max-num-seqs 72 \
    --async-scheduling \
    --block-size 128 \
    --no-enable-prefix-caching \
    --no-swa-bounded-replay \
    --trust-remote-code \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization 0.97 \
    --kv-cache-memory-bytes 4600000000 \
    --quantization ascend \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config "{
        \"kv_connector\": \"MooncakeHybridConnector\",
        \"kv_role\": \"kv_consumer\",
        \"kv_port\": \"30100\",
        \"engine_id\": \"1\",
        \"kv_connector_extra_config\": {
            \"prefill\": { \"dp_size\": ${PREFILL_DP_SIZE}, \"tp_size\": ${PREFILL_TP_SIZE} },
            \"decode\": { \"dp_size\": ${DECODE_DP_SIZE}, \"tp_size\": ${DECODE_TP_SIZE} }
        }
    }" \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{
        "ascend_compilation_config":{
            "enable_npugraph_ex":true,
            "enable_static_kernel":false
        },
        "enable_cpu_binding":true,
        "enable_flashcomm1":false,
        "multistream_overlap_shared_expert":true,
        "recompute_scheduler_enable":true
    }'
