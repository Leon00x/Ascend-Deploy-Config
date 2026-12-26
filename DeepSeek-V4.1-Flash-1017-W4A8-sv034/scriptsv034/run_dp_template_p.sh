#!/usr/bin/env bash
set -euo pipefail
unset https_proxy http_proxy
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES="$1"
export HCCL_INTRA_ROCE_ENABLE=1
export ACLNN_CACHE_LIMIT="${ACLNN_CACHE_LIMIT:-100000}"

parallel_args=(--tensor-parallel-size "$7" --prefill-context-parallel-size "$8")
if (( $3 > 1 )); then
    parallel_args+=(--data-parallel-size "$3" --data-parallel-rank "$4"
        --data-parallel-address "$5" --data-parallel-rpc-port "$6")
fi

kv_transfer_config="${MEMCACHE_KV_TRANSFER_CONFIG:-}"
if [[ -z "$kv_transfer_config" ]]; then
    kv_transfer_config='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_producer","kv_port":"30000",
        "kv_connector_extra_config":{"pull_transfer_mode":"batch"}}'
fi

# The first eight arguments belong to launch_online_dp.py.
defaults=(
    --host 0.0.0.0
    --port "$2"
    "${parallel_args[@]}"
    --enable-expert-parallel
    --seed 1024
    --served-model-name dsv41
    --max-model-len 1048576
    --max-num-batched-tokens 4096
    --max-num-seqs 16
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}'
    --trust-remote-code
    --block-size 128
    --tokenizer-mode deepseek_v41
    --reasoning-parser deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --safetensors-load-strategy lazy
    --gpu-memory-utilization 0.97
    --kv-cache-memory-bytes 4900000000
    --quantization ascend
    --enforce-eager
    --swa-bounded-replay
    --enable-prefix-caching
    --enable-log-requests
    --enable-prompt-tokens-details
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
    --additional-config '{
        "enable_cpu_binding":true,
        "enable_fused_mc2":2,
        "enable_flashcomm1":false,
        "enable_shared_expert_dp":true
    }'
    --kv-transfer-config "$kv_transfer_config"
)
shift 8

# Drop matching defaults only. Preserve the original argv, including repeated options.
for arg in "$@"; do
    [[ "$arg" == --* ]] || continue
    key="${arg%%=*}"
    key="${key//_/-}"
    key="${key/#--disable-/--enable-}"
    key="${key/#--no-/--}"
    for i in "${!defaults[@]}"; do
        [[ "${defaults[i]:-}" == "$key" || "${defaults[i]:-}" == "--no-${key#--}" ]] || continue
        unset 'defaults[i]'
        if [[ -n "${defaults[i+1]:-}" && "${defaults[i+1]:-}" != --* ]]; then
            unset 'defaults[i+1]'
        fi
        break
    done
done
exec vllm serve "${MODEL_PATH:?Set MODEL_PATH to the model directory}" "${defaults[@]}" "$@"
