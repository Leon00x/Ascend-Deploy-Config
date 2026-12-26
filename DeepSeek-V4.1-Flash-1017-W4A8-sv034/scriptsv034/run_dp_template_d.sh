#!/usr/bin/env bash
set -euo pipefail
unset https_proxy http_proxy
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export HCCL_BUFFSIZE=1800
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

# The A2 Memcache MultiConnector can stall Decode with async scheduling.
scheduling_arg=--no-async-scheduling
kv_transfer_config="${MEMCACHE_KV_TRANSFER_CONFIG:-}"
if [[ -z "$kv_transfer_config" ]]; then
    scheduling_arg=--async-scheduling
    kv_transfer_config='{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"30100",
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
    --max-num-batched-tokens 512
    --max-num-seqs 72
    "$scheduling_arg"
    --block-size 128
    --no-enable-prefix-caching
    --no-swa-bounded-replay
    --trust-remote-code
    --tokenizer-mode deepseek_v41
    --reasoning-parser deepseek_v41
    --tool-call-parser deepseek_v41
    --enable-auto-tool-choice
    --safetensors-load-strategy lazy
    --gpu-memory-utilization 0.97
    --kv-cache-memory-bytes 4600000000
    --quantization ascend
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":false}'
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --kv-transfer-config "$kv_transfer_config"
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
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
