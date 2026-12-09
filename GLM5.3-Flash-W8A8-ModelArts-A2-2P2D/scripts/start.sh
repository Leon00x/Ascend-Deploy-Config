#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"

log() {
    printf '[%s] [INFO] [node=%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
        "${node:-${NODE_ROLE:-unknown}}" "$*"
}

export MODEL_PATH="${MODEL_PATH:-/weight/}"
export NODE_ROLE="${NODE_ROLE:-}"
log "Checking model mount at $MODEL_PATH"
[[ -s "${MODEL_PATH%/}/config.json" ]] || fail "Missing model config at ${MODEL_PATH%/}/config.json"
compgen -G "${MODEL_PATH%/}/*.safetensors" >/dev/null || fail "No safetensors files under $MODEL_PATH"
command -v vllm >/dev/null || fail 'vllm is missing from PATH'
command -v curl >/dev/null || fail 'curl is missing from PATH'
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
health_timeout="${HEALTH_CHECK_TIMEOUT_S:-6900}"
[[ "$health_timeout" =~ ^[1-9][0-9]{0,8}$ ]] || fail 'HEALTH_CHECK_TIMEOUT_S must be a positive integer'

log "Resolving topology for NODE_ROLE=${NODE_ROLE:-unset}, POD_IP=${POD_IP:-unset}"
topology="$(python3 "$script_dir/get_ip.py")"
read -r node LOCAL_IP p0_ip p1_ip d0_ip d1_ip <<< "$topology"
log "Topology resolved: p0=$p0_ip p1=$p1_ip d0=$d0_ip d1=$d1_ip"
if [[ "$node" == p* ]]; then
    peer="$d0_ip"
    template=p dp_size=2 local_size=1 tp_size=1 pcp_size=8
    rank_start=0 coordinator="$p0_ip" rpc_port=12321 engine_port="$PREFILL_PORT"
    if [[ "$node" == p1 ]]; then
        rank_start=1 engine_port=9082
    fi
else
    peer="$p0_ip"
    template=d dp_size=8 local_size="$DECODE_LOCAL_SIZE" tp_size=2 pcp_size=1
    rank_start=0 coordinator="$d0_ip" rpc_port=12325 engine_port="$DECODE_PORT"
    if [[ "$node" == d1 ]]; then
        rank_start="$DECODE_LOCAL_SIZE"
    fi
fi

if [[ -z "${NIC_NAME:-}" ]]; then
    if command -v ip >/dev/null && route="$(ip -4 route get "$peer" 2>/dev/null)"; then
        NIC_NAME="$(awk '{for (i=1; i<NF; i++) if ($i == "dev") {print $(i+1); exit}}' <<< "$route")"
    fi
    if [[ -z "${NIC_NAME:-}" ]]; then
        log "Resolving interface for peer $peer with Python"
        NIC_NAME="$(python3 "$script_dir/get_ip.py" --interface "$peer")" ||
            fail "Unable to detect the network interface for $peer; set NIC_NAME"
    fi
fi
[[ -n "$NIC_NAME" ]] || fail 'Unable to detect the network interface; set NIC_NAME'
export NIC_NAME LOCAL_IP
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost,$p0_ip,$p1_ip,$d0_ip,$d1_ip"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost,$p0_ip,$p1_ip,$d0_ip,$d1_ip"

if [[ "$node" == p0 ]]; then
    proxy_script="${PROXY_SCRIPT:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py}"
    [[ -r "$proxy_script" ]] || fail "PD proxy is missing at $proxy_script"
fi

moe_patch_status="$(python3 "$script_dir/patch_a2_moe_allgather.py")" ||
    fail 'The A2 MoE workaround must be applied before starting vLLM'
log "$moe_patch_status"
if [[ "$template" == p ]]; then
    log 'Starting Prefill with --enforce-eager'
fi

umask 077
mkdir -p -- "$STATE_DIR"
rm -f -- "$STATE_DIR/state" "$STATE_DIR/state.new"
engine_pid= metrics_pid= proxy_pid= proxy_health_url=
cleanup() {
    local exit_status=$?
    trap '' TERM INT
    log "Stopping local processes (entrypoint exit status $exit_status)"
    rm -f -- "$STATE_DIR/state" "$STATE_DIR/state.new"
    for pid in "$proxy_pid" "$metrics_pid" "$engine_pid"; do
        [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
    done
    local deadline=$((SECONDS + 15))
    for pid in "$proxy_pid" "$metrics_pid" "$engine_pid"; do
        [[ -n "$pid" ]] || continue
        while kill -0 "$pid" 2>/dev/null && ((SECONDS < deadline)); do sleep 1; done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

check_child() {
    local pid="$1" label="$2" status=0
    if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" || status=$?
        echo "[ERROR] $label exited (status $status)" >&2
        exit "$((status == 0 ? 1 : status))"
    fi
}

log "Starting DP launcher: ip=$LOCAL_IP nic=$NIC_NAME dp=$dp_size local_dp=$local_size start_rank=$rank_start tp=$tp_size pcp=$pcp_size coordinator=$coordinator:$rpc_port"
python3 -u "$script_dir/launch_online_dp.py" --template "$script_dir/run_dp_template_${template}.sh" \
    --dp-size "$dp_size" --dp-size-local "$local_size" --dp-rank-start "$rank_start" \
    --tp-size "$tp_size" --pcp-size "$pcp_size" --dp-address "$coordinator" \
    --dp-rpc-port "$rpc_port" --vllm-start-port "$engine_port" &
engine_pid=$!
log "DP launcher started: pid=$engine_pid"
printf '%s %s %s %s %s\n' "$node" "$engine_pid" "$p0_ip" "$d0_ip" "$d1_ip" > "$STATE_DIR/state.new"
mv -- "$STATE_DIR/state.new" "$STATE_DIR/state"

python3 -u "$script_dir/metrics_exporter.py" --node "$node" --port "$METRICS_PORT" \
    --start-port "$engine_port" --count "$local_size" --rank-start "$rank_start" &
metrics_pid=$!
log "Metrics exporter started: pid=$metrics_pid port=$METRICS_PORT"

if [[ "$node" == p0 ]]; then
    decoder_hosts=() decoder_ports=()
    for host in "$d0_ip" "$d1_ip"; do
        for ((i=0; i<DECODE_LOCAL_SIZE; i++)); do
            decoder_hosts+=("$host")
            decoder_ports+=("$((DECODE_PORT + i))")
        done
    done
    wait_started=$SECONDS
    deadline=$((wait_started + health_timeout))
    next_progress=$wait_started
    backend_count=$((1 + ${#decoder_ports[@]}))
    log "Waiting for $backend_count backend health endpoints (timeout ${health_timeout}s)"
    until pending="$(/bin/bash "$script_dir/check.sh" backends 2>&1)"; do
        check_child "$engine_pid" 'Prefill launcher'
        check_child "$metrics_pid" 'Metrics exporter'
        pending="${pending//\[ERROR\] /}"
        pending="${pending//$'\n'/; }"
        ((SECONDS < deadline)) || fail "Timed out waiting for the P/D HTTP backends: $pending"
        if ((SECONDS >= next_progress)); then
            log "Backends pending after $((SECONDS - wait_started))s: $pending"
            next_progress=$((SECONDS + 30))
        fi
        sleep 5
    done
    check_child "$engine_pid" 'Prefill launcher'
    log "All $backend_count backends are healthy after $((SECONDS - wait_started))s. Starting PD proxy on port $PROXY_PORT"
    (
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
        exec python3 -u "$proxy_script" --host 0.0.0.0 --port "$PROXY_PORT" \
            --prefiller-hosts "$p0_ip" --prefiller-ports "$PREFILL_PORT" \
            --decoder-hosts "${decoder_hosts[@]}" --decoder-ports "${decoder_ports[@]}"
    ) &
    proxy_pid=$!
    proxy_health_url="http://127.0.0.1:$PROXY_PORT/healthcheck"
    log "PD proxy started: pid=$proxy_pid"
fi

while true; do
    check_child "$engine_pid" 'DP launcher'
    check_child "$metrics_pid" 'Metrics exporter'
    if [[ -n "$proxy_pid" ]]; then
        check_child "$proxy_pid" 'PD proxy'
        if [[ -n "$proxy_health_url" ]]; then
            status="$(curl --noproxy '*' --max-time 1 --silent --output /dev/null \
                --write-out '%{http_code}' "$proxy_health_url")" || status=000
            if [[ "$status" == 200 ]]; then
                log "PD proxy is ready: $proxy_health_url returned HTTP 200"
                proxy_health_url=
            fi
        fi
    fi
    sleep 1
done
