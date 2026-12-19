#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "[ERROR] $*" >&2
    exit 1
}

SCRIPT_DIR="${SCRIPTS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
ROLE="${NODE_ROLE:-}"
if [[ "${1:-}" == prefill || "${1:-}" == decode ]]; then
    [[ -z "$ROLE" || "$ROLE" == "$1" ]] || fail "NODE_ROLE=$ROLE conflicts with $1"
    ROLE="$1"
    shift
fi
# Only deployment-owned options are reserved. Leave vLLM values untouched.
for arg in "$@"; do
    flag="${arg%%=*}"
    case "${flag//_/-}" in
        -h|--help)
            echo 'Usage: bash entrypoint.sh [prefill|decode] [vLLM options]'
            echo 'Set MODEL_PATH and TP/DP/PCP in ModelArts. The launcher assigns ranks and ports.'
            echo 'Run vllm serve --help for engine options.'
            exit 0 ;;
        --tensor-parallel-size|-tp) setting='PREFILL_TP_SIZE / DECODE_TP_SIZE' ;;
        --data-parallel-size|-dp) setting='PREFILL_DP_SIZE / DECODE_DP_SIZE' ;;
        --prefill-context-parallel-size|-pcp) setting=PREFILL_PCP_SIZE ;;
        --pipeline-parallel-size|-pp) setting='fixed PP=1' ;;
        --data-parallel-rank|-dpn) setting='launcher-assigned rank' ;;
        --data-parallel-address|-dpa) setting='node IP' ;;
        --data-parallel-rpc-port|-dpp) setting=DP_RPC_PORT ;;
        --port) setting='PREFILL_PORT / DECODE_PORT' ;;
        *) continue ;;
    esac
    fail "$flag is managed by the deployment ($setting). Remove it from the vLLM arguments."
done
[[ "$ROLE" == prefill || "$ROLE" == decode ]] ||
    fail 'Usage: bash entrypoint.sh [prefill|decode] [vLLM options] (or set NODE_ROLE)'
[[ -n "${MODEL_PATH:-}" ]] || fail 'MODEL_PATH is required. Set it to the model directory in ModelArts.'

PREFILL_PORT="${PREFILL_PORT:-7100}"
DECODE_PORT="${DECODE_PORT:-7100}"
PROXY_PORT="${PROXY_PORT:-2999}"
export PREFILL_DP_SIZE="${PREFILL_DP_SIZE:-2}" PREFILL_TP_SIZE="${PREFILL_TP_SIZE:-1}"
PREFILL_PCP_SIZE="${PREFILL_PCP_SIZE:-4}"
export DECODE_DP_SIZE="${DECODE_DP_SIZE:-8}" DECODE_TP_SIZE="${DECODE_TP_SIZE:-1}"
DP_RPC_PORT="${DP_RPC_PORT:-12321}"
HEALTH_CHECK_TIMEOUT_S="${HEALTH_CHECK_TIMEOUT_S:-3600}"
HEALTH_CHECK_INTERVAL_S="${HEALTH_CHECK_INTERVAL_S:-5}"
METRICS_PORT="${METRICS_PORT-9100}"
ENABLE_MEMCACHE_POOL="${ENABLE_MEMCACHE_POOL:-0}"
PROXY_SCRIPT="${PROXY_SCRIPT:-${SCRIPT_DIR}/load_balance_proxy_server_example.py}"
LAUNCHER="${SCRIPT_DIR}/launch_online_dp.py"

[[ "$ENABLE_MEMCACHE_POOL" == 0 || "$ENABLE_MEMCACHE_POOL" == 1 ]] ||
    fail 'ENABLE_MEMCACHE_POOL must be 0 or 1'
for name in PREFILL_PORT DECODE_PORT PROXY_PORT DP_RPC_PORT HEALTH_CHECK_TIMEOUT_S HEALTH_CHECK_INTERVAL_S; do
    [[ "${!name}" =~ ^[1-9][0-9]{0,8}$ ]] || fail "$name must be a positive decimal integer"
done
for name in PREFILL_DP_SIZE PREFILL_TP_SIZE PREFILL_PCP_SIZE DECODE_DP_SIZE DECODE_TP_SIZE; do
    [[ "${!name}" =~ ^[1-8]$ ]] || fail "$name must be an integer from 1 to 8"
done
(( PREFILL_DP_SIZE * PREFILL_TP_SIZE * PREFILL_PCP_SIZE == 8 )) ||
    fail 'A2 Prefill requires DP × TP × PCP = 8. Set PREFILL_DP_SIZE=2, PREFILL_TP_SIZE=1, PREFILL_PCP_SIZE=4 for this recipe.'
(( DECODE_DP_SIZE * DECODE_TP_SIZE == 8 )) ||
    fail 'A2 Decode requires DP × TP = 8. Set DECODE_DP_SIZE=8, DECODE_TP_SIZE=1 for this recipe.'
for name in PREFILL_PORT DECODE_PORT PROXY_PORT DP_RPC_PORT; do
    (( ${!name} <= 65535 )) || fail "$name must be at most 65535"
done
PREFILL_LAST_PORT=$((PREFILL_PORT + PREFILL_DP_SIZE - 1))
DECODE_LAST_PORT=$((DECODE_PORT + DECODE_DP_SIZE - 1))
(( PREFILL_LAST_PORT <= 65535 && DECODE_LAST_PORT <= 65535 )) || fail 'DP port range exceeds 65535'
(( PROXY_PORT < PREFILL_PORT || PROXY_PORT > PREFILL_LAST_PORT )) || fail 'Proxy port overlaps the prefill port range'
if (( (PREFILL_DP_SIZE > 1 && DP_RPC_PORT >= PREFILL_PORT && DP_RPC_PORT <= PREFILL_LAST_PORT) ||
      (PREFILL_DP_SIZE > 1 && DP_RPC_PORT == PROXY_PORT) ||
      (DP_RPC_PORT >= DECODE_PORT && DP_RPC_PORT <= DECODE_LAST_PORT) )); then
    fail 'DP RPC port overlaps an HTTP port on the same node'
fi

TEMPLATE="${SCRIPT_DIR}/run_dp_template_${ROLE:0:1}.sh"
[[ -r "$LAUNCHER" && -r "$TEMPLATE" ]] || fail "Missing launcher or engine template in ${SCRIPT_DIR}"
if [[ "$ROLE" == prefill ]]; then
    ENABLE_PREFILL_AFFINITY="${ENABLE_PREFILL_AFFINITY:-0}"
    [[ "$ENABLE_PREFILL_AFFINITY" == 0 || "$ENABLE_PREFILL_AFFINITY" == 1 ]] ||
        fail 'ENABLE_PREFILL_AFFINITY must be 0 or 1'
    [[ -r "$PROXY_SCRIPT" ]] || fail "Proxy script not found: $PROXY_SCRIPT"
    command -v curl >/dev/null || fail 'curl is required for prefill health checks'
fi
ip_pair="$(python3 "${SCRIPT_DIR}/get_ip.py" "$ROLE")" || fail 'Unable to resolve the P/D node IPs'
read -r PREFILL_IP DECODE_IP <<< "$ip_pair"
export PREFILL_IP DECODE_IP

if [[ "$ROLE" == prefill ]]; then
    POD_IP="$PREFILL_IP" PEER_IP="$DECODE_IP"
    DP_SIZE="$PREFILL_DP_SIZE" TP_SIZE="$PREFILL_TP_SIZE" PCP_SIZE="$PREFILL_PCP_SIZE"
    START_PORT="$PREFILL_PORT" KV_BASE_PORT=30000
else
    POD_IP="$DECODE_IP" PEER_IP="$PREFILL_IP"
    DP_SIZE="$DECODE_DP_SIZE" TP_SIZE="$DECODE_TP_SIZE" PCP_SIZE=1
    START_PORT="$DECODE_PORT" KV_BASE_PORT=30100
fi

if [[ -z "${NET_INTERFACE:-}" ]] && command -v ip >/dev/null; then
    NET_INTERFACE="$(ip route get "$PEER_IP" 2>/dev/null | awk '{for (i=1; i<NF; i++) if ($i == "dev") {print $(i+1); exit}}' || true)"
fi
NET_INTERFACE="${NET_INTERFACE:-eth0}"
export HCCL_IF_IP="$POD_IP" VLLM_HOST_IP="$POD_IP" HCCL_SOCKET_IFNAME="$NET_INTERFACE"
export GLOO_SOCKET_IFNAME="$NET_INTERFACE" TP_SOCKET_IFNAME="$NET_INTERFACE"
export no_proxy="${no_proxy:+$no_proxy,}127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}127.0.0.1,localhost,$PREFILL_IP,$DECODE_IP"

echo "[INFO] role=$ROLE prefill=$PREFILL_IP:$PREFILL_PORT decode=$DECODE_IP:$DECODE_PORT interface=$NET_INTERFACE dp=$DP_SIZE tp=$TP_SIZE pcp=$PCP_SIZE"
engine=(python3 -u "$LAUNCHER" --template "$TEMPLATE" --dp-size "$DP_SIZE"
    --tp-size "$TP_SIZE" --pcp-size "$PCP_SIZE" --pp-size 1 --dp-address "$POD_IP" --dp-rpc-port "$DP_RPC_PORT"
    --vllm-start-port "$START_PORT" -- "$@")
LAUNCH_PID= PROXY_PID= METRICS_PID= META_PID= MEMCACHE_DIR=
cleanup() {
    trap '' TERM INT
    local pid deadline=$((SECONDS + 15))
    if [[ -n "$METRICS_PID" ]]; then
        kill -TERM "$METRICS_PID" 2>/dev/null || true
    fi
    for pid in "$PROXY_PID" "$LAUNCH_PID"; do
        [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$PROXY_PID" "$LAUNCH_PID" "$METRICS_PID" "$META_PID"; do
        [[ -n "$pid" ]] || continue
        if [[ "$pid" == "$META_PID" ]]; then
            kill -TERM "$pid" 2>/dev/null || true
            deadline=$((SECONDS + 5))
        fi
        while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
            sleep 1
        done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    if [[ -n "$MEMCACHE_DIR" ]]; then
        rm -f -- "$MEMCACHE_DIR/meta.conf" "$MEMCACHE_DIR/mmc-local.conf"
        rmdir -- "$MEMCACHE_DIR"
    fi
}

exit_with_child_status() {
    local pid="$1" name="$2" event="${3:-exited}" status=0
    wait "$pid" || status=$?
    echo "[ERROR] $name $event (status $status)" >&2
    exit "$((status == 0 ? 1 : status))"
}

check_prefill_children() {
    if [[ -n "$META_PID" ]]; then
        kill -0 "$META_PID" 2>/dev/null || exit_with_child_status "$META_PID" 'Memcache MetaService'
    fi
    kill -0 "$LAUNCH_PID" 2>/dev/null || exit_with_child_status "$LAUNCH_PID" 'Prefill launcher'
}

http_status() {
    local status
    status="$(curl --noproxy '*' --max-time "$2" -s -o /dev/null -w '%{http_code}' "$1")" || status=000
    printf '%s\n' "$status"
}

prepare_memcache() {
    local dram_gb="${MEMCACHE_DRAM_GB_PER_WORKER:-25}" library_paths
    local kv_role=kv_producer lookup_port=0 save_decode_cache=''
    [[ "$dram_gb" =~ ^[1-9][0-9]{0,3}$ ]] && (( dram_gb <= 1024 )) ||
        fail 'Memcache MEMCACHE_DRAM_GB_PER_WORKER must be an integer from 1 to 1024'
    echo "[INFO] Preparing Memcache pool role=$ROLE protocol=device_rdma dram_gb_per_worker=$dram_gb"
    library_paths="$(python3 - <<'PY'
from importlib.metadata import distribution

paths = [
    distribution("memcache-hybrid").locate_file("memcache_hybrid/lib"),
    distribution("memfabric-hybrid").locate_file("memfabric_hybrid/lib"),
]
print(":".join(map(str, paths)))
PY
    )" || fail 'Memcache initialization failed. Install memcache-hybrid and memfabric-hybrid in the image.'
    export LD_LIBRARY_PATH="$library_paths${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}:/usr/local/lib"
    export PYTHONHASHSEED=0
    MEMCACHE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sv035-memcache.XXXXXX")" ||
        fail 'Memcache initialization failed to create the local configuration directory'
    export MMC_LOCAL_CONFIG_PATH="$MEMCACHE_DIR/mmc-local.conf"
    cat > "$MMC_LOCAL_CONFIG_PATH" <<EOF || fail 'Memcache initialization failed to write mmc-local.conf'
ock.mmc.meta_service_url = tcp://$PREFILL_IP:5000
ock.mmc.local_service.config_store_url = tcp://$PREFILL_IP:6000
ock.mmc.log_level = info
ock.mmc.local_service.world_size = 256
ock.mmc.local_service.protocol = device_rdma
ock.mmc.local_service.dram.size = ${dram_gb}GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.storage.enabled = false
EOF

    if [[ "$ROLE" == decode ]]; then
        kv_role=kv_consumer lookup_port=1 save_decode_cache=',"save_decode_cache":true'
    fi
    MEMCACHE_KV_TRANSFER_CONFIG="$(cat <<EOF
{
    "kv_connector":"MultiConnector",
    "kv_role":"$kv_role",
    "kv_connector_extra_config":{"connectors":[
        {"kv_connector":"MooncakeConnectorV2","kv_role":"$kv_role","kv_port":"$KV_BASE_PORT",
         "kv_connector_extra_config":{"pull_transfer_mode":"batch"}},
        {"kv_connector":"AscendStoreConnector","kv_role":"$kv_role",
         "kv_connector_extra_config":{"backend":"memcache","lookup_rpc_port":"$lookup_port",
                                      "use_layerwise":false$save_decode_cache}}
    ]}
}
EOF
    )"
    export MEMCACHE_KV_TRANSFER_CONFIG
}

meta_ports_listening() {
    python3 - "$PREFILL_IP" "$@" <<'PY'
import socket
import sys

host, *ports = sys.argv[1:]
try:
    for port in ports:
        with socket.create_connection((host, int(port)), timeout=1):
            pass
except OSError:
    sys.exit(1)
PY
}

wait_for_meta() {
    local deadline=$((SECONDS + HEALTH_CHECK_TIMEOUT_S))
    until meta_ports_listening "$@"; do
        if [[ -n "$META_PID" ]]; then
            kill -0 "$META_PID" 2>/dev/null || exit_with_child_status "$META_PID" 'Memcache MetaService' 'startup failed'
        fi
        (( SECONDS < deadline )) || fail "Memcache MetaService startup failed after timeout role=$ROLE host=$PREFILL_IP ports=$*"
        sleep 1
    done
}

start_meta() {
    local port
    local meta_metrics="${MEMCACHE_METRICS_PORT:-8000}"
    [[ "$meta_metrics" =~ ^[1-9][0-9]{0,4}$ ]] && (( meta_metrics <= 65535 && meta_metrics != 5000 && meta_metrics != 6000 )) ||
        fail 'Invalid MEMCACHE_METRICS_PORT or overlap with Memcache service ports'
    for port in 5000 6000 "$meta_metrics"; do
        if (( (port >= PREFILL_PORT && port <= PREFILL_LAST_PORT) ||
              port == PROXY_PORT || port == DP_RPC_PORT )) || [[ "$port" == "$METRICS_PORT" ]]; then
            fail "Memcache MetaService startup failed. Port $port overlaps a Prefill service port."
        fi
        if meta_ports_listening "$port"; then
            fail "Memcache MetaService startup failed. $PREFILL_IP:$port is already listening."
        fi
    done
    cat > "$MEMCACHE_DIR/meta.conf" <<EOF || fail 'Memcache MetaService startup failed to write meta.conf'
ock.mmc.meta_service_url = tcp://$PREFILL_IP:5000
ock.mmc.meta_service.config_store_url = tcp://$PREFILL_IP:6000
ock.mmc.meta_service.metrics_url = http://$PREFILL_IP:$meta_metrics
ock.mmc.log_level = info
EOF
    echo "[INFO] Starting Memcache MetaService host=$PREFILL_IP meta_port=5000 config_port=6000 metrics_port=$meta_metrics"
    MMC_META_CONFIG_PATH="$MEMCACHE_DIR/meta.conf" python3 -u -c 'from memcache_hybrid import MetaService; MetaService.main()' &
    META_PID=$!
    wait_for_meta 5000 6000 "$meta_metrics"
    kill -0 "$META_PID" 2>/dev/null || exit_with_child_status "$META_PID" 'Memcache MetaService' 'startup failed'
    echo "[INFO] Memcache MetaService ready pid=$META_PID host=$PREFILL_IP"
}

wait_for_pooled_prefill() {
    local deadline port url status
    echo "[INFO] Waiting for Memcache MetaService host=$PREFILL_IP meta_port=5000 config_port=6000"
    wait_for_meta 5000 6000
    echo "[INFO] Memcache MetaService reachable from Decode host=$PREFILL_IP"
    echo "[INFO] Waiting for pooled Prefill engines host=$PREFILL_IP ports=$PREFILL_PORT-$PREFILL_LAST_PORT"
    deadline=$((SECONDS + HEALTH_CHECK_TIMEOUT_S))
    for ((port=PREFILL_PORT; port<=PREFILL_LAST_PORT; port++)); do
        url="http://$PREFILL_IP:$port/health"
        while :; do
            (( SECONDS < deadline )) || fail "Memcache Decode startup timed out waiting for Prefill $url"
            status="$(http_status "$url" 1)"
            [[ "$status" == 200 ]] && break
            sleep 1
        done
    done
    meta_ports_listening 5000 6000 || fail "Memcache MetaService became unreachable before Decode startup host=$PREFILL_IP"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
unset MEMCACHE_KV_TRANSFER_CONFIG
if [[ "$ENABLE_MEMCACHE_POOL" == 1 ]]; then
    command -v curl >/dev/null || fail 'curl is required for Memcache startup health checks'
    prepare_memcache
    if [[ "$ROLE" == prefill ]]; then
        start_meta
    else
        wait_for_pooled_prefill
    fi
    echo "[INFO] Starting pooled $ROLE engines dp=$DP_SIZE"
fi
"${engine[@]}" &
LAUNCH_PID=$!

if [[ "$METRICS_PORT" != 0 ]]; then
    if [[ ! "$METRICS_PORT" =~ ^[1-9][0-9]{0,4}$ ]] || (( METRICS_PORT > 65535 )); then
        echo '[WARN] Invalid METRICS_PORT. Metrics exporter skipped.' >&2
    elif (( (METRICS_PORT >= START_PORT && METRICS_PORT < START_PORT + DP_SIZE) ||
            METRICS_PORT == DP_RPC_PORT || METRICS_PORT == KV_BASE_PORT )) ||
            [[ "$ROLE" == prefill && "$METRICS_PORT" == "$PROXY_PORT" ]]; then
        echo '[WARN] METRICS_PORT overlaps a service port. Metrics exporter skipped.' >&2
    else
        python3 -u "${SCRIPT_DIR}/metrics_exporter.py" --role "$ROLE" --port "$METRICS_PORT" \
            --start-port "$START_PORT" --dp-size "$DP_SIZE" &
        METRICS_PID=$!
    fi
fi

if [[ "$ROLE" == decode ]]; then
    wait "$LAUNCH_PID"
    exit $?
fi

prefill_hosts=() prefill_ports=() decode_hosts=() decode_ports=() endpoints=()
for ((port=PREFILL_PORT; port<=PREFILL_LAST_PORT; port++)); do
    prefill_hosts+=("$PREFILL_IP")
    prefill_ports+=("$port")
    endpoints+=("${PREFILL_IP}:$port")
done
for ((port=DECODE_PORT; port<=DECODE_LAST_PORT; port++)); do
    decode_hosts+=("$DECODE_IP")
    decode_ports+=("$port")
    endpoints+=("${DECODE_IP}:$port")
done

deadline=$((SECONDS + HEALTH_CHECK_TIMEOUT_S))
pending=("${endpoints[@]}")
while ((${#pending[@]})); do
    pending=()
    for endpoint in "${endpoints[@]}"; do
        check_prefill_children
        remaining=$((deadline - SECONDS))
        (( remaining > 0 )) || fail "Backend health check timed out at ${endpoint}/health"
        status="$(http_status "http://${endpoint}/health" "$((remaining < 3 ? remaining : 3))")"
        [[ "$status" == 200 ]] || pending+=("$endpoint")
    done
    if ((${#pending[@]})); then
        echo "[INFO] Waiting for backend health: ${pending[*]}"
        for ((retry=0; retry<HEALTH_CHECK_INTERVAL_S && SECONDS<deadline; retry++)); do
            check_prefill_children
            sleep 1
        done
        (( SECONDS < deadline )) || fail "Backend health check timed out: ${pending[*]}"
    fi
done

check_prefill_children
proxy_args=(
    --host 0.0.0.0 --port "$PROXY_PORT"
    --prefiller-hosts "${prefill_hosts[@]}" --decoder-hosts "${decode_hosts[@]}"
    --prefiller-ports "${prefill_ports[@]}" --decoder-ports "${decode_ports[@]}"
)
if [[ "$ENABLE_PREFILL_AFFINITY" == 1 ]]; then
    proxy_args+=(--enable-prefill-affinity)
fi
echo "[INFO] All backends are healthy. Starting proxy on port $PROXY_PORT prefill_affinity=$ENABLE_PREFILL_AFFINITY"
python3 -u "$PROXY_SCRIPT" "${proxy_args[@]}" &
PROXY_PID=$!

while :; do
    check_prefill_children
    kill -0 "$PROXY_PID" 2>/dev/null || exit_with_child_status "$PROXY_PID" 'Proxy'
    sleep 1
done
