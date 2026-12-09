#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "[ERROR] $*" >&2
    exit 1
}

SCRIPT_DIR="${SCRIPTS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
ROLE="${NODE_ROLE:-${1:-}}"
[[ "$ROLE" == prefill || "$ROLE" == decode ]] || fail 'Usage: bash entrypoint.sh prefill|decode (or set NODE_ROLE)'

PREFILL_PORT="${PREFILL_PORT:-8001}"
DECODE_PORT="${DECODE_PORT:-8002}"
PROXY_PORT="${PROXY_PORT:-8000}"
export PREFILL_DP_SIZE="${PREFILL_DP_SIZE:-2}" PREFILL_TP_SIZE="${PREFILL_TP_SIZE:-1}"
PREFILL_PCP_SIZE="${PREFILL_PCP_SIZE:-4}"
export DECODE_DP_SIZE="${DECODE_DP_SIZE:-8}" DECODE_TP_SIZE="${DECODE_TP_SIZE:-1}"
DP_RPC_PORT="${DP_RPC_PORT:-29500}"
HEALTH_CHECK_TIMEOUT_S="${HEALTH_CHECK_TIMEOUT_S:-3600}"
HEALTH_CHECK_INTERVAL_S="${HEALTH_CHECK_INTERVAL_S:-5}"
PROXY_SCRIPT="${PROXY_SCRIPT:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py}"
LAUNCHER="${SCRIPT_DIR}/launch_online_dp.py"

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
    --tp-size "$TP_SIZE" --pcp-size "$PCP_SIZE" --dp-address "$POD_IP" --dp-rpc-port "$DP_RPC_PORT"
    --vllm-start-port "$START_PORT")
LAUNCH_PID= PROXY_PID= METRICS_PID=
cleanup() {
    trap '' TERM INT
    local pid deadline=$((SECONDS + 15))
    if [[ -n "$METRICS_PID" ]]; then
        kill -TERM "$METRICS_PID" 2>/dev/null || true
    fi
    for pid in "$PROXY_PID" "$LAUNCH_PID"; do
        [[ -z "$pid" ]] || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$PROXY_PID" "$LAUNCH_PID" "$METRICS_PID"; do
        [[ -n "$pid" ]] || continue
        while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
            sleep 1
        done
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
}

exit_with_child_status() {
    local pid="$1" name="$2" status=0
    wait "$pid" || status=$?
    echo "[ERROR] $name exited (status $status)" >&2
    exit "$((status == 0 ? 1 : status))"
}

trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"${engine[@]}" &
LAUNCH_PID=$!

METRICS_PORT="${METRICS_PORT-9100}"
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
        kill -0 "$LAUNCH_PID" 2>/dev/null || exit_with_child_status "$LAUNCH_PID" 'Prefill launcher'
        remaining=$((deadline - SECONDS))
        (( remaining > 0 )) || fail "Backend health check timed out at ${endpoint}/health"
        status="$(curl --noproxy '*' --max-time "$((remaining < 3 ? remaining : 3))" \
            -s -o /dev/null -w '%{http_code}' "http://${endpoint}/health")" || status=000
        [[ "$status" == 200 ]] || pending+=("$endpoint")
    done
    if ((${#pending[@]})); then
        echo "[INFO] Waiting for backend health: ${pending[*]}"
        for ((retry=0; retry<HEALTH_CHECK_INTERVAL_S && SECONDS<deadline; retry++)); do
            kill -0 "$LAUNCH_PID" 2>/dev/null || exit_with_child_status "$LAUNCH_PID" 'Prefill launcher'
            sleep 1
        done
        (( SECONDS < deadline )) || fail "Backend health check timed out: ${pending[*]}"
    fi
done

kill -0 "$LAUNCH_PID" 2>/dev/null || exit_with_child_status "$LAUNCH_PID" 'Prefill launcher'
echo "[INFO] All backends are healthy. Starting proxy on port $PROXY_PORT with prefill affinity"
python3 -u "$PROXY_SCRIPT" --host 0.0.0.0 --port "$PROXY_PORT" \
    --prefiller-hosts "${prefill_hosts[@]}" --decoder-hosts "${decode_hosts[@]}" \
    --prefiller-ports "${prefill_ports[@]}" --decoder-ports "${decode_ports[@]}" \
    --enable-prefill-affinity &
PROXY_PID=$!

while kill -0 "$LAUNCH_PID" 2>/dev/null && kill -0 "$PROXY_PID" 2>/dev/null; do
    sleep 1
done
kill -0 "$LAUNCH_PID" 2>/dev/null || exit_with_child_status "$LAUNCH_PID" 'Prefill launcher'
exit_with_child_status "$PROXY_PID" 'Proxy'
