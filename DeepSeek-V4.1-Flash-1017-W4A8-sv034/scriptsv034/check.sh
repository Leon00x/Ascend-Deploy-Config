#!/usr/bin/env bash
set -euo pipefail

fail() {
    echo "[ERROR] $*" >&2
    exit 1
}

probe="${1:-}"
role="${NODE_ROLE:-${2:-}}"
[[ "$#" -le 2 && ( "$probe" == startup || "$probe" == readiness || "$probe" == liveness ) ]] ||
    fail 'Usage: bash check.sh startup|readiness|liveness [prefill|decode]'
[[ "$role" == prefill || "$role" == decode ]] ||
    fail 'Set NODE_ROLE to prefill or decode, or pass the role as the second argument'

if [[ "$role" == prefill ]]; then
    first_port="${PREFILL_PORT:-8001}" dp_size="${PREFILL_DP_SIZE:-2}"
else
    first_port="${DECODE_PORT:-8002}" dp_size="${DECODE_DP_SIZE:-8}"
fi
[[ "$first_port" =~ ^[1-9][0-9]{0,4}$ && "$dp_size" =~ ^[1-8]$ ]] ||
    fail "Invalid $role engine port or DP size"
last_port=$((first_port + dp_size - 1))
(( last_port <= 65535 )) || fail "HTTP port range for $role exceeds 65535"

check_http_200() {
    local url="$1" status
    status="$(curl --noproxy '*' --max-time 1 -sS -o /dev/null -w '%{http_code}' "$url")" ||
        fail "$probe check cannot reach $url"
    [[ "$status" == 200 ]] || fail "$probe check received HTTP $status from $url"
}

urls=()
for ((port=first_port; port<=last_port; port++)); do
    urls+=("http://127.0.0.1:${port}/health")
done

if [[ "$role" == prefill && "$probe" == readiness ]]; then
    proxy_port="${PROXY_PORT:-8000}"
    [[ "$proxy_port" =~ ^[1-9][0-9]{0,4}$ ]] && (( proxy_port <= 65535 )) ||
        fail 'Invalid PROXY_PORT'
    urls+=("http://127.0.0.1:${proxy_port}/healthcheck")
fi

check_pids=()
for url in "${urls[@]}"; do
    check_http_200 "$url" &
    check_pids+=("$!")
done
status=0
for pid in "${check_pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
