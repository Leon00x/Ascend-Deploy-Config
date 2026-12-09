#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$script_dir/common.sh"
probe="${1:-}"
case "$probe" in
    startup|readiness|liveness|backends) ;;
    *) fail 'Usage: bash check.sh startup|readiness|liveness' ;;
esac
read -r node engine_pid p0_ip d0_ip d1_ip < "$STATE_DIR/state" || fail 'DP launcher is starting'
kill -0 "$engine_pid" 2>/dev/null || fail 'DP launcher is down'
[[ "$probe" != liveness ]] || exit 0

urls=()
add_decode_urls() {
    local host="$1" i
    for ((i=0; i<DECODE_LOCAL_SIZE; i++)); do
        urls+=("http://$host:$((DECODE_PORT + i))/health")
    done
}

case "$node" in
    p0)
        urls+=("http://$p0_ip:$PREFILL_PORT/health")
        add_decode_urls "$d0_ip"
        add_decode_urls "$d1_ip"
        if [[ "$probe" != backends ]]; then
            urls+=("http://127.0.0.1:$PROXY_PORT/healthcheck")
        fi
        ;;
    p1) urls+=("http://$p0_ip:$PREFILL_PORT/health") ;;
    d0|d1) add_decode_urls 127.0.0.1 ;;
    *) fail "Unknown node $node" ;;
esac

check_http() {
    local url="$1" status
    status="$(curl --noproxy '*' --max-time 3 --silent --output /dev/null --write-out '%{http_code}' "$url")" || status=000
    [[ "$status" == 200 ]] || fail "$url returned HTTP $status"
}

pids=()
for url in "${urls[@]}"; do
    check_http "$url" &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}"; do
    wait "$pid" || result=1
done
exit "$result"
