import argparse
import asyncio
import logging
import os
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.openmetrics.exposition import generate_latest
from prometheus_client.parser import text_string_to_metric_families


SCRAPE_STATUS = "vllm_engine_scrape_up"
OPENMETRICS_CONTENT_TYPE = "application/openmetrics-text; version=1.0.0; charset=utf-8"
OPENMETRICS_EOF = b"# EOF\n"
LOGGER = logging.getLogger(__name__)


def encode_family(metric):
    registry = SimpleNamespace(collect=lambda: (metric,))
    return generate_latest(registry).removesuffix(OPENMETRICS_EOF)


def parse_engine(text):
    metrics = [m for m in text_string_to_metric_families(text)
               if m.name.startswith("vllm:") and not m.name.endswith("_created") and m.samples]
    if not metrics:
        raise ValueError("no vLLM metrics")
    return metrics


def merge_engines(role, results):
    status = GaugeMetricFamily(SCRAPE_STATUS, "Whether the engine scrape succeeded.",
                               labels=["node_role", "dp_rank"])
    families = {}
    for rank, metrics in enumerate(results):
        status.add_metric([role, str(rank)], float(metrics is not None))
        for metric in metrics or ():
            # Rename both the family and its samples, keeping counter and histogram suffixes.
            name = metric.name.replace(":", "_")
            for sample in metric.samples:
                if sample.name.endswith("_created"):
                    continue
                if name not in families:
                    families[name] = Metric(name, metric.documentation, metric.type)
                labels = {**sample.labels, "node_role": role, "dp_rank": str(rank)}
                families[name].add_sample(sample.name.replace(":", "_"), labels,
                                          sample.value, sample.timestamp)
    return families, status


def trailer(role, dropped, preceding_bytes):
    # Include the size gauge itself and EOF in the byte count, even at a digit boundary.
    prefix = ('# TYPE vllm_exporter_families_dropped gauge\n'
              f'vllm_exporter_families_dropped{{node_role="{role}"}} {dropped}\n'
              '# TYPE vllm_exporter_payload_bytes gauge\n'
              f'vllm_exporter_payload_bytes{{node_role="{role}"}} ').encode()
    base = preceding_bytes + len(prefix) + 1 + len(OPENMETRICS_EOF)
    size = base + len(str(base))
    size = base + len(str(size))
    return prefix + str(size).encode() + b"\n" + OPENMETRICS_EOF


# Only used for overflow ordering. New vLLM families are included automatically.
DASHBOARD_HISTOGRAMS = {
    "vllm_time_to_first_token_seconds", "vllm_request_time_per_output_token_seconds",
    "vllm_inter_token_latency_seconds", "vllm_e2e_request_latency_seconds",
    "vllm_request_queue_time_seconds", "vllm_request_prefill_time_seconds",
    "vllm_request_decode_time_seconds",
}


@dataclass
class Snapshot:
    body: bytes
    full_size: int
    families: int
    dropped: list[str]


def render(role, results, limit):
    families, status = merge_engines(role, results)
    status_block = encode_family(status)
    blocks = {name: encode_family(family) for name, family in families.items()}
    total = len(status_block) + sum(map(len, blocks.values()))
    full_size = total + len(trailer(role, 0, total))
    if full_size > limit:
        # HELP is optional. Keep TYPE, all samples and all original labels.
        for name, block in blocks.items():
            if block.startswith(b"# HELP "):
                blocks[name] = block.partition(b"\n")[2]
        total = len(status_block) + sum(map(len, blocks.values()))

    dropped = []
    if total + len(trailer(role, 0, total)) > limit:
        # Never cut an individual bucket or a subset of ranks from a family.
        def drop_priority(name):
            if families[name].type != "histogram":
                return 0
            return 1 if name in DASHBOARD_HISTOGRAMS else 2

        candidates = sorted(blocks, key=lambda n: (drop_priority(n), len(blocks[n]), n))
        while total + len(trailer(role, len(dropped), total)) > limit:
            name = candidates.pop()
            total -= len(blocks.pop(name))
            dropped.append(name)
    body = b"".join(blocks.values()) + status_block + trailer(role, len(dropped), total)
    return Snapshot(body, full_size, len(families), dropped)


class EngineMetrics:
    def __init__(self, args):
        self.role = args.role
        self.ports = range(args.start_port, args.start_port + args.dp_size)
        self.max_bytes = args.max_bytes

    async def fetch(self, client, port):
        try:
            response = await asyncio.wait_for(
                client.get(f"http://127.0.0.1:{port}/metrics"), timeout=2
            )
            response.raise_for_status()
            return parse_engine(response.text)
        except (TimeoutError, asyncio.TimeoutError, httpx.HTTPError, ValueError) as exc:
            LOGGER.warning("Engine metrics unavailable: port=%d error=%s", port, exc)
            return None

    async def scrape(self):
        async with httpx.AsyncClient(
            trust_env=False, headers={"Accept": "text/plain; version=0.0.4"}
        ) as client:
            return await asyncio.gather(*(self.fetch(client, port) for port in self.ports))

    def collect(self, check=False):
        results = asyncio.run(self.scrape())
        snapshot = render(self.role, results, self.max_bytes)
        if snapshot.dropped:
            LOGGER.warning("Metrics overflow: full_bytes=%d limit=%d dropped=%d families=%s",
                           snapshot.full_size, self.max_bytes, len(snapshot.dropped),
                           ",".join(snapshot.dropped))
        if check:
            up = sum(r is not None for r in results)
            print(f"role={self.role} engines_up={up}/{len(results)} families={snapshot.families} "
                  f"full_bytes={snapshot.full_size} payload_bytes={len(snapshot.body)} "
                  f"limit={self.max_bytes} families_dropped={len(snapshot.dropped)}")
            if snapshot.dropped or up != len(results):
                raise SystemExit(1)
        return snapshot.body


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        body = self.server.metrics.collect()
        self.send_response(200)
        self.send_header("Content-Type", OPENMETRICS_CONTENT_TYPE)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code="-", size="-"):
        pass


class MetricsServer(HTTPServer):
    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(3)
        return connection, address


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--start-port", type=int, required=True)
    parser.add_argument("--dp-size", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--max-bytes", type=int, default=os.getenv("METRICS_MAX_BYTES", "240000"))
    parser.add_argument("--check", action="store_true", help="Measure one scrape without opening a port.")
    args = parser.parse_args()
    if args.max_bytes < 2048:
        parser.error("--max-bytes must be at least 2048 to fit exporter and engine status metrics")
    metrics = EngineMetrics(args)
    if args.check:
        metrics.collect(check=True)
        return
    with MetricsServer(("0.0.0.0", args.port), MetricsHandler) as server:
        server.metrics = metrics
        print(f"[INFO] Metrics exporter listening on port {args.port} "
              f"({args.role}, max_bytes={args.max_bytes})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
