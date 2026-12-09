import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
from inspect import signature

import httpx
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.openmetrics.exposition import generate_latest
from prometheus_client.parser import text_string_to_metric_families


RESPONSE_LIMIT = 240_000
EOF = b"# EOF\n"
SCRAPE_STATUS = "glm_modelarts_engine_scrape_up"
EXPORTER_STATUS = "glm_modelarts_metrics_exporter_up"
DROPPED_FAMILIES = "glm_modelarts_metrics_dropped_families"
PREFERRED_METRICS = {
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:request_success",
    "vllm:prompt_tokens",
    "vllm:generation_tokens",
    "vllm:time_to_first_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:e2e_request_latency_seconds",
}
OPENMETRICS_OPTIONS = (
    {"escaping": "allow-utf-8"} if "escaping" in signature(generate_latest).parameters else {}
)


class MetricSet:
    def __init__(self, *families):
        self.families = families

    def collect(self):
        return self.families


def encode(*families):
    return generate_latest(MetricSet(*families), **OPENMETRICS_OPTIONS)


class EngineMetrics:
    def __init__(self, args):
        self.node = args.node
        self.role = "decode" if args.node.startswith("d") else "prefill"
        self.rank_start = args.rank_start
        self.ports = () if args.node == "p1" else range(args.start_port, args.start_port + args.count)

    async def fetch(self, client, port):
        try:
            response = await asyncio.wait_for(
                client.get(f"http://127.0.0.1:{port}/metrics"), timeout=2
            )
            response.raise_for_status()
            families = [
                family for family in text_string_to_metric_families(response.text)
                if family.samples
            ]
            if any(family.name.startswith("vllm:") for family in families):
                return families
        except (asyncio.TimeoutError, httpx.HTTPError, ValueError):
            pass
        return None

    async def scrape(self):
        if not self.ports:
            return ()
        async with httpx.AsyncClient(
            trust_env=False, headers={"Accept": "text/plain; version=0.0.4"}
        ) as client:
            return await asyncio.gather(*(self.fetch(client, port) for port in self.ports))

    def collect(self):
        families = {}
        exporter = GaugeMetricFamily(EXPORTER_STATUS, "Whether the metrics exporter is up.",
                                     labels=["node_role", "node"])
        exporter.add_metric([self.role, self.node], 1)
        status = GaugeMetricFamily(
            SCRAPE_STATUS, "Whether the engine endpoint scrape succeeded.",
            labels=["node_role", "node", "endpoint_port"],
        )
        for index, (port, metrics) in enumerate(zip(self.ports, asyncio.run(self.scrape()))):
            status.add_metric([self.role, self.node, str(port)], float(metrics is not None))
            for metric in metrics or ():
                if metric.name in (SCRAPE_STATUS, EXPORTER_STATUS, DROPPED_FAMILIES):
                    continue
                key = (metric.name, metric.type)
                family = families.setdefault(key, Metric(metric.name, metric.documentation, metric.type))
                for sample in metric.samples:
                    labels = {**sample.labels, "node_role": self.role, "node": self.node}
                    if self.role == "decode":
                        labels["dp_rank"] = str(self.rank_start + index)
                    family.add_sample(sample.name, labels, sample.value, sample.timestamp)
        return exporter, status, families.values()

    def render(self):
        exporter, status, families = self.collect()
        dropped = GaugeMetricFamily(DROPPED_FAMILIES, "Metric families omitted to fit the response.",
                                    labels=["node_role", "node"])
        dropped.add_metric([self.role, self.node], 0)
        payload = encode(exporter, status)[:-len(EOF)]
        room = RESPONSE_LIMIT - len(payload) - len(encode(dropped)) - 20
        chunks = [payload]
        dropped_count = 0
        ordered = sorted(families, key=lambda family: (family.name not in PREFERRED_METRICS, family.name))
        for family in ordered:
            block = encode(family)[:-len(EOF)]
            if len(block) > room:
                dropped_count += 1
                continue
            chunks.append(block)
            room -= len(block)
        dropped.samples.clear()
        dropped.add_metric([self.role, self.node], dropped_count)
        chunks.append(encode(dropped))
        return b"".join(chunks)


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        body = self.server.metrics.render()
        self.send_response(200)
        self.send_header("Content-Type", "application/openmetrics-text; version=1.0.0; charset=utf-8")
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
    parser.add_argument("--node", choices=("p0", "p1", "d0", "d1"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-port", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--rank-start", type=int, required=True)
    args = parser.parse_args()
    with MetricsServer(("0.0.0.0", args.port), MetricsHandler) as server:
        server.metrics = EngineMetrics(args)
        print(f"[INFO] Metrics exporter listening on port {args.port} ({args.node})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
