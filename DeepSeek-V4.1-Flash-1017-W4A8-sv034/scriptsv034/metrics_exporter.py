import argparse
import asyncio
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import chain
from types import SimpleNamespace

import httpx
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.openmetrics.exposition import generate_latest
from prometheus_client.parser import text_string_to_metric_families


SCRAPE_STATUS = "vllm_engine_scrape_up"
OPENMETRICS_CONTENT_TYPE = "application/openmetrics-text; version=1.0.0; charset=utf-8"
OPENMETRICS_EOF = b"# EOF\n"
MAX_RESPONSE_BYTES = 32_000
LOGGER = logging.getLogger(__name__)


def aom_metric_name(name):
    # Preserve the metric names seen in AOM and align OpenMetrics metadata with samples.
    if name.startswith("vllm:"):
        return "vllm_" + name[len("vllm:"):]
    return name


def encode_family(metric):
    registry = SimpleNamespace(collect=lambda: (metric,))
    return generate_latest(registry).removesuffix(OPENMETRICS_EOF)


def split_family(metric, limit):
    # Keep all buckets and totals for a histogram (or quantiles for a summary) together.
    extra_label = {
        "histogram": "le", "gaugehistogram": "le", "summary": "quantile",
        "stateset": metric.name,
    }.get(metric.type)
    groups = {}
    for sample in metric.samples:
        key = tuple(sorted((name, value) for name, value in sample.labels.items()
                           if name != extra_label))
        groups.setdefault(key, []).append(sample)

    fragment = Metric(metric.name, metric.documentation, metric.type, metric.unit)
    header = encode_family(fragment)
    block = bytearray(header)
    skipped = 0
    for samples in groups.values():
        fragment.samples = samples
        data = encode_family(fragment)[len(header):]
        if len(header) + len(data) > limit:
            skipped += 1
            continue
        if len(block) + len(data) > limit:
            yield bytes(block)
            block = bytearray(header)
        block.extend(data)
    if len(block) > len(header):
        yield bytes(block)
    if skipped or not groups:
        LOGGER.warning("Skipping oversized OpenMetrics data for %s (%d label sets)",
                       metric.name, skipped)


def split_scrape(families, status):
    footer = encode_family(status) + OPENMETRICS_EOF
    if len(footer) > MAX_RESPONSE_BYTES:
        families = chain((status,), families)
        footer = OPENMETRICS_EOF
    limit = MAX_RESPONSE_BYTES - len(footer)
    page = bytearray()
    emitted = False
    for family in families:
        encoded = encode_family(family)
        if len(encoded) <= limit:
            if len(page) + len(encoded) > limit:
                yield bytes(page) + footer
                emitted = True
                page.clear()
            page.extend(encoded)
            continue

        if page:
            yield bytes(page) + footer
            emitted = True
            page.clear()
        # Each fragment has its own TYPE/HELP lines. Emit separate responses.
        for fragment in split_family(family, limit):
            yield fragment + footer
            emitted = True
    if page or not emitted:
        yield bytes(page) + footer


class EngineMetrics:
    def __init__(self, args):
        self.role = args.role
        self.ports = range(args.start_port, args.start_port + args.dp_size)

    async def fetch(self, client, port):
        try:
            response = await asyncio.wait_for(
                client.get(f"http://127.0.0.1:{port}/metrics"), timeout=2
            )
            response.raise_for_status()
            return list(text_string_to_metric_families(response.text))
        except (TimeoutError, asyncio.TimeoutError, httpx.HTTPError, ValueError):
            return None

    async def scrape(self):
        async with httpx.AsyncClient(
            trust_env=False, headers={"Accept": "text/plain; version=0.0.4"}
        ) as client:
            return await asyncio.gather(*(self.fetch(client, port) for port in self.ports))

    def collect(self):
        families = {}
        status = GaugeMetricFamily(SCRAPE_STATUS, "Whether the engine scrape succeeded.",
                                   labels=["node_role", "dp_rank"])
        for rank, metrics in enumerate(asyncio.run(self.scrape())):
            status.add_metric([self.role, str(rank)], float(metrics is not None))
            for metric in metrics or ():
                if metric.name == SCRAPE_STATUS:
                    continue
                name = aom_metric_name(metric.name)
                key = (name, metric.type)
                family = families.setdefault(key, Metric(name, metric.documentation, metric.type))
                for sample in metric.samples:
                    labels = {**sample.labels, "node_role": self.role, "dp_rank": str(rank)}
                    family.add_sample(aom_metric_name(sample.name), labels, sample.value, sample.timestamp)
        return families.values(), status


class MetricsHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/metrics":
            self.send_error(404)
            return
        body, part, total = self.server.metrics_response()
        self.send_response(200)
        self.send_header("Content-Type", OPENMETRICS_CONTENT_TYPE)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Metrics-Part", f"{part}/{total}")
        self.end_headers()
        self.wfile.write(body)
        self.server.next_part += 1

    def log_request(self, code="-", size="-"):
        pass


class MetricsServer(HTTPServer):
    next_part = 0
    parts = ()

    def metrics_response(self):
        if self.next_part >= len(self.parts):
            families, status = self.metrics.collect()
            self.parts = tuple(split_scrape(families, status))
            self.next_part = 0
        return self.parts[self.next_part], self.next_part + 1, len(self.parts)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(3)
        return connection, address


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("prefill", "decode"), required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-port", type=int, required=True)
    parser.add_argument("--dp-size", type=int, required=True)
    args = parser.parse_args()
    with MetricsServer(("0.0.0.0", args.port), MetricsHandler) as server:
        server.metrics = EngineMetrics(args)
        print(f"[INFO] Metrics exporter listening on port {args.port} ({args.role})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
