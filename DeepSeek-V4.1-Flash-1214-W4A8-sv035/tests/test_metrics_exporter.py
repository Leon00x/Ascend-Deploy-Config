import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from prometheus_client.openmetrics.parser import text_string_to_metric_families

from scriptsv035.metrics_exporter import EngineMetrics, parse_engine, render


NATIVE = """# TYPE process_cpu_seconds_total counter
process_cpu_seconds_total 4
# TYPE python_info gauge
python_info 1
# TYPE http_requests_total counter
http_requests_total 12
# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens.
# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_total counter
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="dsv41",position="3"} 17
# TYPE vllm:spec_decode_num_accepted_tokens_per_pos_created gauge
vllm:spec_decode_num_accepted_tokens_per_pos_created 123
# TYPE vllm:iteration_tokens_total histogram
vllm:iteration_tokens_total_bucket{le="10"} 1
vllm:iteration_tokens_total_bucket{le="+Inf"} 2
vllm:iteration_tokens_total_sum 40
vllm:iteration_tokens_total_count 2
# TYPE vllm:new_metric gauge
vllm:new_metric 8
"""


class TestExporter(unittest.TestCase):
    def parse(self, snapshot, limit):
        self.assertLessEqual(len(snapshot.body), limit)
        self.assertTrue(snapshot.body.endswith(b"# EOF\n"))
        families = {m.name: m for m in text_string_to_metric_families(snapshot.body.decode())}
        self.assertEqual(families["vllm_exporter_payload_bytes"].samples[0].value, len(snapshot.body))
        self.assertEqual(families["vllm_exporter_families_dropped"].samples[0].value,
                         len(snapshot.dropped))
        return families

    def test_per_rank_with_one_failed_engine(self):
        second = NATIVE.replace('engine="0"', 'engine="2"').replace(" 17\n", " 99\n")
        snap = render("decode", [parse_engine(NATIVE), None, parse_engine(second)], 240000)
        families = self.parse(snap, 240000)
        self.assertEqual(snap.families, 3)
        self.assertEqual(snap.full_size, len(snap.body))
        self.assertNotIn(b"_created", snap.body)
        self.assertEqual(snap.body.count(b"# HELP vllm_iteration_tokens_total "), 1)
        self.assertEqual(snap.body.count(b"# TYPE vllm_iteration_tokens_total "), 1)
        samples = families["vllm_spec_decode_num_accepted_tokens_per_pos"].samples
        self.assertEqual([s.value for s in samples], [17, 99])
        self.assertEqual(samples[1].labels, dict(engine="2", model_name="dsv41", position="3",
                                                 node_role="decode", dp_rank="2"))
        self.assertEqual([s.value for s in families["vllm_engine_scrape_up"].samples], [1, 0, 1])
        self.assertEqual(len(families["vllm_iteration_tokens_total"].samples), 8)
        self.assertIn("vllm_new_metric", families)

    def test_exact_limit_and_help_fallback(self):
        native = [parse_engine(NATIVE)] * 8
        full = render("decode", native, 240000)
        same = render("decode", native, full.full_size)
        self.assertEqual(same.body, full.body)
        compact = render("decode", native, full.full_size - 1)
        self.parse(compact, full.full_size - 1)
        self.assertEqual(compact.dropped, [])
        self.assertEqual(compact.full_size, full.full_size)

    def test_oversize_family_is_removed_for_all_ranks(self):
        # Simulate a high-cardinality histogram with many distinct bounds.
        buckets = "".join(f'vllm:iteration_tokens_total_bucket{{le="{i}"}} 1\n'
                          for i in range(1, 100))
        native = NATIVE.replace('vllm:iteration_tokens_total_bucket{le="10"} 1\n', buckets)
        snap = render("decode", [parse_engine(native)] * 8, 32000)
        families = self.parse(snap, 32000)
        self.assertEqual(snap.dropped, ["vllm_iteration_tokens_total"])
        self.assertNotIn(b"iteration_tokens_total", snap.body)
        self.assertEqual(len(families["vllm_new_metric"].samples), 8)
        self.assertEqual(len(families["vllm_engine_scrape_up"].samples), 8)

    def test_all_failed_or_wrong_endpoint(self):
        with self.assertRaises(ValueError):
            parse_engine("# TYPE python_info gauge\npython_info 1\n")
        self.parse(render("prefill", [None] * 8, 2048), 2048)

    def test_fresh_scrape_every_time(self):
        engine = EngineMetrics(SimpleNamespace(role="decode", dp_size=1,
                                               start_port=8002, max_bytes=240000))
        with patch.object(engine, "scrape", new_callable=AsyncMock) as scrape:
            scrape.side_effect = [[parse_engine(NATIVE)], [parse_engine(NATIVE.replace(" 17\n", " 42\n"))]]
            self.assertIn(b"} 17.0\n", engine.collect())
            self.assertIn(b"} 42.0\n", engine.collect())
            self.assertEqual(scrape.await_count, 2)
