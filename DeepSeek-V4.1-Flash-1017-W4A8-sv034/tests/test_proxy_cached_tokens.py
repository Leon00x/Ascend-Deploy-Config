"""Exercise the sv034 proxy routes against in-memory Prefill and Decode engines."""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scriptsv034"), *sys.path]):
    import load_balance_proxy_server_example as proxy


class Chunks(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class TestCachedTokens(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.p_usage = {"prompt_tokens": 600, "prompt_tokens_details": {"cached_tokens": 512}}
        self.prefill_calls = 0
        self.prefill_bodies = {}
        self.cache_log = Mock()
        self.scheduler = proxy.SharedProxyScheduler([("prefill", 8001)], [("decode", 8002)])
        runtime = proxy.WorkerRuntime(self.scheduler)
        for role, host, port in [(proxy.ServerRole.PREFILL, "prefill", 8001),
                                 (proxy.ServerRole.DECODE, "decode", 8002)]:
            runtime._clients[role][proxy.server_key(host, port)] = httpx.AsyncClient(
                base_url=proxy.build_base_url(host, port), transport=httpx.MockTransport(self.engine)
            )
        self.addAsyncCleanup(runtime.close)
        args = SimpleNamespace(enable_prefill_affinity=True, max_retries=1, retry_delay=0)
        self.enterContext(patch.multiple(proxy, runtime=runtime, global_args=args, prefill_cache_log=self.cache_log))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy")
        self.addAsyncCleanup(self.client.aclose)

    def engine(self, request):
        if request.url.host == "prefill":
            self.assertFalse(json.loads(request.content)["stream"])
            self.prefill_calls += 1
            if self.prefill_calls in self.prefill_bodies:
                return httpx.Response(200, content=self.prefill_bodies[self.prefill_calls])
            usage = self.p_usage if self.prefill_calls == 1 else {"prompt_tokens_details": {"cached_tokens": 999}}
            return httpx.Response(200, json={"usage": usage, "kv_transfer_params": {"ok": True}})
        return self.replies.pop(0)

    async def call(self, *replies, stream=False, chat=True):
        self.replies = list(replies)
        data = {"model": "dsv41", "stream": stream}
        if stream:
            data["stream_options"] = {"include_usage": True}
        if chat:
            data["messages"] = [{"role": "user", "content": "hello"}]
        else:
            data["prompt"] = "hello"
        route = "/v1/chat/completions" if chat else "/v1/completions"
        response = await self.client.post(route, json=data, headers={"X-Request-Id": "case-1"})
        self.assertEqual(self.scheduler.request_num, 0)
        self.assertEqual(self.scheduler.prefillers["prefill:8001"].active_kv_cache, 0)
        self.assertEqual(self.replies, [])
        return response

    async def test_chat_replaces_decode_count_and_preserves_details(self):
        doc = {"choices": [{"message": {"content": "你好"}}], "usage": {
            "completion_tokens": 2, "total_tokens": 602, "prompt_tokens": 600,
            "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 3}}}
        raw = json.dumps(doc, ensure_ascii=False).encode()
        i = raw.index("你".encode()) + 1
        response = await self.call(httpx.Response(200, stream=Chunks(raw[:i], raw[i:])))
        self.assertEqual(response.status_code, 200)
        doc["usage"]["prompt_tokens_details"]["cached_tokens"] = 512
        self.assertEqual(response.json(), doc)
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(int(response.headers["content-length"]), len(response.content))
        self.cache_log.record.assert_called_once_with("case-1", "prefill:8001", self.p_usage)

    async def test_completions_missing_prefill_count_reports_zero(self):
        self.p_usage = {"prompt_tokens": 600}
        doc = {"choices": [{"text": "ok"}], "usage": {"prompt_tokens_details": {"cached_tokens": 599}}}
        response = await self.call(httpx.Response(200, json=doc), chat=False)
        self.assertEqual(response.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.cache_log.record.assert_called_once_with("case-1", "prefill:8001", self.p_usage)

    async def test_invalid_prefill_usage_logs_missing_and_reports_zero(self):
        invalid = [
            "bad",
            {"prompt_tokens_details": "bad"},
            {"prompt_tokens_details": {"cached_tokens": True}},
            {"prompt_tokens_details": {"cached_tokens": -1}},
        ]
        with self.assertLogs(proxy.logger, level="INFO") as logs:
            writer = proxy.PrefillCacheLog(proxy.logger)
            self.enterContext(patch.object(proxy, "prefill_cache_log", writer))
            try:
                for usage in invalid:
                    with self.subTest(usage=usage):
                        self.prefill_bodies[self.prefill_calls + 1] = json.dumps({"usage": usage}).encode()
                        doc = {"choices": [{"text": "ok"}], "usage": {}}
                        response = await self.call(httpx.Response(200, json=doc), chat=False)
                        self.assertEqual(response.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
            finally:
                await asyncio.to_thread(writer.close)
        self.assertEqual(sum("cached_tokens=missing" in line for line in logs.output), len(invalid))

    async def test_incomplete_prefill_releases_request_before_decode(self):
        for body in (b"", b'{"usage":', b"[]"):
            with self.subTest(body=body):
                self.prefill_bodies[self.prefill_calls + 1] = body
                response = await self.call()
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["code"], "prefill_backend_incomplete")
        self.cache_log.record.assert_not_called()

    async def test_incomplete_prefill_during_recompute_releases_reservation(self):
        self.prefill_bodies[2] = b'{"usage":'
        partial = {"choices": [{"text": "a", "stop_reason": "recomputed"}], "usage": {"completion_tokens": 1}}
        with self.assertLogs(proxy.logger, level="ERROR"):
            response = await self.call(httpx.Response(200, json=partial), chat=False)
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "prefill_backend_incomplete")
        self.cache_log.record.assert_called_once_with("case-1", "prefill:8001", self.p_usage)

    async def test_nonstream_merges_separate_usage_without_overwriting_choices(self):
        data = (b'data: {"choices":[{"text":"ok"}]}\n\n'
                b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n')
        response = await self.call(httpx.Response(200, content=data), chat=False)
        self.assertEqual(response.json(), {"choices": [{"text": "ok"}], "usage": {
            "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 512}}})

    async def test_stream_preserves_content_and_updates_final_usage(self):
        first = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        usage = b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
        response = await self.call(httpx.Response(200, stream=Chunks(first, usage + b"data: [DONE]\n\n")), stream=True)
        self.assertTrue(response.content.startswith(first))
        self.assertTrue(response.content.endswith(b"data: [DONE]\n\n"))
        last = json.loads(response.content.split(b"\n\n")[1][6:])
        self.assertEqual(last["usage"]["prompt_tokens_details"]["cached_tokens"], 512)

    async def test_recompute_keeps_initial_prefill_and_logs_only_once(self):
        partial = {"choices": [{"text": "a", "stop_reason": "recomputed"}], "usage": {"completion_tokens": 1}}
        final = {"choices": [{"text": "b"}], "usage": {"completion_tokens": 1}}
        response = await self.call(httpx.Response(200, json=partial), httpx.Response(200, json=final), chat=False)
        self.assertEqual(self.prefill_calls, 2)
        self.assertEqual(response.json()["choices"][0]["text"], "ab")
        self.assertEqual(response.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 512)
        self.cache_log.record.assert_called_once_with("case-1", "prefill:8001", self.p_usage)

    async def test_explicit_zero_overrides_decode_count(self):
        self.p_usage["prompt_tokens_details"]["cached_tokens"] = 0
        doc = {"choices": [{"text": "ok"}], "usage": {"prompt_tokens_details": {"cached_tokens": 599}}}
        response = await self.call(httpx.Response(200, json=doc), chat=False)
        self.assertEqual(response.json()["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

    async def test_decode_http_error_preserves_status_and_body(self):
        error = {"error": {"message": "context too long"}}
        response = await self.call(httpx.Response(400, json=error))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), error)

    async def test_incomplete_decode_is_not_a_success(self):
        for body in (b"", b'{"choices":[', b'{"choices":[],"usage":{}}', b"data: [DONE]\n\n"):
            with self.subTest(body=body), self.assertLogs(proxy.logger, level="ERROR"):
                response = await self.call(httpx.Response(200, content=body))
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json()["error"]["code"], "decode_backend_incomplete")
