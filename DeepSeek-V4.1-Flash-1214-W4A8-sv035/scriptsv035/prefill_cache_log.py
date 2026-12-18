"""Write bounded, per-request cache diagnostics outside the proxy event loop."""

import logging
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from urllib.parse import quote


def cached_token_count(usage):
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    count = details.get("cached_tokens") if isinstance(details, dict) else None
    return count if type(count) is int and count >= 0 else None


class PrefillCacheLog:
    def __init__(self, logger: logging.Logger, capacity: int = 4096):
        self._logger = logger
        self._queue = Queue(maxsize=capacity)
        self._closing = Event()
        self._dropped = 0
        self._writer = Thread(target=self._write, name="prefill-cache-log", daemon=True)
        self._writer.start()

    def record(self, request_id, endpoint, usage):
        if not self._logger.isEnabledFor(logging.INFO):
            return
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        cached_tokens = cached_token_count(usage)
        entry = (
            request_id[:256] if isinstance(request_id, str) else "missing",
            endpoint,
            prompt_tokens if type(prompt_tokens) is int else "missing",
            cached_tokens if cached_tokens is not None else "missing",
        )
        try:
            self._queue.put_nowait(entry)
        except Full:
            # Each proxy worker submits records from its own event loop.
            self._dropped += 1

    def close(self):
        self._closing.set()
        self._writer.join(timeout=1)

    def _write(self):
        reported_drops = 0
        next_report = monotonic() + 5
        while not self._closing.is_set() or not self._queue.empty():
            try:
                request_id, endpoint, prompt_tokens, cached_tokens = self._queue.get(timeout=0.2)
            except Empty:
                pass
            else:
                self._logger.info(
                    "event=prefill_cache request_id=%s prefill_endpoint=%s prompt_tokens=%s cached_tokens=%s",
                    quote(request_id, safe=":"), endpoint, prompt_tokens, cached_tokens,
                )
            now = monotonic()
            if now >= next_report:
                reported_drops = self._report_drops(reported_drops)
                next_report = now + 5
        self._report_drops(reported_drops)

    def _report_drops(self, reported_drops):
        dropped = self._dropped
        if dropped > reported_drops:
            self._logger.warning("event=prefill_cache_log_dropped count=%s", dropped - reported_drops)
        return dropped
