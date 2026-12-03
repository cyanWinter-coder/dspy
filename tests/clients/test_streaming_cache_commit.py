"""Regression coverage for streaming response caching.

The guarantees under test:

1. A streaming result is committed to DSPy's response cache only after the
   stream assembles a complete response. An interrupted/cancelled stream
   leaves no (partial) cache entry and the next call reaches the engine.
2. The cache key carries the model and every output-affecting generation
   configuration, so different contexts never share an entry.
3. Abandoning a synchronous ``streamify(..., async_streaming=False)`` stream
   cancels and joins its background producer and finalizes the upstream.
4. Ordinary synchronous calls, cache hits and usage accounting keep their
   existing behaviour.
"""

import gc
import threading
import time

import anyio
import pytest

import dspy
from dspy.lm15 import (
    StreamDeltaEvent,
    StreamEndEvent,
    StreamStartEvent,
    TextDelta,
    Usage,
)
from dspy.streaming import apply_sync_streaming
from tests.test_utils.engines import RecordingEngine, make_response

# ---------------------------------------------------------------------------
# apply_sync_streaming lifecycle (the "cancel and clean up waiting resources"
# contract at the stream boundary)
# ---------------------------------------------------------------------------


def test_apply_sync_streaming_close_stops_background_consumption():
    consumed = {"count": 0, "finalized": False}
    total = 1000

    async def counting_stream():
        try:
            for i in range(total):
                consumed["count"] = i + 1
                yield f"chunk-{i}"
        finally:
            consumed["finalized"] = True

    sync_output = apply_sync_streaming(counting_stream())
    assert next(sync_output) == "chunk-0"

    sync_output.close()

    # The producer may legitimately run one bounded buffer ahead — never the
    # whole stream.
    assert consumed["count"] < 100, f"the producer consumed {consumed['count']}/{total} chunks after close()"
    assert consumed["finalized"], "the upstream generator was never closed"

    deadline = time.time() + 2
    while time.time() < deadline and any(
        t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate()
    ):
        time.sleep(0.01)
    assert not any(t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate()), (
        "the producer thread outlived the closed stream"
    )


def test_apply_sync_streaming_gc_releases_the_producer():
    consumed = {"count": 0, "finalized": False}
    total = 1000

    async def counting_stream():
        try:
            for i in range(total):
                consumed["count"] = i + 1
                yield f"chunk-{i}"
        finally:
            consumed["finalized"] = True

    sync_output = apply_sync_streaming(counting_stream())
    for _chunk in sync_output:
        break  # retained break: the producer parks on the bounded buffer

    del sync_output  # last reference dropped -> GC closes the generator
    gc.collect()

    deadline = time.time() + 2
    while time.time() < deadline and not consumed["finalized"]:
        time.sleep(0.01)

    assert consumed["count"] < 100, f"the producer consumed {consumed['count']}/{total} chunks after abandonment"
    assert consumed["finalized"], "the upstream generator was never closed"

    deadline = time.time() + 2
    while time.time() < deadline and any(
        t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate()
    ):
        time.sleep(0.01)
    assert not any(t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate()), (
        "the producer thread outlived the abandoned stream"
    )


def test_apply_sync_streaming_drains_streams_longer_than_the_buffer():
    total = 100

    async def counting_stream():
        for i in range(total):
            yield i

    sync_output = apply_sync_streaming(counting_stream())
    assert list(sync_output) == list(range(total))


def test_apply_sync_streaming_propagates_producer_exception():
    class StreamFailureError(RuntimeError):
        pass

    async def failing_stream():
        yield "first"
        raise StreamFailureError("stream broke")

    sync_output = apply_sync_streaming(failing_stream())
    assert next(sync_output) == "first"
    with pytest.raises(StreamFailureError, match="stream broke"):
        next(sync_output)


# ---------------------------------------------------------------------------
# Cache key identity: model + output-affecting configuration
# ---------------------------------------------------------------------------


def test_cache_key_covers_model_and_generation_config():
    from dspy.clients.execution import prepare

    base = dspy.LM("openai/gpt-4o-mini", temperature=0.0)
    other_model = dspy.LM("openai/gpt-4o", temperature=0.0)
    other_temperature = dspy.LM("openai/gpt-4o-mini", temperature=0.9)
    other_max_tokens = dspy.LM("openai/gpt-4o-mini", temperature=0.0, max_tokens=128)
    same = dspy.LM("openai/gpt-4o-mini", temperature=0.0)

    def key(lm):
        return prepare(lm, "the same context", {}, asynchronous=False).key(lm)

    assert key(base) == key(same)
    assert key(base) != key(other_model)
    assert key(base) != key(other_temperature)
    assert key(base) != key(other_max_tokens)


def test_distinct_model_and_params_do_not_false_hit():
    engine_a = RecordingEngine([make_response("answer-a")])
    engine_b = RecordingEngine([make_response("answer-b")])
    engine_c = RecordingEngine([make_response("answer-c")])

    lm_a = dspy.LM("openai/gpt-4o-mini", engine=engine_a, cache=True, temperature=0.0)
    lm_b = dspy.LM("openai/gpt-4o", engine=engine_b, cache=True, temperature=0.0)
    lm_c = dspy.LM("openai/gpt-4o-mini", engine=engine_c, cache=True, temperature=0.9)

    assert lm_a("same question") == ["answer-a"]
    assert lm_b("same question") == ["answer-b"]
    assert lm_c("same question") == ["answer-c"]
    # Repeat calls are served from the cache without touching the engines.
    assert lm_a("same question") == ["answer-a"]
    assert lm_b("same question") == ["answer-b"]
    assert lm_c("same question") == ["answer-c"]

    assert len(engine_a.requests) == 1
    assert len(engine_b.requests) == 1
    assert len(engine_c.requests) == 1
    # The in-memory cache holds one entry per distinct identity.
    assert len(dspy.cache.memory_cache) == 3


# ---------------------------------------------------------------------------
# Cache commit timing for interrupted streams
# ---------------------------------------------------------------------------


class _BreakingStreamEngine:
    """Yields visible partial output, then the provider connection breaks."""

    def __init__(self):
        self.stream_calls = 0

    def complete(self, request):
        raise AssertionError("expected the streaming path")

    def stream(self, request):
        self.stream_calls += 1
        yield StreamStartEvent(model=request.model, id="stream-1")
        yield StreamDeltaEvent(TextDelta("partial answer"))
        raise dspy.LMTransportError("connection reset mid-stream")


class _RecordingSink:
    def __init__(self):
        self.chunks = []

    async def send(self, chunk):
        self.chunks.append(chunk)


@pytest.mark.asyncio
async def test_interrupted_sync_stream_writes_no_cache_and_retries_engine():
    engine = _BreakingStreamEngine()
    lm = dspy.LM("custom/breaking", engine=engine, cache=True, num_retries=0)

    async def run():
        sink = _RecordingSink()

        def call():
            with dspy.context(send_stream=sink):
                return lm("hello")

        with pytest.raises(dspy.LMTransportError, match="connection reset mid-stream"):
            await anyio.to_thread.run_sync(call)

    await run()

    assert engine.stream_calls == 1
    assert dspy.cache.memory_cache == {}

    # A fresh engine for the same request must be invoked again: the failed
    # partial stream was never committed.
    engine2 = _BreakingStreamEngine()
    lm2 = dspy.LM("custom/breaking", engine=engine2, cache=True, num_retries=0)

    async def run_again():
        sink = _RecordingSink()

        def call():
            with dspy.context(send_stream=sink):
                return lm2("hello")

        with pytest.raises(dspy.LMTransportError, match="connection reset mid-stream"):
            await anyio.to_thread.run_sync(call)

    await run_again()
    assert engine2.stream_calls == 1
    assert dspy.cache.memory_cache == {}


@pytest.mark.asyncio
async def test_interrupted_async_stream_writes_no_cache():
    engine = _BreakingStreamEngine()
    lm = dspy.LM("custom/breaking-async", engine=engine, async_engine=_AsyncAdapter(engine), cache=True, num_retries=0)

    with dspy.context(send_stream=_RecordingSink()):
        with pytest.raises(dspy.LMTransportError, match="connection reset mid-stream"):
            await lm.acall("hello")

    assert engine.stream_calls == 1
    assert dspy.cache.memory_cache == {}


class _AsyncAdapter:
    """Expose the sync breaking engine through the async engine contract."""

    def __init__(self, sync_engine):
        self.sync = sync_engine

    async def complete(self, request):
        return self.sync.complete(request)

    async def stream(self, request):
        for event in self.sync.stream(request):
            yield event


class _BlockingStreamEngine:
    """Streams a couple of chunks, then blocks until the test releases it."""

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.finalized = []
        self.calls = 0

    def complete(self, request):
        raise AssertionError("expected the streaming path")

    def stream(self, request):
        self.calls += 1
        try:
            yield StreamStartEvent(model=request.model, id="block-1")
            for piece in ("[[ ## answer ## ]]", "\nHel", "lo"):
                yield StreamDeltaEvent(TextDelta(piece))
            self.started.set()
            assert self.release.wait(timeout=15), "test never released the engine"
            yield StreamEndEvent(finish_reason="stop", usage=Usage(input_tokens=1, output_tokens=2, total_tokens=3))
        finally:
            self.finalized.append(True)


def test_abandoned_sync_streamify_closes_upstream_and_caches_nothing_partial():
    engine = _BlockingStreamEngine()
    lm = dspy.LM("custom/blocking", engine=engine, cache=True, num_retries=0)
    streamer = dspy.streamify(dspy.Predict("q -> answer"), async_streaming=False)

    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False)):
        sync_gen = streamer(q="hello")
        first = next(sync_gen)
        # The raw EngineChunk passes through when no listeners are configured.
        assert type(first).__name__ == "EngineChunk"

        sync_gen.close()

        # Let the abandoned LM worker unwind and finalize the provider stream.
        engine.release.set()
        deadline = time.time() + 10
        while time.time() < deadline and not engine.finalized:
            time.sleep(0.05)
        assert engine.finalized, "the upstream LM stream was not finalized after close"

        # The interrupted call must not have committed anything to the cache.
        time.sleep(0.5)
        assert dspy.cache.memory_cache == {}

    # Producer thread is gone.
    deadline = time.time() + 2
    while time.time() < deadline and any(
        t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate()
    ):
        time.sleep(0.01)
    assert not any(t.name == "dspy-stream-producer" and t.is_alive() for t in threading.enumerate())


# ---------------------------------------------------------------------------
# Compatibility: normal sync calls, cache hits and usage stats
# ---------------------------------------------------------------------------


def test_sync_call_cache_hit_and_usage_bookkeeping_stay_compatible():
    from dspy.utils.usage_tracker import track_usage

    response = make_response("cached answer", usage=Usage(input_tokens=3, output_tokens=4, total_tokens=7))
    engine = RecordingEngine([response])
    lm = dspy.LM("test/model", engine=engine, cache=True)

    with track_usage() as usage:
        assert lm("hello") == ["cached answer"]
        assert lm("hello") == ["cached answer"]

    assert len(engine.requests) == 1
    assert usage.get_total_tokens()[lm.model]["total_tokens"] == 7
    # The miss records usage; the hit records an empty usage payload.
    assert lm.history[0]["usage"]["total_tokens"] == 7
    assert lm.history[1]["usage"] == {}
    assert lm.history[1]["outputs"] == ["cached answer"]
