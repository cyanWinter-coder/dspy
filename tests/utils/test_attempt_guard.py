"""Tests for per-call attempt generations and the unique terminal state.

These tests pin the guarantees from the cancellation/retry/refine hardening:

* every logical call mints monotonic attempt generations;
* exactly one submission settles the guard's terminal state;
* results from superseded generations or after cancel/timeout are rejected as
  late and can never overwrite the settled prediction;
* retry loops only schedule another attempt for classifiable errors;
* plain ``dspy.Predict`` calls, ``lm.history`` records and ``Prediction``
  results keep their existing shape.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import Counter

import pytest

import dspy
from dspy.utils.attempt_guard import (
    AttemptCancelledError,
    AttemptGuard,
    AttemptState,
    AttemptTimeoutError,
    ErrorClass,
    LateAttemptError,
    arun_with_attempts,
    classify_attempt_error,
    run_with_attempts,
)
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import (
    AdapterParseError,
    LMAuthError,
    LMRateLimitError,
    LMServerError,
    LMTimeoutError,
    LMTransportError,
)

# ---------------------------------------------------------------------------
# AttemptGuard: generations + unique terminal state
# ---------------------------------------------------------------------------


def test_generations_are_monotonic_and_start_at_one():
    guard = AttemptGuard(name="unit")
    assert guard.generation == 0
    assert guard.begin_attempt() == 1
    assert guard.begin_attempt() == 2
    assert guard.current_generation == 2
    assert guard.is_current(2)
    assert not guard.is_current(1)


def test_unique_terminal_success_wins_cas():
    guard = AttemptGuard()
    gen = guard.begin_attempt()

    assert guard.accept_result(gen, dspy.Prediction(answer="first")) is True
    assert guard.terminal
    assert guard.state is AttemptState.SUCCEEDED
    assert guard.settled_generation == gen
    assert guard.result.answer == "first"

    # A second submission for the same generation is a late duplicate.
    assert guard.accept_result(gen, dspy.Prediction(answer="second")) is False
    assert guard.result.answer == "first"
    assert len(guard.late_submissions) == 1
    assert guard.late_submissions[0].kind == "terminal"


def test_stale_generation_result_is_rejected():
    guard = AttemptGuard()
    old_gen = guard.begin_attempt()
    new_gen = guard.begin_attempt()  # a retry/refine wave supersedes the old one

    # The slow old attempt returns while the call is still pending but its
    # generation is no longer current: rejected as stale.
    assert guard.accept_result(old_gen, dspy.Prediction(answer="late")) is False
    assert guard.state is AttemptState.PENDING

    # The current generation settles the unique terminal success.
    assert guard.accept_result(new_gen, dspy.Prediction(answer="new")) is True

    assert guard.result.answer == "new"
    late = guard.late_submissions
    assert len(late) == 1
    assert late[0].generation == old_gen
    assert late[0].current_generation == new_gen
    assert late[0].kind == "stale_generation"

    # Any further submission after terminal settlement is rejected as terminal.
    assert guard.accept_result(old_gen, dspy.Prediction(answer="late-again")) is False
    assert guard.late_submissions[-1].kind == "terminal"


def test_cancel_rejects_inflight_late_result():
    guard = AttemptGuard(name="agent-call")
    gen = guard.begin_attempt()

    assert guard.cancel("caller cancelled") is True
    assert guard.state is AttemptState.CANCELLED
    assert guard.reason == "caller cancelled"
    assert guard.terminal
    # Cancellation is a unique terminal transition too.
    assert guard.cancel("again") is False

    assert guard.accept_result(gen, dspy.Prediction(answer="late")) is False
    assert guard.fail(gen, RuntimeError("late failure")) is False
    assert guard.late_submissions[0].kind == "terminal"


def test_timeout_rejects_late_result():
    guard = AttemptGuard()
    gen = guard.begin_attempt()

    assert guard.timeout("deadline exceeded") is True
    assert guard.state is AttemptState.TIMED_OUT
    assert guard.wait_terminal(timeout=1) is True
    assert guard.accept_result(gen, "late") is False


def test_fail_is_terminal_but_record_attempt_error_is_not():
    guard = AttemptGuard()
    gen = guard.begin_attempt()

    # Intermediate failure bookkeeping keeps the call open for a retry.
    assert guard.record_attempt_error(gen, LMRateLimitError("429")) is True
    assert not guard.terminal

    assert guard.fail(gen, ValueError("fatal")) is True
    assert guard.state is AttemptState.FAILED
    assert isinstance(guard.error, ValueError)

    # After terminal failure, further reports are late.
    assert guard.record_attempt_error(gen, RuntimeError("after")) is False


def test_raise_if_late_distinguishes_kinds():
    guard = AttemptGuard()
    old = guard.begin_attempt()
    current = guard.begin_attempt()
    with pytest.raises(LateAttemptError) as exc_info:
        guard.raise_if_late(old)
    assert exc_info.value.kind == "stale_generation"
    assert exc_info.value.generation == old

    guard.cancel()
    with pytest.raises(LateAttemptError) as exc_info:
        guard.raise_if_late(current)
    assert exc_info.value.kind == "terminal"


def test_threaded_late_result_cannot_overwrite_terminal_prediction():
    """The headline race: a cancelled call's slow worker submits after the
    coordinator has settled on the terminal prediction."""
    guard = AttemptGuard(name="agent-call")
    terminal = dspy.Prediction(answer="terminated")
    published: dict[str, dspy.Prediction] = {}
    publish_lock = threading.Lock()

    old_gen = guard.begin_attempt()
    # The coordinator decides the call is cancelled while the old attempt runs.
    assert guard.cancel("agent call cancelled by user") is True

    def slow_refine_worker() -> None:
        # Simulate the in-flight retry/refine attempt finishing late.
        time.sleep(0.05)
        late_prediction = dspy.Prediction(answer="late-overwrite")
        if guard.accept_result(old_gen, late_prediction):
            with publish_lock:
                published["prediction"] = late_prediction

    worker = threading.Thread(target=slow_refine_worker, name="late-refine")
    worker.start()
    worker.join(2)
    assert not worker.is_alive()

    # The cancelled terminal prediction stays the only outcome.
    assert "prediction" not in published
    assert guard.state is AttemptState.CANCELLED
    assert guard.late_submissions and guard.late_submissions[0].kind == "terminal"
    assert terminal.answer == "terminated"


def test_concurrent_submissions_have_exactly_one_winner():
    guard = AttemptGuard()
    generation = guard.begin_attempt()
    winners: list[int] = []
    winner_lock = threading.Lock()
    barrier = threading.Barrier(8)

    def submit(value: int) -> None:
        barrier.wait()
        if guard.accept_result(generation, value):
            with winner_lock:
                winners.append(value)

    threads = [threading.Thread(target=submit, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(2)

    assert len(winners) == 1
    assert guard.result == winners[0]


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error,expected",
    [
        (LMRateLimitError(), ErrorClass.RETRYABLE),
        (LMTimeoutError(), ErrorClass.RETRYABLE),
        (LMTransportError(), ErrorClass.RETRYABLE),
        (dspy.LMServerError(), ErrorClass.RETRYABLE),
        (dspy.LMLockTimeoutError(), ErrorClass.RETRYABLE),
        (LMAuthError(), ErrorClass.NON_RETRYABLE),
        (dspy.LMBillingError(), ErrorClass.NON_RETRYABLE),
        (dspy.LMInvalidRequestError(), ErrorClass.NON_RETRYABLE),
        (dspy.ContextWindowExceededError(), ErrorClass.NON_RETRYABLE),
        (AdapterParseError("JSONAdapter", dspy.Signature("q -> a"), "raw"), ErrorClass.NON_RETRYABLE),
        (ValueError("programming bug"), ErrorClass.NON_RETRYABLE),
        (RuntimeError("unclassified"), ErrorClass.NON_RETRYABLE),
        (asyncio.CancelledError(), ErrorClass.CANCELLATION),
        (KeyboardInterrupt(), ErrorClass.CANCELLATION),
    ],
)
def test_classify_attempt_error_default_taxonomy(error, expected):
    assert classify_attempt_error(error) is expected


def test_classify_attempt_error_custom_classifier():
    def classifier(exc: BaseException) -> bool:
        return isinstance(exc, ValueError) and "transient" in str(exc)

    assert classify_attempt_error(ValueError("transient boom"), classifier) is ErrorClass.RETRYABLE
    assert classify_attempt_error(ValueError("permanent"), classifier) is ErrorClass.NON_RETRYABLE
    # Cancellation always wins over the classifier.
    assert classify_attempt_error(asyncio.CancelledError(), classifier) is ErrorClass.CANCELLATION


def test_broken_classifier_falls_back_to_dspy_taxonomy(caplog):
    def bad_classifier(_exc: BaseException) -> bool:
        raise RuntimeError("classifier broken")

    assert classify_attempt_error(LMRateLimitError(), bad_classifier) is ErrorClass.RETRYABLE
    assert "classifier raised" in caplog.text


# ---------------------------------------------------------------------------
# run_with_attempts: classified retry policy
# ---------------------------------------------------------------------------


def test_run_retries_only_classifiable_errors_until_success():
    calls = Counter()

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise LMRateLimitError("rate limited", retry_after=0)
        return "done"

    result = run_with_attempts(flaky, max_attempts=5, backoff=None)
    assert result == "done"
    assert calls["n"] == 3


def test_run_does_not_retry_non_classifiable_error():
    calls = Counter()

    def broken() -> None:
        calls["n"] += 1
        raise ValueError("not a transient failure")

    with pytest.raises(ValueError, match="not a transient"):
        run_with_attempts(broken, max_attempts=5, backoff=None)
    assert calls["n"] == 1


def test_run_exhausts_retry_budget_and_raises_last_error():
    calls = Counter()

    def always_rate_limited() -> None:
        calls["n"] += 1
        raise LMRateLimitError("429")

    with pytest.raises(LMRateLimitError):
        run_with_attempts(always_rate_limited, max_attempts=3, backoff=None)
    assert calls["n"] == 3


def test_run_max_attempts_one_never_retries():
    calls = Counter()

    def fail() -> None:
        calls["n"] += 1
        raise LMTransportError("reset")

    with pytest.raises(LMTransportError):
        run_with_attempts(fail, max_attempts=1, backoff=None)
    assert calls["n"] == 1


def test_run_uses_custom_classifier_for_retry_decision():
    calls = Counter()

    def maybe_fail() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("transient-ish")
        return "ok"

    result = run_with_attempts(
        maybe_fail,
        max_attempts=3,
        backoff=None,
        classifier=lambda exc: isinstance(exc, ValueError) and "transient-ish" in str(exc),
    )
    assert result == "ok"
    assert calls["n"] == 2


def test_run_returns_exact_result_object():
    sentinel = dspy.Prediction(answer="sentinel")
    assert run_with_attempts(lambda: sentinel, backoff=None) is sentinel


def test_run_reports_retry_callback():
    retries: list[tuple[int, str]] = []

    def fail_once() -> str:
        if not retries:
            raise LMTimeoutError("slow")
        return "ok"

    result = run_with_attempts(
        fail_once,
        max_attempts=3,
        backoff=lambda _attempt, _exc: 0,
        on_retry=lambda attempt, exc, delay: retries.append((attempt, type(exc).__name__)),
    )
    assert result == "ok"
    assert retries == [(1, "LMTimeoutError")]


def test_run_cancel_event_before_start_terminates():
    event = threading.Event()
    event.set()
    calls = Counter()

    def call() -> str:
        calls["n"] += 1
        return "should not run"

    with pytest.raises(AttemptCancelledError):
        run_with_attempts(call, cancel_event=event, backoff=None)
    assert calls["n"] == 0


def test_run_cancel_event_during_backoff_stops_retry():
    event = threading.Event()

    def fail() -> None:
        raise LMRateLimitError("429")

    def backoff(_attempt: int, _exc: BaseException) -> float:
        # Signal cancellation while the runner is waiting out the backoff.
        threading.Timer(0.05, event.set).start()
        return 5.0

    start = time.monotonic()
    with pytest.raises(AttemptCancelledError):
        run_with_attempts(fail, max_attempts=5, cancel_event=event, backoff=backoff)
    assert time.monotonic() - start < 2.0


def test_run_timeout_rejects_the_late_inflight_result():
    guard = AttemptGuard(name="slow-call")

    def slow() -> str:
        time.sleep(0.3)
        return "late-result"

    with pytest.raises(AttemptTimeoutError):
        run_with_attempts(slow, timeout=0.05, backoff=None, guard=guard)

    assert guard.state is AttemptState.TIMED_OUT
    assert len(guard.late_submissions) == 1
    assert guard.late_submissions[0].kind == "terminal"


def test_run_rejects_late_success_when_guard_externally_cancelled():
    guard = AttemptGuard()

    def call() -> str:
        time.sleep(0.05)
        return "late"

    def cancel_soon() -> None:
        time.sleep(0.01)
        guard.cancel("external cancel")

    threading.Thread(target=cancel_soon, daemon=True).start()
    with pytest.raises(AttemptCancelledError):
        run_with_attempts(call, backoff=None, guard=guard)
    assert guard.state is AttemptState.CANCELLED


# ---------------------------------------------------------------------------
# Async runner
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_run_retries_classifiable_errors():
    calls = Counter()

    async def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 2:
            raise LMServerError("500")
        return "async-ok"

    result = await arun_with_attempts(flaky, max_attempts=3, backoff=None)
    assert result == "async-ok"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_async_run_non_retryable_propagates_immediately():
    calls = Counter()

    async def broken() -> None:
        calls["n"] += 1
        raise AdapterParseError("JSONAdapter", dspy.Signature("q -> a"), "bad")

    with pytest.raises(AdapterParseError):
        await arun_with_attempts(broken, max_attempts=3, backoff=None)
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_async_run_cancellation_terminalizes_and_propagates():
    guard = AttemptGuard()

    async def cancelled_call() -> str:
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await arun_with_attempts(cancelled_call, guard=guard, backoff=None)
    assert guard.state is AttemptState.CANCELLED


@pytest.mark.asyncio
async def test_async_run_timeout_terminalizes():
    async def slow() -> str:
        await asyncio.sleep(1)
        return "late"

    with pytest.raises(AttemptTimeoutError):
        await arun_with_attempts(slow, timeout=0.05, backoff=None)


# ---------------------------------------------------------------------------
# Compatibility: plain Predict + lm.history + Prediction structure
# ---------------------------------------------------------------------------


def test_guarded_run_keeps_predict_history_and_prediction_compatible():
    lm = DummyLM([{"answer": "Brussels"}, {"answer": "Paris"}])
    dspy.configure(lm=lm)
    predict = dspy.Predict("question -> answer")

    # Plain Predict path is untouched and still records parameter history.
    plain = predict(question="Capital of Belgium?")
    assert isinstance(plain, dspy.Prediction)
    assert plain.answer == "Brussels"
    assert len(lm.history) == 1
    entry = lm.history[-1]
    for key in (
        "prompt",
        "messages",
        "kwargs",
        "request",
        "response",
        "outputs",
        "usage",
        "timestamp",
        "uuid",
        "model",
    ):
        assert key in entry, key
    # Parameter history keeps its dict shape even when no per-call kwargs override.
    assert isinstance(entry["kwargs"], dict)

    # The guarded runner returns the exact Prediction and adds no history shape.
    guarded = run_with_attempts(lambda: predict(question="Capital of France?"), backoff=None)
    assert isinstance(guarded, dspy.Prediction)
    assert guarded.answer == "Paris"
    assert len(lm.history) == 2
    assert set(lm.history[-1]) == set(entry)
    assert isinstance(lm.history[-1]["kwargs"], dict)


def test_guard_does_not_change_refine_or_predict_public_behavior():
    lm = DummyLM([{"answer": "Brussels"}])
    dspy.configure(lm=lm)
    qa = dspy.Predict("question -> answer")
    result = qa(question="What is the capital of Belgium?")
    assert result.answer == "Brussels"
    assert hasattr(result, "answer")


# ---------------------------------------------------------------------------
# ParallelExecutor integration: generation guards reject late resubmission
# ---------------------------------------------------------------------------


def test_parallel_executor_rejects_late_straggler_result_after_resubmission(caplog):
    """A timed-out original attempt is superseded by its resubmission generation.

    The slow original returns after the resubmitted attempt has settled the
    item; its late result must be rejected by the item's generation guard and
    must not overwrite the settled slot. A fast-failing third item keeps the
    executor loop alive long enough to process the stale future.
    """
    import logging

    from dspy.utils.parallelizer import ParallelExecutor

    calls = Counter()
    calls_lock = threading.Lock()
    release_first = threading.Event()

    def task(item: int):
        with calls_lock:
            calls[item] += 1
            invocation = calls[item]
        if item == 0:
            if invocation == 1:
                assert release_first.wait(10), "test release event timed out"
                return "stale-original"
            return "fresh-resubmission"
        if item == 2:
            raise ValueError("fast failure keeps the slot unsettled")
        return item  # item 1 is fast and successful

    def release_after_resubmission() -> None:
        # Wait until the resubmitted (second) invocation starts, let it settle,
        # then release the slow original so its late result is submitted.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with calls_lock:
                if calls[0] >= 2:
                    break
            time.sleep(0.02)
        time.sleep(0.8)
        release_first.set()

    releaser = threading.Thread(target=release_after_resubmission, daemon=True)
    releaser.start()

    with caplog.at_level(logging.DEBUG, logger="dspy.utils.parallelizer"):
        parallel_executor = ParallelExecutor(
            num_threads=3,
            max_errors=10,
            timeout=0.2,
            straggler_limit=3,
            disable_progress_bar=True,
        )
        results = parallel_executor.execute(task, [0, 1, 2])

    releaser.join(2)
    assert results == ["fresh-resubmission", 1, None]
    assert calls[0] == 2
    # The stale generation's submission was observed and rejected at settlement.
    assert "Dropping late result for item 0" in caplog.text


def test_parallel_executor_generation_guard_does_not_change_basic_results():
    from dspy.utils.parallelizer import ParallelExecutor

    executor = ParallelExecutor(num_threads=2, disable_progress_bar=True)
    results = executor.execute(lambda item: item * 2, [1, 2, 3])
    assert results == [2, 4, 6]


# ---------------------------------------------------------------------------
# dspy.Retry public wrapper (sync + async) and import-path aliases
# ---------------------------------------------------------------------------


class _FlakyModule(dspy.Module):
    def __init__(self, fail_times: int = 1, error: BaseException | None = None):
        super().__init__()
        self.fail_times = fail_times
        self.error = error or LMRateLimitError("429", retry_after=0)
        self.calls = 0
        self.qa = dspy.Predict("question -> answer")

    def forward(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return self.qa(**kwargs)


def test_retry_wrapper_retries_classifiable_errors_and_returns_prediction():
    lm = DummyLM([{"answer": "Brussels"}])
    dspy.configure(lm=lm)
    module = _FlakyModule(fail_times=1)
    guarded = dspy.Retry(module, max_attempts=3, backoff=lambda _a, _e: 0)

    result = guarded(question="Capital of Belgium?")

    assert isinstance(result, dspy.Prediction)
    assert result.answer == "Brussels"
    assert module.calls == 2
    # The successful Predict still recorded its parameter history.
    assert len(lm.history) == 1


def test_retry_wrapper_does_not_retry_non_classifiable_errors():
    module = _FlakyModule(fail_times=5, error=ValueError("deterministic parse failure"))
    guarded = dspy.Retry(module, max_attempts=4, backoff=lambda _a, _e: 0)

    with pytest.raises(ValueError, match="deterministic parse failure"):
        guarded(question="q")
    assert module.calls == 1


def test_retry_wrapper_cancel_event_terminates():
    event = threading.Event()
    event.set()
    module = _FlakyModule()
    guarded = dspy.Retry(module, cancel_event=event)

    with pytest.raises(dspy.AttemptCancelledError):
        guarded(question="q")
    assert module.calls == 0


@pytest.mark.asyncio
async def test_retry_wrapper_async_path():
    lm = DummyLM([{"answer": "async-Brussels"}])
    qa = dspy.Predict("question -> answer")
    # Bind the LM directly so the async test does not claim the process-wide
    # async `dspy.configure` owner (a global that outlives the event loop).
    qa.lm = lm
    guarded = dspy.Retry(qa, max_attempts=2, backoff=None)

    result = await guarded.acall(question="Capital of Belgium?")
    assert isinstance(result, dspy.Prediction)
    assert result.answer == "async-Brussels"


def test_guard_available_under_call_guard_alias_path():
    from dspy.utils import call_guard
    from dspy.utils.call_guard import AttemptGuard as AliasGuard

    assert AliasGuard is AttemptGuard
    assert call_guard.run_with_attempts is run_with_attempts
    assert dspy.AttemptGuard is AttemptGuard
    assert dspy.Retry.__name__ == "Retry"


def test_generic_submit_and_naming_aliases():
    guard = AttemptGuard()
    gen = guard.begin_attempt()
    assert guard.submit(gen, result="ok") is True
    assert guard.state is AttemptState.SUCCEEDED
    assert guard.submit(gen, result="late") is False

    # The spec's vocabulary is available under equivalent names.
    from dspy.utils.attempt_guard import (
        CallGuard,
        LateResultError,
        TerminalState,
    )

    assert CallGuard is AttemptGuard
    assert TerminalState is AttemptState
    assert LateResultError is LateAttemptError
    assert isinstance(LateAttemptError("x", generation=1, current_generation=1, state=AttemptState.PENDING, kind="x"), Exception)
