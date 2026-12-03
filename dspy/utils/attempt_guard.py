"""Attempt generations and a unique terminal state for guarded calls.

An agent call can be cancelled or time out while a retry/refine attempt is
still in flight. Those attempts may finish afterwards and hand a *late* result
to a caller that has already settled on a terminal prediction, overwriting it.

This module provides the small coordination primitive that closes that race:

* :class:`AttemptGuard` owns the state of one logical call. Every attempt mints
  a monotonically increasing **attempt generation** (see
  :meth:`AttemptGuard.begin_attempt`).
* A result is submitted with the generation token its attempt was given.
  :meth:`AttemptGuard.accept_result` / :meth:`AttemptGuard.fail` apply
  compare-and-swap semantics: exactly one submission settles the call's
  **unique terminal state** (``succeeded`` / ``failed`` / ``cancelled`` /
  ``timed_out``). Submissions carrying a superseded generation or arriving
  after cancellation/timeout are rejected as late.
* :func:`classify_attempt_error` decides whether a failure is safe to retry,
  building on :func:`dspy.utils.exceptions.is_retryable_lm_error`. Cancellation
  signals are never retried.
* :func:`run_with_attempts` and :func:`arun_with_attempts` are thin retry loops
  that combine the guard with that classification, so only classifiable errors
  schedule another attempt.

The primitive is intentionally execution-model agnostic: it is thread-safe and
can be shared by synchronous worker pools (e.g.
:class:`dspy.utils.parallelizer.ParallelExecutor`) and async loops alike. Plain
``dspy.Predict`` calls, ``lm.history`` parameter records and
:class:`dspy.Prediction` objects are never modified by this module.
"""

from __future__ import annotations

import asyncio
import enum
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from dspy.utils.exceptions import is_retryable_lm_error

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Sentinel for "no result was supplied" so a legitimate ``None`` result is
#: distinguishable from a missing argument.
_UNSET: Any = object()


class AttemptState(str, enum.Enum):
    """Terminal (and pending) states of a guarded logical call."""

    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


#: States after which no further outcome may settle the call.
TERMINAL_STATES: frozenset[AttemptState] = frozenset(
    {AttemptState.SUCCEEDED, AttemptState.FAILED, AttemptState.CANCELLED, AttemptState.TIMED_OUT}
)


class ErrorClass(str, enum.Enum):
    """Classification of an attempt failure for retry policy."""

    RETRYABLE = "retryable"
    NON_RETRYABLE = "non_retryable"
    CANCELLATION = "cancellation"


class LateAttemptError(RuntimeError):
    """Raised when a late/stale submission is rejected by an :class:`AttemptGuard`.

    The guard itself records rejected submissions and returns ``False`` from its
    CAS methods; this exception is available for callers that prefer an
    exception-based boundary.
    """

    def __init__(
        self,
        message: str,
        *,
        generation: int,
        current_generation: int,
        state: AttemptState,
        kind: str,
    ):
        self.generation = generation
        self.current_generation = current_generation
        self.state = state
        self.kind = kind
        super().__init__(message)


class AttemptCancelledError(RuntimeError):
    """Raised by a guarded runner when the call was cancelled before it settled."""


class AttemptTimeoutError(TimeoutError):
    """Raised by a guarded runner when the call exceeded its deadline."""


@dataclass(frozen=True)
class LateSubmission:
    """An outcome that was rejected because its generation was stale or the call was terminal."""

    generation: int
    current_generation: int
    state: AttemptState
    kind: str
    result: Any = _UNSET
    error: BaseException | None = None


def classify_attempt_error(
    error: BaseException,
    classifier: Callable[[BaseException], bool] | None = None,
) -> ErrorClass:
    """Classify an attempt failure for retry decisions.

    Cancellation signals (``asyncio.CancelledError``, ``KeyboardInterrupt``,
    ``SystemExit``) are never retried. A caller-supplied ``classifier`` decides
    retryability first; when omitted, DSPy's LM error taxonomy
    (:func:`is_retryable_lm_error`) is used, so only transient transport,
    rate-limit, timeout and server failures are retryable. Everything else
    (parse errors, authentication, configuration, programming errors) is
    non-retryable.
    """
    if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        return ErrorClass.CANCELLATION
    if classifier is not None:
        try:
            return ErrorClass.RETRYABLE if classifier(error) else ErrorClass.NON_RETRYABLE
        except Exception:
            logger.warning("Attempt error classifier raised; falling back to DSPy classification.", exc_info=True)
    return ErrorClass.RETRYABLE if is_retryable_lm_error(error) else ErrorClass.NON_RETRYABLE


def is_retryable_attempt_error(
    error: BaseException,
    classifier: Callable[[BaseException], bool] | None = None,
) -> bool:
    """Return whether ``error`` is a classifiable, safe-to-retry failure."""
    return classify_attempt_error(error, classifier) is ErrorClass.RETRYABLE


# Backwards/naming aliases for callers that prefer the "classifiable error" wording.
classify_error = classify_attempt_error
is_classifiable_error = is_retryable_attempt_error


class AttemptGuard(Generic[T]):
    """Generation epoch plus a unique terminal state for one logical call.

    The guard is thread-safe. Typical usage with concurrent attempts::

        guard = AttemptGuard(name="agent-call-42")
        generation = guard.begin_attempt()
        try:
            result = run_attempt()
        except Exception as exc:
            if guard.fail(generation, exc):
                raise
        else:
            if not guard.accept_result(generation, result):
                logger.info("Dropped late result for %s", guard.name)

    A coordinator that decides the call is cancelled or timed out calls
    :meth:`cancel` / :meth:`timeout`; every later submission is rejected.
    """

    def __init__(self, *, name: str | None = None):
        self.name = name or f"attempt-guard-{id(self):x}"
        self._lock = threading.RLock()
        self._generation = 0
        self._state = AttemptState.PENDING
        self._result: Any = _UNSET
        self._error: BaseException | None = None
        self._reason: str | None = None
        self._settled_generation: int | None = None
        self._terminal_event = threading.Event()
        #: Observability log of every rejected (late/stale) submission.
        self.late_submissions: list[LateSubmission] = []

    # ------------------------------------------------------------------ state

    @property
    def state(self) -> AttemptState:
        """Current terminal/pending state of the call."""
        return self._state

    @property
    def status(self) -> AttemptState:
        """Alias for :attr:`state`."""
        return self._state

    @property
    def terminal(self) -> bool:
        """Whether the call has reached its unique terminal state."""
        return self._state in TERMINAL_STATES

    @property
    def is_terminal(self) -> bool:
        return self.terminal

    @property
    def generation(self) -> int:
        """Latest minted attempt generation (``0`` before the first attempt)."""
        return self._generation

    @property
    def current_generation(self) -> int:
        return self._generation

    @property
    def settled_generation(self) -> int | None:
        """Generation whose submission won the terminal CAS, if any."""
        return self._settled_generation

    @property
    def result(self) -> T | None:
        """The accepted terminal result, or ``None`` when not succeeded."""
        return self._result if self._state is AttemptState.SUCCEEDED else None

    @property
    def terminal_result(self) -> Any:
        return self._result if self._state is AttemptState.SUCCEEDED else None

    @property
    def error(self) -> BaseException | None:
        """The terminal failure, if the call settled as ``failed``."""
        return self._error if self._state is AttemptState.FAILED else None

    @property
    def terminal_error(self) -> BaseException | None:
        return self._error if self._state is AttemptState.FAILED else None

    @property
    def reason(self) -> str | None:
        """Human-readable reason for cancellation/timeout."""
        return self._reason

    def wait_terminal(self, timeout: float | None = None) -> bool:
        """Block until the call settles or ``timeout`` seconds elapse."""
        return self._terminal_event.wait(timeout)

    # ------------------------------------------------------------- generations

    def begin_attempt(self) -> int:
        """Mint the generation token for the next attempt.

        Starting an attempt supersedes the previous generation even if that
        attempt is still running; its eventual submission will be rejected as
        stale. If the call is already terminal, no new generation is minted and
        the current generation is returned so a late worker still submits and
        is rejected through the same CAS path.
        """
        with self._lock:
            if self._state is not AttemptState.PENDING:
                return self._generation
            self._generation += 1
            return self._generation

    def is_current(self, generation: int) -> bool:
        """Return whether ``generation`` is the latest minted generation."""
        with self._lock:
            return generation == self._generation and self._state is AttemptState.PENDING

    # ------------------------------------------------------------- settlement

    def accept_result(self, generation: int, result: T) -> bool:
        """Submit a successful attempt outcome.

        Returns ``True`` iff this submission becomes the call's unique terminal
        success. Returns ``False`` for a stale generation or a call that is
        already terminal (the submission is recorded as late).
        """
        return self._settle(generation, state=AttemptState.SUCCEEDED, result=result)

    def complete(self, generation: int, result: T) -> bool:
        """Alias for :meth:`accept_result`."""
        return self.accept_result(generation, result)

    def submit(self, generation: int, *, result: Any = _UNSET, error: BaseException | None = None) -> bool:
        """Generic compare-and-swap submission for an attempt outcome.

        Dispatches to :meth:`fail` when ``error`` is given and to
        :meth:`accept_result` otherwise. Returns ``True`` iff this submission
        becomes the call's unique terminal state.
        """
        if error is not None:
            return self.fail(generation, error)
        return self.accept_result(generation, result)

    def fail(self, generation: int, error: BaseException) -> bool:
        """Submit a terminal failure for ``generation``.

        Returns ``True`` iff this failure becomes the call's unique terminal
        state. Intermediate, retryable failures should be reported with
        :meth:`record_attempt_error` instead so the loop can continue.
        """
        return self._settle(generation, state=AttemptState.FAILED, error=error)

    def record_attempt_error(self, generation: int, error: BaseException) -> bool:
        """Record a non-terminal attempt failure (the loop may retry).

        Unlike :meth:`fail`, this never terminalizes the call. Returns whether
        the generation is still current; ``False`` means the failure came from
        a superseded attempt or after an external terminal transition and was
        ignored as late.
        """
        with self._lock:
            if self._state is not AttemptState.PENDING or generation != self._generation:
                self._record_late(
                    generation, kind="stale_generation" if generation != self._generation else "terminal", error=error
                )
                return False
            logger.debug("Attempt %s of %s failed: %r", generation, self.name, error)
            return True

    def cancel(self, reason: str | None = None) -> bool:
        """Terminate the call as cancelled (e.g. caller cancellation).

        Returns ``True`` iff this call performed the terminal transition.
        """
        return self._terminate(AttemptState.CANCELLED, reason)

    def timeout(self, reason: str | None = None) -> bool:
        """Terminate the call as timed out.

        Returns ``True`` iff this call performed the terminal transition.
        """
        return self._terminate(AttemptState.TIMED_OUT, reason)

    def _terminate(self, state: AttemptState, reason: str | None) -> bool:
        with self._lock:
            if self._state in TERMINAL_STATES:
                return False
            self._state = state
            self._reason = reason or state.value
            self._terminal_event.set()
            logger.info("Call guard %s terminal: %s (%s)", self.name, state.value, self._reason)
            return True

    def _settle(
        self,
        generation: int,
        *,
        state: AttemptState,
        result: Any = _UNSET,
        error: BaseException | None = None,
    ) -> bool:
        with self._lock:
            if self._state in TERMINAL_STATES:
                self._record_late(generation, kind="terminal", result=result, error=error)
                return False
            if generation != self._generation:
                self._record_late(generation, kind="stale_generation", result=result, error=error)
                return False

            self._state = state
            self._settled_generation = generation
            if state is AttemptState.SUCCEEDED:
                self._result = result
            else:
                self._error = error
            self._terminal_event.set()
            return True

    def _record_late(
        self,
        generation: int,
        *,
        kind: str,
        result: Any = _UNSET,
        error: BaseException | None = None,
    ) -> None:
        record = LateSubmission(
            generation=generation,
            current_generation=self._generation,
            state=self._state,
            kind=kind,
            result=result,
            error=error,
        )
        self.late_submissions.append(record)
        logger.debug(
            "Rejected late submission for guard %s: gen=%s current=%s state=%s kind=%s",
            self.name,
            generation,
            self._generation,
            self._state.value,
            kind,
        )

    def raise_if_late(self, generation: int) -> None:
        """Raise :class:`LateAttemptError` if ``generation`` cannot settle."""
        with self._lock:
            if self._state in TERMINAL_STATES:
                raise LateAttemptError(
                    f"Attempt {generation} is late: call {self.name} already {self._state.value}",
                    generation=generation,
                    current_generation=self._generation,
                    state=self._state,
                    kind="terminal",
                )
            if generation != self._generation:
                raise LateAttemptError(
                    f"Attempt {generation} is stale: current generation is {self._generation}",
                    generation=generation,
                    current_generation=self._generation,
                    state=self._state,
                    kind="stale_generation",
                )

    def __repr__(self) -> str:
        return (
            f"AttemptGuard(name={self.name!r}, state={self._state.value}, "
            f"generation={self._generation}, late={len(self.late_submissions)})"
        )


#: Concise alias used by call sites that think in terms of the generation epoch.
AttemptGeneration = AttemptGuard
CallTerminal = AttemptGuard
GenerationGuard = AttemptGuard


def _default_backoff(attempt: int, error: BaseException) -> float:
    """Exponential backoff honoring a provider ``retry_after`` hint when present."""
    retry_after = getattr(error, "retry_after", None)
    if isinstance(retry_after, (int, float)) and retry_after >= 0:
        return float(retry_after)
    return min(0.5 * (2 ** max(attempt - 1, 0)), 8.0)


def _terminal_error(guard: AttemptGuard) -> BaseException:
    if guard.state is AttemptState.CANCELLED:
        return AttemptCancelledError(f"Call {guard.name} was cancelled: {guard.reason}")
    if guard.state is AttemptState.TIMED_OUT:
        return AttemptTimeoutError(f"Call {guard.name} timed out: {guard.reason}")
    if guard.error is not None:
        return guard.error
    return AttemptCancelledError(f"Call {guard.name} terminated in state {guard.state.value}")


def run_with_attempts(
    call: Callable[..., T],
    *args: Any,
    max_attempts: int = 3,
    classifier: Callable[[BaseException], bool] | None = None,
    backoff: Callable[[int, BaseException], float] | None = _default_backoff,
    sleep: Callable[[float], None] = time.sleep,
    timeout: float | None = None,
    cancel_event: threading.Event | None = None,
    guard: AttemptGuard[T] | None = None,
    name: str | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    **kwargs: Any,
) -> T:
    """Run ``call(*args, **kwargs)`` with generation-guarded, classified retries.

    Guarantees:

    * Each attempt receives a fresh :class:`AttemptGuard` generation; a result
      is returned only when its submission wins the guard's unique terminal
      success.
    * A failure triggers another attempt only when
      :func:`classify_attempt_error` marks it retryable and ``max_attempts``
      has not been exhausted. Non-retryable errors propagate immediately.
    * A set ``cancel_event`` or an elapsed ``timeout`` terminalizes the guard.
      A watchdog flips the guard at the deadline so an in-flight attempt that
      returns afterwards has its result rejected as late; the runner then
      raises :class:`AttemptCancelledError` / :class:`AttemptTimeoutError`.

    The returned object is the exact result of the successful ``call``; no
    result wrapper or history record is introduced.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    guard = guard or AttemptGuard(name=name)

    deadline = time.monotonic() + timeout if timeout is not None and timeout > 0 else None
    watchdog: threading.Timer | None = None
    if deadline is not None:
        remaining = max(deadline - time.monotonic(), 0.0)

        def _on_deadline() -> None:
            guard.timeout(f"deadline of {timeout}s exceeded")

        watchdog = threading.Timer(remaining, _on_deadline)
        watchdog.daemon = True
        watchdog.start()

    watcher: threading.Thread | None = None
    watcher_stop: threading.Event | None = None
    if cancel_event is not None:
        watcher_stop = threading.Event()

        def _watch_cancel() -> None:
            while not watcher_stop.wait(0.05):
                if cancel_event.is_set():
                    guard.cancel("cancel_event was set")
                    return

        watcher = threading.Thread(target=_watch_cancel, name=f"attempt-guard-cancel-{guard.name}", daemon=True)
        watcher.start()

    try:
        for attempt in range(1, max_attempts + 1):
            if guard.terminal:
                raise _terminal_error(guard)
            if cancel_event is not None and cancel_event.is_set():
                guard.cancel("cancel_event was set")
                raise _terminal_error(guard)
            if deadline is not None and time.monotonic() >= deadline:
                guard.timeout(f"deadline of {timeout}s exceeded")
                raise _terminal_error(guard)

            generation = guard.begin_attempt()
            try:
                result = call(*args, **kwargs)
            except BaseException as exc:
                kind = classify_attempt_error(exc, classifier)
                if kind is ErrorClass.CANCELLATION:
                    guard.cancel(repr(exc))
                    raise

                guard.record_attempt_error(generation, exc)
                if guard.terminal:
                    # An external cancel/timeout landed while the attempt ran.
                    raise _terminal_error(guard)

                if kind is ErrorClass.NON_RETRYABLE or attempt >= max_attempts:
                    guard.fail(generation, exc)
                    raise

                delay = backoff(attempt, exc) if backoff is not None else 0.0
                if on_retry is not None:
                    on_retry(attempt, exc, delay)
                if delay > 0:
                    if cancel_event is not None:
                        if cancel_event.wait(delay):
                            guard.cancel("cancel_event was set during backoff")
                            raise _terminal_error(guard)
                    elif deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            guard.timeout(f"deadline of {timeout}s exceeded")
                            raise _terminal_error(guard)
                        sleep(min(delay, remaining))
                    else:
                        sleep(delay)
                continue

            if guard.accept_result(generation, result):
                return result
            # The guard was terminalized concurrently (cancel/timeout) or the
            # generation was superseded; this is a late result and must not win.
            raise _terminal_error(guard)

        # Unreachable: the loop either returns or raises on the last attempt.
        raise AttemptCancelledError(f"Call {guard.name} did not settle")
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if watcher_stop is not None:
            watcher_stop.set()


#: Functional alias matching the "retry call" vocabulary.
retry_call = run_with_attempts


async def arun_with_attempts(
    call: Callable[..., Any],
    *args: Any,
    max_attempts: int = 3,
    classifier: Callable[[BaseException], bool] | None = None,
    backoff: Callable[[int, BaseException], float] | None = _default_backoff,
    timeout: float | None = None,
    guard: AttemptGuard[T] | None = None,
    name: str | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    **kwargs: Any,
) -> T:
    """Async counterpart of :func:`run_with_attempts`.

    Cooperative task cancellation (``asyncio.CancelledError``) terminalizes the
    guard as cancelled and is re-raised immediately. A per-attempt ``timeout``
    maps to a :class:`AttemptState.TIMED_OUT` terminal state; only classified
    retryable failures are retried.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    guard = guard or AttemptGuard(name=name)

    for attempt in range(1, max_attempts + 1):
        if guard.terminal:
            raise _terminal_error(guard)

        generation = guard.begin_attempt()
        try:
            if timeout is not None and timeout > 0:
                result = await asyncio.wait_for(call(*args, **kwargs), timeout=timeout)
            else:
                result = await call(*args, **kwargs)
        except asyncio.CancelledError:
            guard.cancel("asyncio task was cancelled")
            raise
        except TimeoutError as exc:
            # asyncio.wait_for raises the builtin TimeoutError on deadline.
            guard.timeout(f"attempt {attempt} exceeded {timeout}s")
            raise AttemptTimeoutError(f"Call {guard.name} timed out after {timeout}s") from exc
        except BaseException as exc:
            kind = classify_attempt_error(exc, classifier)
            if kind is ErrorClass.CANCELLATION:
                guard.cancel(repr(exc))
                raise

            guard.record_attempt_error(generation, exc)
            if kind is ErrorClass.NON_RETRYABLE or attempt >= max_attempts:
                guard.fail(generation, exc)
                raise

            delay = backoff(attempt, exc) if backoff is not None else 0.0
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            if delay > 0:
                await asyncio.sleep(delay)
            continue

        if guard.accept_result(generation, result):
            return result
        raise _terminal_error(guard)

    raise AttemptCancelledError(f"Call {guard.name} did not settle")


aretry_call = arun_with_attempts

# ---------------------------------------------------------------------------
# Naming aliases for the same mechanism (the spec refers to "attempt
# generations", a "unique terminal state" and "late results" under several
# equivalent names).
# ---------------------------------------------------------------------------

TerminalState = AttemptState
LateResultError = LateAttemptError
CallGuard = AttemptGuard
AttemptTracker = AttemptGuard
CallGeneration = AttemptGuard

retry_with_attempts = run_with_attempts
aretry_with_attempts = arun_with_attempts
guarded_call = run_with_attempts
aguarded_call = arun_with_attempts
classify_retryable_error = is_retryable_attempt_error
