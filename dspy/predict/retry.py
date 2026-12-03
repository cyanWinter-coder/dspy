from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from dspy.primitives.module import Module
from dspy.utils.attempt_guard import (
    AttemptGuard,
    arun_with_attempts,
    run_with_attempts,
)

__all__ = ["Retry"]


class Retry(Module):
    """Guard a module (agent, predictor or refinement loop) with generation-aware retries.

    Each call runs ``module`` through
    :func:`dspy.utils.attempt_guard.run_with_attempts`: every attempt mints a
    monotonic generation, exactly one outcome settles the call's unique
    terminal state, and another attempt is scheduled only when the failure is
    classified as retryable (transient LM/transport errors by default; pass
    ``classifier`` to override). A ``cancel_event`` or ``timeout`` terminates
    the guard so a still-running attempt's late result is rejected instead of
    overwriting the settled prediction.

    The wrapped module's own return value (typically a :class:`dspy.Prediction`)
    is returned unchanged; signatures, LM parameter history and success result
    structures are untouched.

    Args:
        module: The DSPy module to invoke with guarded retries.
        max_attempts: Maximum number of attempts including the first.
        classifier: Optional ``Exception -> bool`` retryability predicate.
            Defaults to DSPy's LM error taxonomy (:func:`dspy.is_retryable_lm_error`).
        timeout: Optional per-call deadline in seconds.
        cancel_event: Optional ``threading.Event``; setting it cancels the call.
        backoff: Optional ``(attempt, error) -> delay_seconds`` retry wait policy.
        guard: Optional pre-created :class:`AttemptGuard` for external coordination.
    """

    def __init__(
        self,
        module: Module,
        *,
        max_attempts: int = 3,
        classifier: Callable[[BaseException], bool] | None = None,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        backoff: Callable[[int, BaseException], float] | None = None,
        guard: AttemptGuard[Any] | None = None,
    ):
        super().__init__()
        self.module = module
        self.max_attempts = max_attempts
        self.classifier = classifier
        self.timeout = timeout
        self.cancel_event = cancel_event
        self.backoff = backoff
        self.guard = guard

    def _guard_name(self) -> str:
        return f"retry:{type(self.module).__name__}"

    def forward(self, **kwargs: Any) -> Any:
        return run_with_attempts(
            lambda: self.module(**kwargs),
            max_attempts=self.max_attempts,
            classifier=self.classifier,
            backoff=self.backoff,
            timeout=self.timeout,
            cancel_event=self.cancel_event,
            guard=self.guard,
            name=self._guard_name(),
        )

    async def aforward(self, **kwargs: Any) -> Any:
        return await arun_with_attempts(
            lambda: self.module.acall(**kwargs),
            max_attempts=self.max_attempts,
            classifier=self.classifier,
            backoff=self.backoff,
            timeout=self.timeout,
            guard=self.guard,
            name=self._guard_name(),
        )
