"""Compatibility/import-path alias for :mod:`dspy.utils.attempt_guard`.

The guard is the canonical implementation; this module exists so callers and
tests can import the attempt-generation/terminal-state coordinator under the
``call_guard`` name as well.
"""

from dspy.utils.attempt_guard import (
    AttemptCancelledError,
    AttemptGuard,
    AttemptState,
    AttemptTimeoutError,
    ErrorClass,
    LateAttemptError,
    LateSubmission,
    aretry_call,
    arun_with_attempts,
    classify_attempt_error,
    classify_error,
    is_classifiable_error,
    is_retryable_attempt_error,
    retry_call,
    run_with_attempts,
)

__all__ = [
    "AttemptGuard",
    "AttemptState",
    "AttemptCancelledError",
    "AttemptTimeoutError",
    "LateAttemptError",
    "LateSubmission",
    "ErrorClass",
    "classify_attempt_error",
    "classify_error",
    "is_retryable_attempt_error",
    "is_classifiable_error",
    "run_with_attempts",
    "arun_with_attempts",
    "retry_call",
    "aretry_call",
]
