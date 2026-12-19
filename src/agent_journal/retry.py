"""Retry policy: exponential backoff with full jitter."""
from __future__ import annotations

import random
from dataclasses import dataclass, field


class FatalError(Exception):
    """Raise from a step to fail it at once, with no further retries."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_delay: float = 0.5
    multiplier: float = 2.0
    max_delay: float = 30.0
    jitter: bool = True
    # Exceptions that are never retried. FatalError is always in this set.
    fatal: tuple[type[BaseException], ...] = field(default=(ValueError, TypeError, KeyError))

    def __post_init__(self):
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def is_retryable(self, exc: BaseException) -> bool:
        return not isinstance(exc, (FatalError, *self.fatal))

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        """Seconds to wait after the given failed attempt (1-based)."""
        base = min(self.max_delay, self.initial_delay * self.multiplier ** (attempt - 1))
        if not self.jitter:
            return base
        return (rng or random).uniform(0, base)


NO_RETRY = RetryPolicy(max_attempts=1)
