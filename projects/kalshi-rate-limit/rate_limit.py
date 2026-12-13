"""Token-bucket rate limiter."""

from __future__ import annotations

import threading
import time
import math


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be finite and positive')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be finite and positive') from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


class TokenBucket:
    def __init__(self, rate: float, *, capacity: float | None = None) -> None:
        self.rate = max(0.1, _positive(rate, 'rate'))
        self.capacity = _positive(capacity if capacity is not None else max(1.0, self.rate), 'capacity')
        self.tokens = self.capacity
        self.updated = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> None:
        tokens = _positive(tokens, 'tokens')
        if tokens > self.capacity:
            raise ValueError('tokens exceed bucket capacity')
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self.updated
                self.updated = now
                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
                if self.tokens >= tokens:
                    self.tokens -= tokens
                    return
                need = tokens - self.tokens
                wait = need / self.rate
            time.sleep(min(wait, 1.0))
