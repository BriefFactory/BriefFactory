"""Deterministic synthetic limiter check; no client, requests or real sleeps."""
from unittest.mock import patch
import rate_limit

def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid input was accepted')

with patch.object(rate_limit.time, 'sleep', side_effect=AssertionError('Unexpected wait')):
    for invalid in (0, -1, True, False, None, 'bad', 'NaN', 'Infinity', '-Infinity'):
        rejects(lambda: rate_limit.TokenBucket(invalid))
        if invalid is not None:
            rejects(lambda: rate_limit.TokenBucket(2, capacity=invalid))
        bucket = rate_limit.TokenBucket(2, capacity=1)
        rejects(lambda: bucket.acquire(invalid))
        assert bucket.tokens == 1
    rejects(lambda: rate_limit.TokenBucket(2, capacity=.5).acquire())

current = [0.0]
waits = []
def advance(seconds):
    waits.append(seconds)
    current[0] += seconds
with patch.object(rate_limit.time, 'monotonic', side_effect=lambda: current[0]), patch.object(rate_limit.time, 'sleep', side_effect=advance):
    bucket = rate_limit.TokenBucket(2, capacity=1)
    bucket.acquire()
    bucket.acquire()
    assert waits == [.5] and bucket.tokens == 0
    current[0] += 100
    bucket.acquire(.5)
    assert bucket.tokens == .5
print('PASS: invalid/oversized requests fail without waiting; valid refill and capacity bound retained. No client/network/real sleep.')
