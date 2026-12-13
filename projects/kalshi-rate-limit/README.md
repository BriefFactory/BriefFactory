# Token-bucket input validation

A standalone copy of the project's token-bucket helper, with checks for invalid
configuration and acquisition requests. It imports only Python's standard library
and has no API client, credentials or network connection.

Rates, capacities and requested token amounts must be finite and positive.
Requests above capacity fail immediately. This prevents an impossible request
from waiting forever and a negative request from creating token credit. The
original minimum effective rate of 0.1 tokens per second remains unchanged.

Use Python 3.11 or later. Run the deterministic check from this directory:

```console
python -B check_rate_limit.py
```

The check passed in a fresh folder on Windows Python 3.14. It rejects invalid and
oversized requests without sleeping, then exercises refill and the capacity bound
with a fake clock. No client was imported, no real waits or requests occurred,
and no earlier tests were repeated. This does not establish concurrent throughput,
fairness, provider admission or financial workflow readiness.

The canonical helper and its client remain unchanged. Source attribution and
the original project's license declaration are recorded in `SOURCE_NOTICE.md`.
