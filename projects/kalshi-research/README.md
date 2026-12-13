# Kalshi export observer

Read local JSON status exports and project a bounded set of fields for a display.
The adapters keep independent paper books separate and preserve missing, stale,
errored and retrospective results as distinct states.

This repository contains the reviewed observer adapters from a larger research
workspace. It includes no strategy runner, account connection or trading client.
The desktop renderer and the broader research applications remain outside this
release. See [COVERAGE.md](COVERAGE.md) for the exact scope and check limits.

Use Python 3.11 or later. The code uses the standard library and needs no install
step. The recorded native checks used Python 3.14 on Windows.

From the repository root, run the disposable example:

```console
python -B examples/observer_demo.py
```

It creates synthetic JSON in a temporary folder, reads two independent books,
checks a missing source and verifies that the input file stayed unchanged. Its
cash and net figures are fixtures. They describe no actual research performance.

The modules live in `apps/bot_command_center`. `telemetry.read_export(path)` reads
one UTF-8 JSON object with a 64 MiB byte limit, a 64-container nesting limit and
finite numbers. `telemetry.read_bot(spec, now)` projects a status export;
`perp_exports` and `project_updates` supply display normalization and messages.
The default source directory is the module's `sample-exports` folder. An explicit
`KALSHI_EXPORTS_ROOT` environment variable selects another export root at import
time. `snapshot()` uses the retained sixteen-entry example fleet and a five-second
cache; custom applications can call `read_bot` with their own five-field tuple as
the example does.

Heartbeats older than 120 seconds become stale. A fresh file does not establish
worker liveness. Allowed string fields can contain source-supplied text: this is
a display adapter, not a private-data anonymizer. The JSON limits bound accepted
input bytes and nesting; they do not impose a process memory cap. Time labels
use Eastern time when system timezone data is present and explicitly labeled UTC
when it is absent.

The included tests use disposable fixtures. To run the current suite yourself:

```console
python -B -m unittest discover -s apps/bot_command_center -p "test_*.py" -v
```

The original check ran 39 cases: 38 passed and one exposed a missing explicit
depth limit. After repair, that failing case and two new depth-boundary cases
passed. The current complete suite was not rerun. A separate clean-folder check
covers the published example; its result is recorded in `COVERAGE.md`.

The source carries a proprietary/all-rights-reserved publication notice, not an
open-source grant. [NOTICE.md](NOTICE.md) records source attribution and its limits.
