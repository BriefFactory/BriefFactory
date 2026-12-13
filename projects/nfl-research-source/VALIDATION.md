# Verification record

Runtime status: **PASS, with one symlink-test skip**.

On 2026-12-13 the existing Ops executor ran `check.py` once from a fresh unpack
of the preserved source archive. The check invoked `demo.main()` in the same
process; the standalone demo command was not run separately.

The output recorded 30 named checks, 54 disabled operational entrypoints refusing
execution and 197 Python files compiling. The checks exercised generated team
count conservation, inactive-player support, invalid allocation/scoring inputs,
paired-game alignment, manifest traversal/hash drift and socket refusal.

Symlink creation raised `OSError` on the host, so the linked-artifact and linked-
manifest negative checks were skipped. Those branches are not runtime-qualified.

The check used Python 3.14.6, NumPy 2.5.2 and pandas 3.0.5 already installed in the
execution environment. A clean dependency installation was not tested. The native
profile capped memory at 512 MiB and active execution at one CPU and one process,
with a 120-second deadline and existing shared resource admission. The guard
recorded 5.281 seconds, peak Job memory of 79,273,984 bytes (75.6 MiB), exit 0,
empty stderr, zero remaining processes and released leases. Job accounting
recorded two cumulative process entries; the active-process limit was one.
The attachment recorded a PID and timestamp but no child birth FILETIME, which
remains unknown. No passing check was repeated to fill that gap.

The final export's 197 Python file hashes match the tested unpacked files.
Subsequent changes are documentation, provenance and the proprietary notice.
The earlier admission refusal and original archive are retained privately.

Manual review covered critical callers, entrypoints and trust boundaries; all
retained source also received per-file structural review. This does not establish
exhaustive manual semantic review or correctness of every retained workflow.
No collection, training, forecast refresh, GUI session, account operation,
original operational suite or real-data evaluation ran. The result supplies no
evidence of forecast improvement, prospective qualification or profitability.
