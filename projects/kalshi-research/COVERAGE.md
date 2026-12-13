# Release coverage

The release contains three reviewed modules, three adapted original test files,
one new boundary test file and one new synthetic example:

| File | Review and changes |
| --- | --- |
| `apps/bot_command_center/telemetry.py` | Bounded actual reads, explicit nesting limit, finite-number validation, collection guards and a sample-only default path. |
| `apps/bot_command_center/project_updates.py` | Reviewed message projection; labeled UTC fallback when system timezone data is absent. |
| `apps/bot_command_center/perp_exports.py` | Reviewed normalization; original code retained. |
| `apps/bot_command_center/test_observer.py` | Original synthetic checks retained; private host path replaced with a synthetic path. |
| `apps/bot_command_center/test_project_updates.py` | Original synthetic checks retained; fixture timezone made deterministic. |
| `apps/bot_command_center/test_perp_observer.py` | Original synthetic checks retained unchanged. |
| `apps/bot_command_center/test_export_boundaries.py` | New malformed-input, actual-byte-limit, timezone and depth checks. |
| `examples/observer_demo.py` | New disposable example and clean-folder integration check. |

The original check had 38 passes and one depth-limit failure. The repaired case
and two added depth cases passed in a second check. Those checks used pinned
source copies, empty export roots and a network-denying audit hook under a finite
native process job. The second check peaked at 93,691,904 job bytes and completed
in 0.343 seconds; these measurements describe that small synthetic workload.

The clean-folder example passed with the complete twelve-file release copied to
a new directory. It reported separate candidate/control books, an unavailable
missing source and unchanged fixture bytes. All twelve original input hashes
remained unchanged after execution. The finite native job exited with code 0,
drained both processes, peaked at 93,523,968 job bytes and took 0.374 seconds.
No earlier unittest cases were repeated. This documentation was then updated to
record the observed result; executable files retain their checked hashes.

The following remain outside this release and are not claimed reviewed:

- Native Qt/QML rendering, build packaging and Android applications.
- Other research, strategy, collection and runtime applications and their variants.
- Protected frozen checkouts and their experiment inputs.
- Private datasets, paper books, source observations, evidence, logs and host automation.
- Dependency environments, generated build output and private operational documents.

The broader source inventory and its unfinished review stay in private custody.
This release does not audit all nested applications or distinct source groups.
No GUI build, market-data run, model fit, live API call or financial execution was
performed for this export. Canonical applications remain unchanged.
