# NFL forecast research source

This source export includes player and game forecast code, evaluation routines,
paper-result readers and desktop presentation code. Its offline example uses
generated counts to show team workload conservation and a forecast score.

The offline check passed from a fresh unpack: 30 named checks, 54 disabled
launch commands and 197 Python files compiling. Symlink checks were skipped
because the host could not create a symlink. See `VALIDATION.md`.

Use Python 3.14 in a new folder:

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or
`source .venv/bin/activate` on macOS/Linux, then run:

```sh
python -m pip install -r requirements-demo.txt
python demo.py
python check.py
```

Expected demo output is JSON with `synthetic: true`, conserved team counts, zero counts
for an inactive player and an illustrative CRPS of 0.5. It blocks network and
subprocess operations. It reads no dataset, credential or fitted model.

`scripts/forecast_research` contains workload and joint-outcome research.
`scripts/forecast_v2` contains features, scoring and evidence readers.
`scripts/game_research` contains game research. `gui`, `gui_desktop` and
`paper_experiments` retain the associated presentation and paper-result source.
Market prices remain separate from the forecast feature allowlist.

Operational script and desktop launch commands stop before imports. The retained
library code is available for inspection; importing it directly can expose its
original source-access, account and fitting functions. The public demo is the
supported runnable path. Do not supply credentials or private data to this copy.

The focused check covers count conservation, invalid scoring inputs, paired-game
alignment, artifact containment/hash drift, and disabled launch commands. It
compiles the published Python sources. Symlink checks report a skip if the host
cannot create symlinks. Verification details are in `VALIDATION.md`.

No collection, training, forecast refresh, GUI session, account operation or
real-money action was executed for this export. Optional dependencies and the
original operational suites were not installed or certified. Original dependency
files are retained as source records; use `requirements-demo.txt` for the example.
Generated results provide no evidence of forecasting improvement or profitability.

`PROVENANCE.json` identifies the retained source and export edits. Private data,
runtime environments, internal receipts, deployment automation and alternate
worktree snapshots are excluded. The private audit records their dispositions.

This is a proprietary source export under the owner-authorized all-rights-reserved
notice in `LICENSES.md`. It grants no open-source license.
