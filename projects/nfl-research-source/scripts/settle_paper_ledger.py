"""Settle persistent paper ledger against ESPN final box scores."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from paper_ledger import (  # noqa: E402
    HISTORY_PARQUET,
    LEDGER_CSV,
    LEDGER_JSON,
    ensure_fill_keys,
    ledger_summary,
    load_history,
    merge_new_fills,
    seed_history_from_freezes,
    settle_game_rows,
    write_ledger_artifacts,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument(
        "--seed-freezes",
        action="store_true",
        help="Recover wiped OPEN fills from paper-opening-freeze ledger copies",
    )
    parser.add_argument("--grace-hours", type=float, default=3.5)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    history = load_history(root)
    if args.seed_freezes or history.empty:
        history = seed_history_from_freezes(root, history)

    # Also merge current latest ledger if present (may only be MNF+season).
    latest = root / LEDGER_CSV
    if latest.is_file():
        try:
            cur = ensure_fill_keys(pd.read_csv(latest))
            history = merge_new_fills(history, cur)
        except Exception:
            pass

    assert_lane06_write_allowed(root / HISTORY_PARQUET, root=root)
    settled, settle_meta = settle_game_rows(history, grace_hours=args.grace_hours)
    summary = ledger_summary(
        settled,
        extra={
            "ok": True,
            "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            **settle_meta,
        },
    )
    write_ledger_artifacts(root, settled, summary)
    print(json.dumps({"ok": True, **{k: summary[k] for k in (
        "n_rows", "n_open", "n_settled", "n_void", "pnl_usd",
        "n_settled_now", "n_void_now", "n_reopened_void", "n_espn_players",
    ) if k in summary}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
