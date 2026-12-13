"""Naive chronological passing-yards baseline. Labels only; no market features."""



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

from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

from box_score_baseline import HOLDOUT_SEASON, SHRINK_K, PRIOR_GAMES, chronological_baseline, metrics  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--holdout-season", type=int, default=HOLDOUT_SEASON)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    source = root / "data" / "canonical" / "passing-yards-outcomes.parquet"
    assert_lane06_write_allowed(source, root=root)
    outcomes = pd.read_parquet(source)
    baseline = chronological_baseline(outcomes)

    out = root / "data" / "processed" / "passing-yards-baseline.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        "game_id",
        "season",
        "week",
        "kickoff_utc",
        "player_id",
        "display_name",
        "team",
        "official_outcome",
        "prior_n",
        "prior_5_mean",
        "league_mean_prior",
        "predicted_mean",
        "predicted_p_over",
        "market_line",
        "baseline_status",
        "prop_family",
        "participation_flag",
    ]
    baseline[keep].to_parquet(out, index=False)

    holdout = baseline.loc[baseline["season"] == args.holdout_season]
    train = baseline.loc[baseline["season"] < args.holdout_season]
    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    report = {
        "prop_family": "passing_yards",
        "retrieved_at_utc": retrieved_at,
        "shrink_k": SHRINK_K,
        "prior_games": PRIOR_GAMES,
        "holdout_season": args.holdout_season,
        "played_rows": int(len(baseline)),
        "insufficient_history": int((baseline["baseline_status"] == "INSUFFICIENT_HISTORY").sum()),
        "train_before_holdout": metrics(train),
        "holdout": metrics(holdout),
        "missing_from_box_scored": False,
        "market_line_used_as_feature": False,
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "note": "Research baseline only. Not a betting evaluation. Negative yards exist; mean/MAE used instead of Poisson.",
    }
    report_path = root / "reports" / "passing-yards-baseline.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(json.dumps({"ok": True, "holdout": report["holdout"], "output": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
