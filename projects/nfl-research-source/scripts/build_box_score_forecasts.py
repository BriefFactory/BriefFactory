"""Naive box-score forecasts for Wave-1 families. Research only. No market features."""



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

from box_score_baseline import (  # noqa: E402
    ATTEMPT_BINS,
    BINARY_FAMILIES,
    FORECAST_POSITIONS,
    HOLDOUT_SEASON,
    PRIOR_GAMES,
    SHRINK_K,
    attach_attempts,
    chronological_baseline,
    error_slices,
    metrics,
    volume_ypa_passing,
)
from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from nfl_inactives import apply_pregame_inactives  # noqa: E402
from prop_families import PROGRAM_FAMILIES  # noqa: E402

KEEP = [
    "prop_family",
    "game_id",
    "season",
    "week",
    "season_type",
    "kickoff_utc",
    "player_id",
    "display_name",
    "team",
    "position",
    "official_outcome",
    "prior_n",
    "prior_5_mean",
    "league_mean_prior",
    "predicted_mean",
    "predicted_mean_last5",
    "predicted_attempts",
    "predicted_ypa",
    "predicted_p_over",
    "market_line",
    "method",
    "baseline_status",
    "participation_flag",
    "void_reason",
    "inactive_as_of_utc",
]


def universe(outcomes: pd.DataFrame, family: str) -> pd.DataFrame:
    allowed = FORECAST_POSITIONS.get(family)
    work = outcomes.loc[outcomes["prop_family"] == family].copy()
    if allowed is not None and "position" in work.columns:
        work = work.loc[work["position"].astype("string").str.upper().isin(allowed)].copy()
    return work


def passing_forecast(rows: pd.DataFrame, outcomes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    last5 = chronological_baseline(rows, prop_family="passing_yards")
    with_att = attach_attempts(rows, outcomes)
    volume = volume_ypa_passing(with_att)
    compare = last5[["game_id", "player_id", "predicted_mean", "prior_5_mean", "league_mean_prior"]].rename(
        columns={"predicted_mean": "predicted_mean_last5"}
    )
    forecast = volume.merge(compare, on=["game_id", "player_id"], how="left")
    return forecast, {
        "primary_method": "attempts_x_ypa",
        "comparison_method": "prior_5_shrunk_to_league_mean",
        "ypa_history": "prior_games_with_attempts_ge_15",
        "full_game_attempts": 15,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--holdout-season", type=int, default=HOLDOUT_SEASON)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    source = root / "data" / "canonical" / "player-prop-outcomes.parquet"
    if not source.exists():
        raise FileNotFoundError(f"missing {source}")
    outcomes = pd.read_parquet(source)

    inactives_path = root / "data" / "canonical" / "nfl-inactives.parquet"
    inactives = pd.read_parquet(inactives_path) if inactives_path.exists() else pd.DataFrame()

    frames: list[pd.DataFrame] = []
    family_reports: dict[str, object] = {}
    for code, spec in PROGRAM_FAMILIES.items():
        if spec.wave != 1:
            continue
        rows = universe(outcomes, code)
        if rows.empty:
            family_reports[code] = {"n": 0, "skipped": "empty_universe"}
            continue
        extra_meta: dict[str, object] = {}
        if code == "passing_yards":
            forecast, extra_meta = passing_forecast(rows, outcomes)
        else:
            forecast = chronological_baseline(rows, prop_family=code)
            forecast["predicted_mean_last5"] = forecast["predicted_mean"]
            forecast["predicted_attempts"] = pd.NA
            forecast["predicted_ypa"] = pd.NA
        forecast = forecast.reset_index(drop=True)
        forecast = apply_pregame_inactives(forecast, inactives)
        kind = "binary" if code in BINARY_FAMILIES else "count"
        holdout = forecast.loc[forecast["season"] == args.holdout_season]
        train = forecast.loc[forecast["season"] < args.holdout_season]
        family_reports[code] = {
            "plain_name": spec.plain_name,
            "kind": kind,
            "positions": sorted(FORECAST_POSITIONS.get(code, frozenset())),
            "played_rows": int(len(forecast)),
            "insufficient_history": int((forecast["baseline_status"] == "INSUFFICIENT_HISTORY").sum()),
            "inactive_voids": int((forecast["baseline_status"] == "INACTIVE").sum()),
            "holdout_inactive_voids": int((holdout["baseline_status"] == "INACTIVE").sum()),
            "train_before_holdout": metrics(train, kind=kind),
            "holdout": metrics(holdout, kind=kind),
        }
        family_reports[code].update(extra_meta)
        if code == "passing_yards":
            holdout_att = attach_attempts(holdout, outcomes)
            family_reports[code]["holdout_by_attempts"] = error_slices(
                holdout_att,
                holdout_att["attempts"],
                ATTEMPT_BINS,
            )
            last5_holdout = holdout.copy()
            if "predicted_mean_last5" in last5_holdout.columns:
                last5_holdout["predicted_mean"] = last5_holdout["predicted_mean_last5"]
                last5_holdout = last5_holdout.loc[last5_holdout["baseline_status"] == "OK"]
                family_reports[code]["holdout_last5_yards_comparison"] = metrics(last5_holdout, kind="count")
                last5_att = attach_attempts(last5_holdout, outcomes)
                family_reports[code]["holdout_last5_by_attempts"] = error_slices(
                    last5_att,
                    last5_att["attempts"],
                    ATTEMPT_BINS,
                )
        frames.append(forecast)

    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = root / "data" / "processed" / "box-score-forecasts.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    for col in KEEP:
        if col not in table.columns:
            table[col] = pd.NA
    table[KEEP].to_parquet(out, index=False)

    report = {
        "retrieved_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "shrink_k": SHRINK_K,
        "prior_games": PRIOR_GAMES,
        "holdout_season": args.holdout_season,
        "passing_yards_method": "attempts_x_ypa",
        "other_families_method": "prior_5_shrunk_to_league_mean",
        "market_line_used_as_feature": False,
        "depth_chart_used_as_feature": False,
        "inactives_used_as_feature": False,
        "inactives_used_as_pregame_void": bool(not inactives.empty),
        "played_backtest_inactive_voids_note": (
            "Historical rows are PLAYED box scores. Listed inactives almost never "
            "appear there, so holdout MAE will not drop from the inactive list. "
            "The list is for a pregame candidate set: skip people who will not play. "
            "Not being listed is not a starter."
        ),
        "inactives_path": (
            str(inactives_path.relative_to(root)).replace("\\", "/") if inactives_path.exists() else None
        ),
        "usable_as_pregame_starter": False,
        "missing_from_box_scored": False,
        "training_feature_prices": False,
        "edge_claim_allowed": False,
        "families": family_reports,
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "note": (
            "Research forecast only. Passing yards = predicted attempts × predicted YPA "
            "from prior 15+ throw games. Other families stay last-5 shrunk to league mean. "
            "Proven NFL.com inactives with datePublished before kickoff void the guess; "
            "absence from the list is not a starter. Sunday packages only. Not a betting evaluation."
        ),
    }
    report_path = root / "reports" / "box-score-forecasts-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    holdouts = {
        code: payload.get("holdout")  # type: ignore[union-attr]
        for code, payload in family_reports.items()
        if isinstance(payload, dict)
    }
    print(json.dumps({"ok": True, "holdout": holdouts, "output": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
