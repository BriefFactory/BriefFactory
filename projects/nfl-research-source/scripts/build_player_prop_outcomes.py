"""Build PLAYED box-score labels for every Wave-1 prop family. Lane 06 only.

Does not invent 0-yard DNPs. Does not use odds columns. Not a forecast.
"""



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

from build_passing_yards_outcomes import (  # noqa: E402
    _col,
    _require,
    latest_capture,
    load_games,
    load_week_stats,
)
from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from prop_families import PROGRAM_FAMILIES, FamilySpec  # noqa: E402

SEASON_TYPES = ("REG", "POST")


def numeric_series(stats: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    found = _col(stats, names)
    if found is None:
        return pd.Series(pd.NA, index=stats.index, dtype="Float64")
    return pd.to_numeric(stats[found], errors="coerce")


def family_outcome(stats: pd.DataFrame, spec: FamilySpec) -> pd.Series:
    if spec.derived == "rush_rec_st_td":
        rush = numeric_series(stats, ("rushing_tds",))
        rec = numeric_series(stats, ("receiving_tds",))
        special = numeric_series(stats, ("special_teams_tds",))
        total = rush.fillna(0) + rec.fillna(0) + special.fillna(0)
        present = rush.notna() | rec.notna() | special.notna()
        out = pd.Series(pd.NA, index=stats.index, dtype="Float64")
        out.loc[present] = (total.loc[present] >= 1).astype(float)
        return out
    if spec.derived == "rush_plus_rec_yards":
        rush = numeric_series(stats, ("rushing_yards",))
        rec = numeric_series(stats, ("receiving_yards",))
        present = rush.notna() | rec.notna()
        out = pd.Series(pd.NA, index=stats.index, dtype="Float64")
        out.loc[present] = rush.fillna(0).loc[present] + rec.fillna(0).loc[present]
        return out
    if spec.nflverse_column is None:
        raise ValueError(f"{spec.code} has no nflverse column")
    # rushing_attempts maps to carries; also accept rushing_attempts alias.
    if spec.code == "rushing_attempts":
        return numeric_series(stats, ("carries", "rushing_attempts"))
    if spec.code == "interceptions":
        return numeric_series(stats, ("passing_interceptions", "interceptions"))
    return numeric_series(stats, (spec.nflverse_column,))


def involvement_mask(stats: pd.DataFrame, spec: FamilySpec, position: pd.Series) -> pd.Series:
    if spec.positions is not None:
        allowed = position.isin(spec.positions)
    else:
        allowed = pd.Series(True, index=stats.index)
    if spec.code in {
        "passing_yards",
        "passing_tds",
        "completions",
        "attempts",
        "interceptions",
    }:
        attempts = numeric_series(stats, ("attempts", "passing_attempts"))
        return allowed & attempts.notna()
    if spec.code in {"rushing_yards", "rushing_tds", "rushing_attempts"}:
        carries = numeric_series(stats, ("carries", "rushing_attempts"))
        return allowed & carries.notna()
    if spec.code in {"receiving_yards", "receptions", "receiving_tds"}:
        targets = numeric_series(stats, ("targets",))
        receptions = numeric_series(stats, ("receptions",))
        return allowed & (targets.notna() | receptions.notna())
    if spec.code == "scrimmage_yards":
        carries = numeric_series(stats, ("carries", "rushing_attempts"))
        targets = numeric_series(stats, ("targets",))
        receptions = numeric_series(stats, ("receptions",))
        return allowed & (carries.notna() | targets.notna() | receptions.notna())
    if spec.code == "fantasy_points_ppr":
        fant = numeric_series(stats, ("fantasy_points_ppr", "fantasy_points"))
        return allowed & fant.notna()
    if spec.code == "field_goals":
        made = numeric_series(stats, ("fg_made",))
        att = numeric_series(stats, ("fg_att",))
        return allowed & (made.notna() | att.notna())
    # anytime_td: any weekly-stats row (player appeared in the box-style file)
    return allowed


def build_family_rows(
    stats: pd.DataFrame,
    games: pd.DataFrame,
    spec: FamilySpec,
    manifest_id: str,
    retrieved_at: str,
) -> pd.DataFrame:
    player_id = _require(stats, ("player_id", "gsis_id"), "stats")
    position_col = _require(stats, ("position",), "stats")
    season = _require(stats, ("season",), "stats")
    week = _require(stats, ("week",), "stats")
    season_type = _require(stats, ("season_type", "game_type"), "stats")
    team = _require(stats, ("team",), "stats")
    name = _col(stats, ("player_display_name", "player_name", "display_name"))

    position = stats[position_col].astype("string").str.upper()
    keep = involvement_mask(stats, spec, position)
    keep = keep & stats[player_id].astype("string").str.strip().ne("")
    keep = keep & stats[season_type].astype("string").str.upper().isin(SEASON_TYPES)
    outcome = family_outcome(stats, spec)
    keep = keep & outcome.notna()

    work = pd.DataFrame(
        {
            "prop_family": spec.code,
            "player_id": stats.loc[keep, player_id].astype("string").str.strip(),
            "position": position.loc[keep],
            "season": pd.to_numeric(stats.loc[keep, season], errors="coerce"),
            "week": pd.to_numeric(stats.loc[keep, week], errors="coerce"),
            "season_type": stats.loc[keep, season_type].astype("string").str.upper(),
            "team": stats.loc[keep, team].astype("string"),
            "official_outcome": outcome.loc[keep],
            "display_name": stats.loc[keep, name].astype("string") if name else pd.NA,
        }
    )
    work = work.loc[work["season"].notna() & work["week"].notna()].copy()
    work["season"] = work["season"].astype(int)
    work["week"] = work["week"].astype(int)
    work = work.merge(
        games[["season", "week", "season_type", "team", "game_id", "kickoff_utc", "opponent"]],
        on=["season", "week", "season_type", "team"],
        how="left",
    )
    work = work.loc[work["game_id"].notna()].copy()
    work = work.drop_duplicates(subset=["prop_family", "game_id", "player_id"], keep="last")
    work["participation_flag"] = "PLAYED"
    work["void_flag"] = False
    work["void_reason"] = pd.NA
    work["outcome_source"] = "nflverse_stats_player_week"
    work["outcome_is_official_settlement"] = False
    work["source_manifest_id"] = manifest_id
    work["retrieved_at_utc"] = retrieved_at
    work["training_feature"] = False
    return work


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    assert_lane06_write_allowed(capture_dir / "manifest.json", root=root)

    games = load_games(capture_dir / "schedules" / "games.csv", season_types=SEASON_TYPES)
    stat_paths = [
        capture_dir / "stats_player" / f"stats_player_week_{season}.parquet"
        for season in args.seasons
    ]
    missing = [path for path in stat_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing capture files: {missing}")
    stats = load_week_stats(stat_paths)
    retrieved_at = json.loads((capture_dir / 'manifest.json').read_text(encoding='utf-8'))['retrieved_at_utc']

    frames = [
        build_family_rows(stats, games, spec, capture_dir.name, retrieved_at)
        for spec in PROGRAM_FAMILIES.values()
        if spec.wave == 1
    ]
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = root / "data" / "canonical" / "player-prop-outcomes.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    family_counts = (
        table.groupby("prop_family").size().sort_values(ascending=False).to_dict()
        if not table.empty
        else {}
    )
    report = {
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "assembled_rows": int(len(table)),
        "families": {str(k): int(v) for k, v in family_counts.items()},
        "imputed_zero_dnp": 0,
        "odds_columns_used": False,
        "season_types": list(SEASON_TYPES),
        "outcome_is_official_settlement": False,
        "training_feature": False,
        "edge_claim_allowed": False,
        "first_forecast_family": "passing_yards",
    }
    report_path = root / "reports" / "player-prop-outcomes-build.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(json.dumps({"ok": True, **report}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
