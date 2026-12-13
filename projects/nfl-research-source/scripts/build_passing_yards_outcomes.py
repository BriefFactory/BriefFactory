"""Build regular-season QB passing-yards outcomes from a local nflverse capture.

Labels only. Does not invent 0-yard DNPs. Does not use odds columns.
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

from common import looks_like_odds_column, parse_kickoff_utc, utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

FROZEN_FAMILY = "passing_yards"
V1_SEASON_TYPE = "REG"
V1_POSITION = "QB"


def latest_capture(root: Path) -> Path:
    pointer = root / "data" / "raw" / "nflverse" / "latest.json"
    if not pointer.exists():
        raise FileNotFoundError(f"missing capture pointer: {pointer}")
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    return root / payload["capture_dir"]


def _col(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(col).lower(): col for col in frame.columns}
    for name in names:
        if name.lower() in lower:
            return str(lower[name.lower()])
    return None


def _require(frame: pd.DataFrame, names: tuple[str, ...], label: str) -> str:
    found = _col(frame, names)
    if found is None:
        raise ValueError(f"{label} missing columns {names}; have {list(frame.columns)}")
    return found


PLAYOFF_GAME_TYPES = frozenset({"POST", "WC", "DIV", "CON", "SB"})


def _expand_season_types(season_types: tuple[str, ...]) -> set[str]:
    allowed: set[str] = set()
    for item in season_types:
        upper = item.upper()
        if upper == "POST":
            allowed.update(PLAYOFF_GAME_TYPES)
        else:
            allowed.add(upper)
    return allowed


def _normalize_season_type(value: object) -> str:
    upper = str(value).upper()
    if upper in PLAYOFF_GAME_TYPES:
        return "POST"
    return upper


def load_games(path: Path, season_types: tuple[str, ...] = (V1_SEASON_TYPE,)) -> pd.DataFrame:
    games = pd.read_csv(path)
    drop = [col for col in games.columns if looks_like_odds_column(str(col))]
    if drop:
        games = games.drop(columns=drop)
    season = _require(games, ("season",), "games")
    week = _require(games, ("week",), "games")
    game_type = _require(games, ("game_type", "season_type"), "games")
    game_id = _require(games, ("game_id",), "games")
    home = _require(games, ("home_team",), "games")
    away = _require(games, ("away_team",), "games")
    gameday = _require(games, ("gameday",), "games")
    gametime = _require(games, ("gametime",), "games")

    allowed = _expand_season_types(season_types)
    selected = games.loc[games[game_type].astype("string").str.upper().isin(allowed)].copy()
    kickoff_values: list[str] = []
    for _, row in selected.iterrows():
        try:
            kickoff_values.append(
                parse_kickoff_utc(row[gameday], row[gametime]).strftime("%Y-%m-%dT%H:%M:%SZ")
            )
        except ValueError:
            kickoff_values.append("")
    selected = selected.assign(
        _kickoff_utc=kickoff_values,
        _season_type=selected[game_type].map(_normalize_season_type),
    )
    selected = selected.loc[selected["_kickoff_utc"] != ""].copy()

    home_view = selected[[game_id, season, week, home, away, "_kickoff_utc", "_season_type"]].rename(
        columns={
            game_id: "game_id",
            season: "season",
            week: "week",
            home: "team",
            away: "opponent",
            "_kickoff_utc": "kickoff_utc",
            "_season_type": "season_type",
        }
    )
    away_view = selected[[game_id, season, week, away, home, "_kickoff_utc", "_season_type"]].rename(
        columns={
            game_id: "game_id",
            season: "season",
            week: "week",
            away: "team",
            home: "opponent",
            "_kickoff_utc": "kickoff_utc",
            "_season_type": "season_type",
        }
    )
    long = pd.concat([home_view, away_view], ignore_index=True)
    long["season"] = long["season"].astype(int)
    long["week"] = long["week"].astype(int)
    dupes = long.duplicated(subset=["season", "week", "season_type", "team"], keep=False)
    if dupes.any():
        long = long.loc[~dupes].copy()
    return long


def load_week_stats(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        raise ValueError("no player-stat files")
    return pd.concat(frames, ignore_index=True)


def load_weekly_rosters(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_parquet(path) for path in paths]
    if not frames:
        raise ValueError("no weekly-roster files")
    return pd.concat(frames, ignore_index=True)


def qb_box_rows(stats: pd.DataFrame) -> pd.DataFrame:
    player_id = _require(stats, ("player_id", "gsis_id"), "stats")
    position = _require(stats, ("position",), "stats")
    season = _require(stats, ("season",), "stats")
    week = _require(stats, ("week",), "stats")
    season_type = _require(stats, ("season_type", "game_type"), "stats")
    team = _require(stats, ("team",), "stats")
    yards = _require(stats, ("passing_yards",), "stats")
    attempts = _col(stats, ("attempts", "passing_attempts"))
    completions = _col(stats, ("completions", "passing_completions"))
    name = _col(stats, ("player_display_name", "player_name", "display_name"))
    opponent = _col(stats, ("opponent_team", "opponent"))

    work = pd.DataFrame(
        {
            "player_id": stats[player_id].astype("string").str.strip(),
            "position": stats[position].astype("string").str.upper(),
            "season": pd.to_numeric(stats[season], errors="coerce"),
            "week": pd.to_numeric(stats[week], errors="coerce"),
            "season_type": stats[season_type].astype("string").str.upper(),
            "team": stats[team].astype("string"),
            "official_outcome": pd.to_numeric(stats[yards], errors="coerce"),
        }
    )
    work["attempts"] = pd.to_numeric(stats[attempts], errors="coerce") if attempts else pd.NA
    work["completions"] = pd.to_numeric(stats[completions], errors="coerce") if completions else pd.NA
    work["display_name"] = stats[name].astype("string") if name else pd.NA
    if opponent:
        work["opponent"] = stats[opponent].astype("string")
    work = work.loc[
        (work["position"] == V1_POSITION)
        & (work["season_type"] == V1_SEASON_TYPE)
        & work["player_id"].notna()
        & (work["player_id"] != "")
        & work["season"].notna()
        & work["week"].notna()
    ].copy()
    work["season"] = work["season"].astype(int)
    work["week"] = work["week"].astype(int)
    return work


def qb_roster_rows(rosters: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    player_id = _require(rosters, ("gsis_id", "player_id"), "rosters")
    position = _require(rosters, ("position",), "rosters")
    season = _require(rosters, ("season",), "rosters")
    week = _require(rosters, ("week",), "rosters")
    team = _require(rosters, ("team",), "rosters")
    game_type = _col(rosters, ("game_type", "season_type"))
    status = _col(rosters, ("status",))
    name = _col(rosters, ("full_name", "player_name", "display_name", "football_name"))

    work = pd.DataFrame(
        {
            "player_id": rosters[player_id].astype("string").str.strip(),
            "position": rosters[position].astype("string").str.upper(),
            "season": pd.to_numeric(rosters[season], errors="coerce"),
            "week": pd.to_numeric(rosters[week], errors="coerce"),
            "team": rosters[team].astype("string"),
        }
    )
    if game_type:
        work["season_type"] = rosters[game_type].astype("string").str.upper()
    else:
        work["season_type"] = V1_SEASON_TYPE
    work["roster_week_status"] = rosters[status].astype("string") if status else pd.NA
    work["display_name"] = rosters[name].astype("string") if name else pd.NA
    identity_ok = work["player_id"].notna() & (work["player_id"] != "") & (work["player_id"].str.lower() != "<na>")
    missing = work.loc[
        (work["position"] == V1_POSITION) & (work["season_type"] == V1_SEASON_TYPE) & ~identity_ok
    ]
    work = work.loc[
        (work["position"] == V1_POSITION)
        & (work["season_type"] == V1_SEASON_TYPE)
        & identity_ok
        & work["season"].notna()
        & work["week"].notna()
    ].copy()
    work["season"] = work["season"].astype(int)
    work["week"] = work["week"].astype(int)
    work = work.drop_duplicates(subset=["season", "week", "team", "player_id"], keep="last")
    return work, int(len(missing))


def assemble(
    games: pd.DataFrame,
    box: pd.DataFrame,
    roster: pd.DataFrame,
    manifest_id: str,
    retrieved_at: str,
) -> tuple[pd.DataFrame, dict]:
    roster_joined = roster.merge(
        games,
        on=["season", "week", "team"],
        how="left",
        suffixes=("", "_game"),
    )
    unmatched_schedule = int(roster_joined["game_id"].isna().sum())
    unmatched_frame = (
        roster_joined.loc[roster_joined["game_id"].isna(), ["season", "week", "team"]]
        .drop_duplicates()
        .sort_values(["season", "week", "team"])
    )
    unmatched_keys = [
        {"season": int(row["season"]), "week": int(row["week"]), "team": str(row["team"])}
        for row in unmatched_frame.to_dict("records")
    ]
    roster_joined = roster_joined.loc[roster_joined["game_id"].notna()].copy()

    box_keys = box.merge(
        games[["season", "week", "team", "game_id", "kickoff_utc", "opponent"]],
        on=["season", "week", "team"],
        how="left",
        suffixes=("", "_game"),
    )
    if "opponent" not in box.columns and "opponent_game" in box_keys.columns:
        box_keys["opponent"] = box_keys["opponent_game"]
    elif "opponent_x" in box_keys.columns:
        box_keys["opponent"] = box_keys["opponent_x"].fillna(box_keys.get("opponent_y"))

    box_ok = box_keys.loc[box_keys["game_id"].notna()].copy()
    box_ok = box_ok.drop_duplicates(subset=["game_id", "player_id"], keep="last")

    merged = roster_joined.merge(
        box_ok[["game_id", "player_id", "official_outcome", "attempts", "completions", "display_name"]],
        on=["game_id", "player_id"],
        how="left",
        suffixes=("", "_box"),
    )
    played = merged["attempts"].notna() | merged["official_outcome"].notna()
    merged["participation_flag"] = "MISSING_FROM_BOX"
    merged.loc[played, "participation_flag"] = "PLAYED"
    merged.loc[~played, "official_outcome"] = pd.NA
    merged["void_flag"] = False
    merged["void_reason"] = pd.NA
    merged["roster_status_usable_as_pregame"] = False
    merged["outcome_source"] = "nflverse_stats_player_week"
    merged["outcome_is_official_settlement"] = False
    merged["source_manifest_id"] = manifest_id
    merged["retrieved_at_utc"] = retrieved_at
    merged["position"] = V1_POSITION
    merged["season_type"] = V1_SEASON_TYPE
    if "display_name_box" in merged.columns:
        merged["display_name"] = merged["display_name"].fillna(merged["display_name_box"])

    columns = [
        "game_id",
        "season",
        "week",
        "season_type",
        "kickoff_utc",
        "player_id",
        "display_name",
        "team",
        "opponent",
        "position",
        "official_outcome",
        "attempts",
        "completions",
        "participation_flag",
        "void_flag",
        "void_reason",
        "roster_week_status",
        "roster_status_usable_as_pregame",
        "outcome_source",
        "outcome_is_official_settlement",
        "source_manifest_id",
        "retrieved_at_utc",
    ]
    for col in columns:
        if col not in merged.columns:
            merged[col] = pd.NA
    out = merged[columns].copy()
    # integer-ish outcomes where played
    out["official_outcome"] = pd.to_numeric(out["official_outcome"], errors="coerce")
    out["attempts"] = pd.to_numeric(out["attempts"], errors="coerce")
    out["completions"] = pd.to_numeric(out["completions"], errors="coerce")

    report = {
        "prop_family": FROZEN_FAMILY,
        "roster_qb_rows": int(len(roster)),
        "box_qb_rows": int(len(box)),
        "schedule_unmatched_roster_rows": unmatched_schedule,
        "schedule_unmatched_keys": unmatched_keys,
        "assembled_rows": int(len(out)),
        "played": int((out["participation_flag"] == "PLAYED").sum()),
        "missing_from_box": int((out["participation_flag"] == "MISSING_FROM_BOX").sum()),
        "imputed_zero_dnp": 0,
        "odds_columns_used": False,
        "roster_status_usable_as_pregame": False,
        "outcome_is_official_settlement": False,
    }
    return out, report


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

    games = load_games(capture_dir / "schedules" / "games.csv")
    stat_paths = [
        capture_dir / "stats_player" / f"stats_player_week_{season}.parquet"
        for season in args.seasons
    ]
    roster_paths = [
        capture_dir / "weekly_rosters" / f"roster_weekly_{season}.parquet"
        for season in args.seasons
    ]
    missing = [path for path in stat_paths + roster_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing capture files: {missing}")

    box = qb_box_rows(load_week_stats(stat_paths))
    roster, missing_identity = qb_roster_rows(load_weekly_rosters(roster_paths))
    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    table, stats = assemble(games, box, roster, capture_dir.name, retrieved_at)
    stats["dropped_roster_missing_gsis"] = missing_identity

    out = root / "data" / "canonical" / "passing-yards-outcomes.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    report_path = root / "reports" / "passing-yards-outcomes-build.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(
        report_path,
        {
            "output": str(out.relative_to(root)).replace("\\", "/"),
            "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
            **stats,
        },
    )
    print(json.dumps({"ok": True, **stats, "output": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
