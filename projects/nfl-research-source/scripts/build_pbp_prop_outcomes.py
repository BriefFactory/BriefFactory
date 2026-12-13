"""Build first_td / team_first_td / longest_* labels from nflverse PBP.

Appends Wave-2 families into player-prop-outcomes.parquet. Research proxy only.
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

from build_passing_yards_outcomes import latest_capture, load_games  # noqa: E402
from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

SEASON_TYPES = ("REG", "POST")
PBP_FAMILIES = (
    "first_td",
    "team_first_td",
    "longest_reception",
    "longest_rush",
)
OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")


def _col(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): c for c in frame.columns}
    for name in names:
        if name.lower() in lower:
            return str(lower[name.lower()])
    return None


def load_pbp(capture_dir: Path, seasons: list[int]) -> pd.DataFrame:
    paths = [capture_dir / "pbp" / f"play_by_play_{season}.parquet" for season in seasons]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing PBP files (run capture_nflverse_pbp.py first): {missing}"
        )
    keep_cols = [
        "game_id",
        "play_id",
        "season",
        "week",
        "season_type",
        "posteam",
        "touchdown",
        "td_player_id",
        "td_team",
        "yards_gained",
        "complete_pass",
        "rush_attempt",
        "receiver_player_id",
        "rusher_player_id",
        "play_type",
    ]
    frames: list[pd.DataFrame] = []
    for path in paths:
        import pyarrow.parquet as pq

        names = set(pq.read_schema(path).names)
        cols = [c for c in keep_cols if c in names]
        frames.append(pd.read_parquet(path, columns=cols))
    return pd.concat(frames, ignore_index=True)


def _position_lookup(weekly: pd.DataFrame) -> pd.DataFrame:
    """player_id × game_id → position / display_name / team from weekly outcomes or stats."""
    if weekly.empty:
        return pd.DataFrame(columns=["game_id", "player_id", "position", "display_name", "team"])
    cols = [c for c in ("game_id", "player_id", "position", "display_name", "team", "season", "week") if c in weekly.columns]
    work = weekly[cols].drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return work


def build_first_td_rows(
    pbp: pd.DataFrame,
    games: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    manifest_id: str,
    retrieved_at: str,
    team_scoped: bool,
) -> pd.DataFrame:
    """Binary: player scored the game's (or team's) first touchdown."""
    work = pbp.copy()
    work["touchdown"] = pd.to_numeric(work.get("touchdown"), errors="coerce").fillna(0)
    work = work.loc[
        (work["touchdown"] >= 1)
        & work["td_player_id"].notna()
        & work["game_id"].notna()
    ].copy()
    if work.empty:
        return pd.DataFrame()
    work["play_id"] = pd.to_numeric(work["play_id"], errors="coerce")
    work = work.sort_values(["game_id", "play_id"])

    family = "team_first_td" if team_scoped else "first_td"
    if team_scoped:
        first = work.groupby(["game_id", "td_team"], sort=False).head(1)
    else:
        first = work.groupby("game_id", sort=False).head(1)

    scorers = first[["game_id", "td_player_id", "td_team", "season", "week", "season_type"]].copy()
    scorers["player_id"] = scorers["td_player_id"].astype("string").str.strip()
    scorers["team"] = scorers["td_team"].astype("string").str.upper()
    scorers["official_outcome"] = 1.0

    if positions.empty:
        candidates = scorers[
            ["game_id", "player_id", "team", "season", "week", "season_type", "official_outcome"]
        ].copy()
    else:
        games_with_td = set(scorers["game_id"].astype(str))
        pool = positions.copy()
        pool["player_id"] = pool["player_id"].astype("string").str.strip()
        pool["team"] = pool["team"].astype("string").str.upper()
        pool = pool.loc[pool["game_id"].astype(str).isin(games_with_td)].copy()
        if team_scoped:
            # Only players on teams that recorded a TD (team-first markets).
            team_keys = set(zip(scorers["game_id"].astype(str), scorers["team"].astype(str)))
            keep = [
                (str(g), str(t)) in team_keys
                for g, t in zip(pool["game_id"].astype(str), pool["team"].astype(str))
            ]
            pool = pool.loc[keep].copy()
        pool["official_outcome"] = 0.0
        # Prefer season/week/season_type from scorers/game when pool lacks them.
        for col in ("season", "week", "season_type"):
            if col not in pool.columns:
                pool[col] = pd.NA
        meta = scorers[["game_id", "season", "week", "season_type"]].drop_duplicates("game_id")
        pool = pool.drop(columns=["season", "week", "season_type"], errors="ignore").merge(
            meta, on="game_id", how="left"
        )
        candidates = pd.concat(
            [
                pool[["game_id", "player_id", "team", "season", "week", "season_type", "official_outcome"]],
                scorers[
                    ["game_id", "player_id", "team", "season", "week", "season_type", "official_outcome"]
                ],
            ],
            ignore_index=True,
        )
        candidates = candidates.drop_duplicates(subset=["game_id", "player_id"], keep="last")

    return _finalize_rows(candidates, games, positions, family, manifest_id, retrieved_at)


def build_longest_rows(
    pbp: pd.DataFrame,
    games: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    kind: str,
    manifest_id: str,
    retrieved_at: str,
) -> pd.DataFrame:
    """Max reception or rush yards per player-game."""
    work = pbp.copy()
    work["yards_gained"] = pd.to_numeric(work.get("yards_gained"), errors="coerce")
    if kind == "longest_reception":
        mask = (
            pd.to_numeric(work.get("complete_pass"), errors="coerce").fillna(0).ge(1)
            & work["receiver_player_id"].notna()
        )
        pid_col = "receiver_player_id"
        family = "longest_reception"
    else:
        mask = (
            pd.to_numeric(work.get("rush_attempt"), errors="coerce").fillna(0).ge(1)
            & work["rusher_player_id"].notna()
        )
        pid_col = "rusher_player_id"
        family = "longest_rush"
    hit = work.loc[mask].copy()
    if hit.empty:
        return pd.DataFrame()
    hit["player_id"] = hit[pid_col].astype("string").str.strip()
    hit["team"] = hit["posteam"].astype("string").str.upper()
    grouped = (
        hit.groupby(["game_id", "player_id", "season", "week", "season_type", "team"], dropna=False)[
            "yards_gained"
        ]
        .max()
        .reset_index()
    )
    grouped = grouped.loc[grouped["yards_gained"].notna()].copy()
    grouped["official_outcome"] = grouped["yards_gained"].astype(float)
    return _finalize_rows(grouped, games, positions, family, manifest_id, retrieved_at)


def _finalize_rows(
    frame: pd.DataFrame,
    games: pd.DataFrame,
    positions: pd.DataFrame,
    family: str,
    manifest_id: str,
    retrieved_at: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    work["prop_family"] = family
    work["player_id"] = work["player_id"].astype("string").str.strip()
    work["season"] = pd.to_numeric(work["season"], errors="coerce").astype("Int64")
    work["week"] = pd.to_numeric(work["week"], errors="coerce").astype("Int64")
    work["season_type"] = work["season_type"].astype("string").str.upper()
    work = work.loc[
        work["season"].notna()
        & work["week"].notna()
        & work["season_type"].isin(SEASON_TYPES)
        & work["player_id"].ne("")
    ].copy()
    work = work.merge(
        games[["season", "week", "season_type", "team", "game_id", "kickoff_utc", "opponent"]],
        on=["season", "week", "season_type", "team", "game_id"],
        how="left",
        suffixes=("", "_g"),
    )
    # If game_id already present but kickoff missing, merge on game_id alone.
    if work["kickoff_utc"].isna().any():
        g2 = games.drop_duplicates("game_id")[["game_id", "kickoff_utc", "opponent"]].rename(
            columns={"kickoff_utc": "_k", "opponent": "_o"}
        )
        work = work.merge(g2, on="game_id", how="left")
        work["kickoff_utc"] = work["kickoff_utc"].fillna(work["_k"])
        work["opponent"] = work["opponent"].fillna(work["_o"])
        work = work.drop(columns=["_k", "_o"], errors="ignore")
    work = work.loc[work["game_id"].notna()].copy()
    if not positions.empty:
        pos = positions[["game_id", "player_id", "position", "display_name"]].drop_duplicates(
            ["game_id", "player_id"]
        )
        work = work.merge(pos, on=["game_id", "player_id"], how="left")
    else:
        work["position"] = pd.NA
        work["display_name"] = pd.NA
    work["participation_flag"] = "PLAYED"
    work["void_flag"] = False
    work["void_reason"] = pd.NA
    work["outcome_source"] = "nflverse_pbp"
    work["outcome_is_official_settlement"] = False
    work["source_manifest_id"] = manifest_id
    work["retrieved_at_utc"] = retrieved_at
    work["training_feature"] = False
    keep = [
        "prop_family",
        "player_id",
        "position",
        "season",
        "week",
        "season_type",
        "team",
        "official_outcome",
        "display_name",
        "game_id",
        "kickoff_utc",
        "opponent",
        "participation_flag",
        "void_flag",
        "void_reason",
        "outcome_source",
        "outcome_is_official_settlement",
        "source_manifest_id",
        "retrieved_at_utc",
        "training_feature",
    ]
    for col in keep:
        if col not in work.columns:
            work[col] = pd.NA
    work["season"] = work["season"].astype(int)
    work["week"] = work["week"].astype(int)
    return work[keep].drop_duplicates(subset=["prop_family", "game_id", "player_id"], keep="last")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument("--seasons", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    games = load_games(capture_dir / "schedules" / "games.csv", season_types=SEASON_TYPES)
    pbp = load_pbp(capture_dir, list(args.seasons))
    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_id = capture_dir.name

    # Positions from existing weekly outcomes (skill appearances).
    outcomes_path = root / OUTCOMES
    weekly = pd.DataFrame()
    if outcomes_path.is_file():
        base = pd.read_parquet(outcomes_path)
        weekly = base.loc[~base["prop_family"].isin(PBP_FAMILIES)].copy()
        positions = _position_lookup(weekly)
    else:
        positions = pd.DataFrame()

    frames = [
        build_first_td_rows(
            pbp, games, positions, manifest_id=manifest_id, retrieved_at=retrieved_at, team_scoped=False
        ),
        build_first_td_rows(
            pbp, games, positions, manifest_id=manifest_id, retrieved_at=retrieved_at, team_scoped=True
        ),
        build_longest_rows(
            pbp, games, positions, kind="longest_reception", manifest_id=manifest_id, retrieved_at=retrieved_at
        ),
        build_longest_rows(
            pbp, games, positions, kind="longest_rush", manifest_id=manifest_id, retrieved_at=retrieved_at
        ),
    ]
    pbp_table = pd.concat([f for f in frames if not f.empty], ignore_index=True)

    if outcomes_path.is_file():
        existing = pd.read_parquet(outcomes_path)
        existing = existing.loc[~existing["prop_family"].isin(PBP_FAMILIES)].copy()
        table = pd.concat([existing, pbp_table], ignore_index=True)
    else:
        table = pbp_table

    assert_lane06_write_allowed(outcomes_path, root=root)
    outcomes_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(outcomes_path, index=False)

    counts = (
        pbp_table.groupby("prop_family").size().sort_values(ascending=False).to_dict()
        if not pbp_table.empty
        else {}
    )
    report = {
        "ok": True,
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "pbp_rows": int(len(pbp_table)),
        "total_outcome_rows": int(len(table)),
        "families": {str(k): int(v) for k, v in counts.items()},
        "outcome_source": "nflverse_pbp",
    }
    report_path = root / "reports" / "pbp-prop-outcomes-build-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
