"""Build the OurLads listed depth snapshot, diffs, and named watch list."""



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
from depth_charts import diff_rank1, unique_qb1_teams  # noqa: E402
from gamma_player_props import build_identity_index  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from ourlads_depth import WATCH_POS, family_for_pos, join_depth_rows, parse_depth_rows  # noqa: E402

COMPARE_POS = frozenset({"QB", "RB", "TE", "K"})
TEAM_ALIASES = {"LAR": "LA", "RAM": "LA", "ARZ": "ARI"}
POS_ALIASES = {"PK": "K"}


def _norm_team(value: object) -> str:
    text = str(value or "").strip().upper()
    return TEAM_ALIASES.get(text, text)


def _norm_pos(value: object) -> str:
    text = str(value or "").strip().upper()
    return POS_ALIASES.get(text, text)


def rank1_by_team_pos(frame: pd.DataFrame, pos: str) -> dict[str, str | None]:
    if frame.empty:
        return {}
    work = frame.copy()
    work["_team"] = work["team"].map(_norm_team)
    work["_pos"] = work["pos_abb"].map(_norm_pos)
    hit = work.loc[
        (work["_pos"] == pos)
        & (pd.to_numeric(work["listed_rank"], errors="coerce") == 1)
        & (work["identity_ok"] == True)  # noqa: E712
    ]
    out: dict[str, str | None] = {}
    for _, row in hit.iterrows():
        out[str(row["_team"])] = None if pd.isna(row.get("player_id")) else str(row["player_id"])
    return out


def latest_capture(root: Path) -> Path:
    pointer = root / "data" / "raw" / "ourlads-depth-charts" / "latest.json"
    if not pointer.exists():
        raise FileNotFoundError(f"missing OurLads capture pointer: {pointer}")
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    capture_dir = root / payload["capture_dir"]
    assert_not_lane05_path(capture_dir)
    return capture_dir


def snapshot_frame(rows: list[dict], retrieved_at: str, source_manifest_id: str) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["retrieved_at_utc"] = retrieved_at
    table["source_manifest_id"] = source_manifest_id
    table["dt"] = pd.NA
    table["espn_id"] = pd.NA
    table["pos_grp"] = pd.NA
    table["pos_name"] = table["pos_abb"]
    table["team"] = table["team"].map(lambda value: TEAM_ALIASES.get(str(value).upper(), str(value)))
    return table


def cross_source_rank1_diff(ourlads: pd.DataFrame, nflverse: pd.DataFrame | None) -> list[dict]:
    if nflverse is None or nflverse.empty or ourlads.empty:
        return []
    changes: list[dict] = []
    for pos in sorted(COMPARE_POS):
        left = rank1_by_team_pos(ourlads, pos)
        right = rank1_by_team_pos(nflverse, pos)
        teams = sorted(set(left) | set(right))
        for team in teams:
            if left.get(team) == right.get(team):
                continue
            changes.append(
                {
                    "team": team,
                    "pos_abb": pos,
                    "listed_rank": 1,
                    "ourlads_player_id": left.get(team),
                    "nflverse_player_id": right.get(team),
                    "change_type": "disagree",
                }
            )
    return changes


def last_forecasts(root: Path) -> pd.DataFrame:
    path = root / "data" / "processed" / "box-score-forecasts.parquet"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    scored = frame.loc[frame["baseline_status"] == "OK"].copy()
    scored = scored.loc[scored["player_id"].notna() & scored["prop_family"].notna()].copy()
    if scored.empty:
        return scored
    scored = scored.sort_values(["player_id", "prop_family", "kickoff_utc"])
    return scored.groupby(["player_id", "prop_family"], as_index=False).tail(1)


def watch_list(snapshot: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    if snapshot.empty:
        return snapshot
    watch = snapshot.loc[
        snapshot["pos_abb"].astype("string").str.upper().isin(WATCH_POS)
        & (pd.to_numeric(snapshot["listed_rank"], errors="coerce") == 1)
    ].copy()
    watch["prop_family"] = watch["pos_abb"].map(lambda pos: family_for_pos(str(pos)))
    watch["watch_status"] = "LISTED_OURLADS"
    watch["usable_as_pregame_starter"] = False
    if forecasts.empty:
        watch["predicted_mean"] = pd.NA
        watch["last_official_outcome"] = pd.NA
        watch["last_forecast_kickoff_utc"] = pd.NA
        return watch
    slim = forecasts.rename(columns={"official_outcome": "last_official_outcome", "kickoff_utc": "last_forecast_kickoff_utc"})
    keep = ["player_id", "prop_family", "predicted_mean", "last_official_outcome", "last_forecast_kickoff_utc"]
    merged = watch.merge(slim[keep], on=["player_id", "prop_family"], how="left")
    return merged


def _forecast_for(player_id: object, forecasts: pd.DataFrame) -> dict[str, object]:
    if forecasts.empty or player_id is None or (isinstance(player_id, float) and pd.isna(player_id)):
        return {"predicted_mean": None, "last_official_outcome": None, "last_forecast_kickoff_utc": None}
    hit = forecasts.loc[
        (forecasts["player_id"].astype("string") == str(player_id))
        & (forecasts["prop_family"] == "passing_yards")
    ]
    if hit.empty:
        return {"predicted_mean": None, "last_official_outcome": None, "last_forecast_kickoff_utc": None}
    row = hit.iloc[0]
    pred = row.get("predicted_mean")
    actual = row.get("official_outcome")
    kickoff = row.get("kickoff_utc")
    return {
        "predicted_mean": None if pd.isna(pred) else round(float(pred), 1),
        "last_official_outcome": None if pd.isna(actual) else float(actual),
        "last_forecast_kickoff_utc": None if pd.isna(kickoff) else str(kickoff),
    }


def qb_watch_sheet(snapshot: pd.DataFrame, forecasts: pd.DataFrame, vs_nflverse: list[dict]) -> list[dict]:
    disagree = {
        str(row["team"])
        for row in vs_nflverse
        if str(row.get("pos_abb") or "").upper() == "QB"
    }
    qb = snapshot.loc[snapshot["pos_abb"].astype("string").str.upper() == "QB"].copy()
    if qb.empty:
        return []
    out: list[dict] = []
    for team, group in qb.groupby("team", sort=True):
        group = group.sort_values("listed_rank")
        entry: dict[str, object] = {
            "team": str(team),
            "nflverse_listed_qb1_agrees": str(team) not in disagree,
            "usable_as_pregame_starter": False,
            "qb1": None,
            "qb2": None,
        }
        for rank, key in ((1, "qb1"), (2, "qb2")):
            hit = group.loc[pd.to_numeric(group["listed_rank"], errors="coerce") == rank]
            if hit.empty:
                continue
            row = hit.iloc[0]
            player_id = None if pd.isna(row.get("player_id")) else str(row["player_id"])
            payload = {
                "player_name": str(row.get("player_name") or ""),
                "player_id": player_id,
                "identity_status": str(row.get("identity_status") or ""),
                "listed_rank": rank,
            }
            payload.update(_forecast_for(player_id, forecasts))
            entry[key] = payload
        out.append(entry)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    html_path = capture_dir / "depthcharts.aspx.html"
    if not html_path.exists():
        raise FileNotFoundError(f"missing {html_path}")
    identity_path = root / "data" / "canonical" / "player-identity.parquet"
    if not identity_path.exists():
        raise FileNotFoundError(f"missing {identity_path}")

    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    html_text = html_path.read_text(encoding="utf-8", errors="replace")
    identity = pd.read_parquet(identity_path)
    index = build_identity_index(identity.to_dict(orient="records"))
    # Current 53-man team (not prior-season outcomes) — offseason movers must JOIN.
    current_teams: dict[str, str] = {}
    roster_path = root / "data" / "canonical" / "active-roster-latest.parquet"
    if roster_path.is_file():
        from season_rec_upgrades import current_team_by_player

        current_teams = current_team_by_player(pd.read_parquet(roster_path))
    rows = join_depth_rows(
        parse_depth_rows(html_text), index, current_teams=current_teams
    )
    current = snapshot_frame(rows, retrieved_at, capture_dir.name)

    canonical_dir = root / "data" / "canonical"
    latest_path = canonical_dir / "ourlads-depth-chart-latest.parquet"
    previous_path = canonical_dir / "ourlads-depth-chart-previous.parquet"
    assert_lane06_write_allowed(latest_path, root=root)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    previous = pd.read_parquet(previous_path) if previous_path.exists() else None
    if latest_path.exists():
        latest_path.replace(previous_path)
        previous = pd.read_parquet(previous_path)
    current.to_parquet(latest_path, index=False)

    nflverse_path = canonical_dir / "depth-chart-latest.parquet"
    nflverse = pd.read_parquet(nflverse_path) if nflverse_path.exists() else None
    ourlads_changes = [] if previous is None else diff_rank1(previous, current)
    vs_nflverse = cross_source_rank1_diff(current, nflverse)
    qb1 = unique_qb1_teams(current)

    forecasts = last_forecasts(root)
    watch = watch_list(current, forecasts)
    qb_sheet = qb_watch_sheet(current, forecasts, vs_nflverse)
    watch_path = root / "data" / "processed" / "named-watch-list.parquet"
    assert_lane06_write_allowed(watch_path, root=root)
    watch_path.parent.mkdir(parents=True, exist_ok=True)
    watch.to_parquet(watch_path, index=False)

    mia = current.loc[(current["team"] == "MIA") & (current["pos_abb"] == "QB") & (current["listed_rank"] == 1)]
    report = {
        "source": "ourlads_depth_charts",
        "official_nfl_dot_com": False,
        "usable_as_pregame_starter": False,
        "training_feature": False,
        "eighty_five_percent_lock_encoded": False,
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "retrieved_at_utc": retrieved_at,
        "rows": int(len(current)),
        "teams": int(current["team"].nunique()) if not current.empty else 0,
        "joined": int(current["identity_ok"].sum()) if not current.empty else 0,
        "missing_identity": int((current["identity_status"] == "MISSING_IDENTITY").sum()) if not current.empty else 0,
        "ambiguous_identity": int((current["identity_status"] == "AMBIGUOUS_IDENTITY").sum()) if not current.empty else 0,
        "qb1": qb1,
        "ourlads_rank1_changes": ourlads_changes,
        "ourlads_rank1_change_count": len(ourlads_changes),
        "vs_nflverse_rank1_disagreements": vs_nflverse,
        "vs_nflverse_rank1_disagree_count": len(vs_nflverse),
        "watch_list_rows": int(len(watch)),
        "watch_list_joined": int((watch["identity_status"] == "JOINED").sum()) if not watch.empty else 0,
        "watch_list": str(watch_path.relative_to(root)).replace("\\", "/"),
        "qb_watch_list": "reports/qb-watch-list-latest.json",
        "qb1_joined": int(sum(1 for row in qb_sheet if (row.get("qb1") or {}).get("identity_status") == "JOINED")),
        "output": str(latest_path.relative_to(root)).replace("\\", "/"),
        "preseason_listed_not_official_example": {
            "team": "MIA",
            "pos_abb": "QB",
            "player_name": None if mia.empty else str(mia.iloc[0]["player_name"]),
            "note": "Listed QB1 on OurLads/nflverse can still be a backup or a noisy preseason chart.",
        },
        "note": (
            "Listed baseline so research can move before NFL.com official HTML exists. "
            "Not a starter list. Not 85% locked. Skip anyone later proven inactive. "
            "Updated: strings are not a proven timezone."
        ),
    }
    report_path = root / "reports" / "ourlads-depth-chart-latest.json"
    watch_report = root / "reports" / "named-watch-list-latest.json"
    qb_report = root / "reports" / "qb-watch-list-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    assert_lane06_write_allowed(watch_report, root=root)
    assert_lane06_write_allowed(qb_report, root=root)
    write_json(report_path, report)
    write_json(
        watch_report,
        {
            "source": "ourlads_listed_rank1",
            "usable_as_pregame_starter": False,
            "edge_claim_allowed": False,
            "rows": report["watch_list_rows"],
            "joined": report["watch_list_joined"],
            "output": report["watch_list"],
            "note": report["note"],
        },
    )
    write_json(
        qb_report,
        {
            "source": "ourlads_listed_qb",
            "usable_as_pregame_starter": False,
            "edge_claim_allowed": False,
            "predicted_mean_is": "last_2025_passing_yards_guess_for_that_named_player",
            "teams": qb_sheet,
            "qb1_joined": report["qb1_joined"],
            "nflverse_qb1_disagree_teams": sorted(
                str(row["team"]) for row in vs_nflverse if str(row.get("pos_abb") or "").upper() == "QB"
            ),
            "note": (
                "Research sheet only. Listed QB1 is not will-start. "
                "predicted_mean is the last 2025 guess, not a 2026 week-1 line. "
                "Skip anyone later proven inactive."
            ),
        },
    )
    print(
        json.dumps(
            {
                "ok": True,
                "rows": report["rows"],
                "joined": report["joined"],
                "vs_nflverse_rank1_disagree_count": report["vs_nflverse_rank1_disagree_count"],
                "watch_list_rows": report["watch_list_rows"],
                "qb1_joined": report["qb1_joined"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
