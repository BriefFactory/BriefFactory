"""Build active roster index from nflverse weekly_rosters (post-cut 53-man gate)."""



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

ROSTER_OUTPUT = Path("data/canonical/active-roster-latest.parquet")
ACTIVE_STATUSES = frozenset({"ACT", "ACTIVE"})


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


def load_weekly_roster(root: Path, season: int) -> pd.DataFrame:
    capture = latest_capture(root)
    path = capture / "weekly_rosters" / f"roster_weekly_{season}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"missing weekly roster capture: {path}")
    return pd.read_parquet(path)


def build_active_roster_index(
    rosters: pd.DataFrame,
    *,
    season: int,
    week: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    player_id = _require(rosters, ("gsis_id", "player_id"), "rosters")
    position = _require(rosters, ("position",), "rosters")
    season_col = _require(rosters, ("season",), "rosters")
    week_col = _require(rosters, ("week",), "rosters")
    team = _require(rosters, ("team",), "rosters")
    status = _col(rosters, ("status",))
    game_type = _col(rosters, ("game_type", "season_type"))
    name = _col(rosters, ("full_name", "player_name", "display_name", "football_name"))

    work = pd.DataFrame(
        {
            "player_id": rosters[player_id].astype("string").str.strip(),
            "position": rosters[position].astype("string").str.upper(),
            "season": pd.to_numeric(rosters[season_col], errors="coerce"),
            "week": pd.to_numeric(rosters[week_col], errors="coerce"),
            "team": rosters[team].astype("string").str.upper(),
        }
    )
    if game_type:
        work["season_type"] = rosters[game_type].astype("string").str.upper()
    else:
        work["season_type"] = "REG"
    work["roster_status"] = rosters[status].astype("string").str.upper() if status else pd.NA
    work["display_name"] = rosters[name].astype("string") if name else pd.NA

    work = work.loc[
        (work["season"] == int(season))
        & (work["week"] == int(week))
        & (work["season_type"] == "REG")
        & work["player_id"].notna()
        & (work["player_id"] != "")
        & (work["player_id"].str.lower() != "<na>")
    ].copy()
    if work.empty:
        raise ValueError(f"no roster rows for {season} week {week}")

    # nflverse status ACT = on active roster; INA/RES/DEV are not 53-man active.
    if work["roster_status"].notna().any():
        active = work.loc[work["roster_status"].isin(ACTIVE_STATUSES)].copy()
        inactive_n = int((~work["roster_status"].isin(ACTIVE_STATUSES)).sum())
    else:
        active = work.iloc[0:0].copy()
        inactive_n = 0

    active = active.drop_duplicates(subset=["player_id"], keep="last")
    team_counts = active.groupby('team').player_id.transform('nunique')
    active['on_53'] = team_counts.le(55)
    active['roster_validation'] = team_counts.map(lambda n: 'MEMBERSHIP_ONLY' if n<=55 else 'IMPLAUSIBLE_ACTIVE_ROSTER')
    active["season"] = int(season)
    active["week"] = int(week)

    keep = [
        "player_id",
        "display_name",
        "team",
        "position",
        "season",
        "week",
        "season_type",
        "roster_status",
        "on_53",
    ]
    out = active[keep].reset_index(drop=True)
    stats = {
        "season": int(season),
        "week": int(week),
        "n_roster_rows_week": int(len(work)),
        "n_inactive_status": inactive_n,
        "n_players_on_53": int(len(out)),
        "n_teams": int(out["team"].nunique()),
    }
    return out, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    rosters = load_weekly_roster(root, args.season)
    index, stats = build_active_roster_index(rosters, season=args.season, week=args.week)

    out = root / ROSTER_OUTPUT
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(out, index=False)

    report = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "note": (
            "Post-cut 53-man gate from nflverse weekly_rosters status=ACT. "
            "Not starter truth; use with OurLads + NFL.com inactives for game fills."
        ),
        **stats,
    }
    report_path = root / "reports" / "active-roster-build-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    print(json.dumps({"ok": True, **stats, "output": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
