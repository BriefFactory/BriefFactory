"""Build canonical player-availability snapshot for game props."""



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
from player_availability import (  # noqa: E402
    ESPN_INJURIES,
    OUT_JSON,
    OUT_PARQUET,
    TEAM_DEF_PARQUET,
    build_availability_table,
    build_team_defense_availability,
    load_overrides,
    scratched_player_ids,
)


def _read_parquet(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    ourlads = _read_parquet(root / "data" / "canonical" / "ourlads-depth-chart-latest.parquet")
    roster = _read_parquet(root / "data" / "canonical" / "active-roster-latest.parquet")
    inactives = _read_parquet(root / "data" / "canonical" / "nfl-inactives.parquet")
    injuries = _read_parquet(root / ESPN_INJURIES)
    overrides = load_overrides(root)

    table = build_availability_table(
        ourlads=ourlads,
        active_roster=roster,
        inactives=inactives,
        injuries=injuries,
        overrides=overrides,
    )
    scratched = scratched_player_ids(
        inactives=inactives, injuries=injuries, overrides=overrides
    )
    team_def = build_team_defense_availability(
        ourlads=ourlads,
        scratched=scratched,
        overrides=overrides,
    )

    out = root / OUT_PARQUET
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    def_out = root / TEAM_DEF_PARQUET
    assert_lane06_write_allowed(def_out, root=root)
    team_def.to_parquet(def_out, index=False)

    n_risk = int(table["pass_catcher_qb_risk"].sum()) if not table.empty else 0
    n_scratch = (
        int(table["participation_status_pregame"].isin(["INACTIVE", "INJURY_SCRATCH"]).sum())
        if not table.empty
        else 0
    )
    qb_status_counts = (
        table.drop_duplicates("team")["team_qb_status"].value_counts().to_dict()
        if not table.empty
        else {}
    )
    n_pass_soft = (
        int((team_def["pass_game_boost"] > 1.0).sum()) if not team_def.empty else 0
    )
    n_rush_soft = (
        int((team_def["rush_game_boost"] > 1.0).sum()) if not team_def.empty else 0
    )
    report = {
        "ok": True,
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_players": int(len(table)),
        "n_scratch_or_inactive": n_scratch,
        "n_pass_catcher_qb_risk": n_risk,
        "team_qb_status_counts": {str(k): int(v) for k, v in qb_status_counts.items()},
        "n_teams_pass_def_soft": n_pass_soft,
        "n_teams_rush_def_soft": n_rush_soft,
        "has_overrides": bool(overrides),
        "has_espn_injuries": not injuries.empty,
        "has_inactives": not inactives.empty,
        "output": str(OUT_PARQUET).replace("\\", "/"),
        "team_defense_output": str(TEAM_DEF_PARQUET).replace("\\", "/"),
        "usable_as_pregame_starter": False,
        "training_feature": False,
        "note": (
            "Gates/haircuts/opp-def boosts only. ESPN Out/IR + NFL.com inactives + overrides + "
            "OurLads QB/defense depth. Not starter certainty."
        ),
    }
    write_json(root / OUT_JSON, report)
    print(
        json.dumps(
            {
                "ok": True,
                **{
                    k: report[k]
                    for k in (
                        "n_players",
                        "n_scratch_or_inactive",
                        "n_pass_catcher_qb_risk",
                        "team_qb_status_counts",
                        "n_teams_pass_def_soft",
                        "n_teams_rush_def_soft",
                        "has_overrides",
                        "has_espn_injuries",
                    )
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
