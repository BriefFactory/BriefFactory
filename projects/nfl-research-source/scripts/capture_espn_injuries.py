"""Capture ESPN public NFL injury statuses (soft-fail). Not starter truth / not training features."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, utc_stamp, write_json  # noqa: E402
from gamma_player_props import build_identity_index, join_gsis  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

ESPN_URL = "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
RAW_ROOT = Path("data/raw/espn-injuries")
OUT_PARQUET = Path("data/canonical/espn-injuries-latest.parquet")
OUT_JSON = Path("reports/espn-injuries-capture-latest.json")
USER_AGENT = "Mozilla/5.0 (compatible; lane-06-nfl-player-props/0.1)"

TEAM_NAME_TO_ABBR = {
    "Arizona Cardinals": "ARI",
    "Atlanta Falcons": "ATL",
    "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR",
    "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN",
    "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN",
    "Detroit Lions": "DET",
    "Green Bay Packers": "GB",
    "Houston Texans": "HOU",
    "Indianapolis Colts": "IND",
    "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV",
    "Los Angeles Chargers": "LAC",
    "Los Angeles Rams": "LA",
    "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN",
    "New England Patriots": "NE",
    "New Orleans Saints": "NO",
    "New York Giants": "NYG",
    "New York Jets": "NYJ",
    "Philadelphia Eagles": "PHI",
    "Pittsburgh Steelers": "PIT",
    "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA",
    "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN",
    "Washington Commanders": "WAS",
}


def _fetch(url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_injury_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for team_block in payload.get("injuries") or []:
        if not isinstance(team_block, dict):
            continue
        team_name = str(team_block.get("displayName") or "")
        team = TEAM_NAME_TO_ABBR.get(team_name)
        for item in team_block.get("injuries") or []:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
            pos = None
            if isinstance(athlete.get("position"), dict):
                pos = athlete.get("position", {}).get("abbreviation")
            rows.append(
                {
                    "team": team,
                    "team_display_name": team_name,
                    "display_name_raw": athlete.get("displayName"),
                    "position": pos,
                    "status": item.get("status"),
                    "date": item.get("date"),
                    "short_comment": item.get("shortComment"),
                    "long_comment": item.get("longComment"),
                    "espn_athlete_id": athlete.get("id") or item.get("id"),
                    "usable_as_pregame_starter": False,
                    "training_feature": False,
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--allow-skip", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    stamp = utc_stamp()
    raw_dir = root / RAW_ROOT / stamp
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        payload = _fetch(ESPN_URL, timeout=float(args.timeout))
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        report = {
            "ok": True,
            "skipped": True,
            "reason": type(exc).__name__,
            "detail": str(exc)[:300],
            "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "usable_as_pregame_starter": False,
            "training_feature": False,
            "note": "ESPN injuries unreachable; availability still builds from roster/depth/inactives/overrides.",
        }
        write_json(root / OUT_JSON, report)
        print(json.dumps({"ok": True, "skipped": True, "reason": report["reason"]}))
        return 0 if args.allow_skip else 2

    (raw_dir / "injuries.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (root / RAW_ROOT / "latest.json").write_text(
        json.dumps({"capture_dir": str(RAW_ROOT / stamp).replace("\\", "/")}, indent=2),
        encoding="utf-8",
    )

    rows = parse_injury_rows(payload)
    identity_path = root / "data" / "canonical" / "player-identity.parquet"
    index: dict = {}
    if identity_path.is_file():
        identity = pd.read_parquet(identity_path)
        index = build_identity_index(identity.to_dict("records"))

    retrieved = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    joined_rows: list[dict[str, Any]] = []
    for row in rows:
        name = str(row.get("display_name_raw") or "")
        # Prefer WR/TE/RB/QB family for disambiguation; injuries span all positions.
        joined = join_gsis(name, "receiving_yards", index) if name else {
            "player_id": None,
            "identity_status": "MISSING",
        }
        if joined.get("identity_status") != "JOINED":
            joined = join_gsis(name, "passing_yards", index) if name else joined
        out = dict(row)
        out.update(joined)
        out["retrieved_at_utc"] = retrieved
        out["as_of_utc"] = row.get("date") or retrieved
        out["source"] = "espn_site_web_api"
        joined_rows.append(out)

    frame = pd.DataFrame(joined_rows)
    out_parquet = root / OUT_PARQUET
    assert_lane06_write_allowed(out_parquet, root=root)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_parquet, index=False)

    n_joined = int((frame.get("identity_status") == "JOINED").sum()) if not frame.empty else 0
    n_out = int(frame["status"].astype(str).str.lower().isin(["out", "injured reserve"]).sum()) if not frame.empty else 0
    report = {
        "ok": True,
        "skipped": False,
        "created_at_utc": retrieved,
        "n_rows": int(len(frame)),
        "n_joined": n_joined,
        "n_out_or_ir": n_out,
        "capture_dir": str(RAW_ROOT / stamp).replace("\\", "/"),
        "output": str(OUT_PARQUET).replace("\\", "/"),
        "api_url": ESPN_URL,
        "usable_as_pregame_starter": False,
        "training_feature": False,
        "note": "ESPN injury statuses for gates only. Not practice participation certainty.",
    }
    write_json(root / OUT_JSON, report)
    print(json.dumps({"ok": True, "n_rows": report["n_rows"], "n_joined": n_joined, "n_out_or_ir": n_out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
