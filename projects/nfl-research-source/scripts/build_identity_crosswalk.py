"""Build the Lane 06 player identity crosswalk from a local nflverse capture."""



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


def latest_capture(root: Path) -> Path:
    pointer = root / "data" / "raw" / "nflverse" / "latest.json"
    if not pointer.exists():
        raise FileNotFoundError(f"missing capture pointer: {pointer}")
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    capture_dir = root / payload["capture_dir"]
    assert_not_lane05_path(capture_dir)
    return capture_dir


def _first_present(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(col).lower(): col for col in frame.columns}
    for name in names:
        if name.lower() in lower:
            return str(lower[name.lower()])
    return None


def build_identity(players: pd.DataFrame, manifest_id: str, retrieved_at: str) -> tuple[pd.DataFrame, dict]:
    gsis_col = _first_present(players, ("gsis_id", "player_id"))
    if gsis_col is None:
        raise ValueError("players table missing gsis_id/player_id")

    display_col = _first_present(players, ("display_name", "full_name", "player_name"))
    position_col = _first_present(players, ("position", "pos"))
    pfr_col = _first_present(players, ("pfr_id",))
    espn_col = _first_present(players, ("espn_id",))

    work = pd.DataFrame()
    work["player_id"] = players[gsis_col].astype("string").str.strip()
    work["display_name"] = players[display_col].astype("string") if display_col else pd.NA
    work["position_registry"] = players[position_col].astype("string") if position_col else pd.NA
    work["pfr_id"] = players[pfr_col].astype("string") if pfr_col else pd.NA
    work["espn_id"] = players[espn_col].astype("string") if espn_col else pd.NA
    work["identity_ok"] = work["player_id"].notna() & (work["player_id"] != "") & (work["player_id"].str.lower() != "nan")
    dropped = int((~work["identity_ok"]).sum())
    work = work.loc[work["identity_ok"]].drop_duplicates(subset=["player_id"], keep="last")
    work["source_manifest_id"] = manifest_id
    work["retrieved_at_utc"] = retrieved_at
    report = {
        "source_rows": int(len(players)),
        "kept": int(len(work)),
        "dropped_missing_gsis": dropped,
        "fail_closed_missing_identity": True,
    }
    return work, report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    assert_lane06_write_allowed(capture_dir / "players/players.parquet", root=root)

    players_path = capture_dir / "players" / "players.parquet"
    players = pd.read_parquet(players_path)
    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_id = capture_dir.name
    table, stats = build_identity(players, manifest_id, retrieved_at)

    out = root / "data" / "canonical" / "player-identity.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    report_path = root / "reports" / "player-identity-build.json"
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
