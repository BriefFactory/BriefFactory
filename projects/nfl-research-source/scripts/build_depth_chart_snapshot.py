"""Build the current listed depth-chart snapshot and rank-1 change report."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, write_json  # noqa: E402
from depth_charts import diff_rank1, snapshot_table, unique_qb1_teams  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402


def latest_capture(root: Path) -> Path:
    pointer = root / "data" / "raw" / "nflverse-depth-charts" / "latest.json"
    if not pointer.exists():
        raise FileNotFoundError(f"missing depth-chart capture pointer: {pointer}")
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    return root / payload["capture_dir"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    capture_dir = args.capture_dir.resolve() if args.capture_dir else latest_capture(root)
    parquet_path = capture_dir / f"depth_charts_{args.season}.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"missing {parquet_path}")

    retrieved_at = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    raw = pd.read_parquet(parquet_path)
    current = snapshot_table(raw, retrieved_at, capture_dir.name)

    canonical_dir = root / "data" / "canonical"
    latest_path = canonical_dir / "depth-chart-latest.parquet"
    previous_path = canonical_dir / "depth-chart-previous.parquet"
    assert_lane06_write_allowed(latest_path, root=root)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    previous = pd.read_parquet(previous_path) if previous_path.exists() else None
    if latest_path.exists():
        shutil.copy2(latest_path, previous_path)
        previous = pd.read_parquet(previous_path)

    current.to_parquet(latest_path, index=False)
    stamped = canonical_dir / "depth-charts" / f"{capture_dir.name}.parquet"
    assert_lane06_write_allowed(stamped, root=root)
    stamped.parent.mkdir(parents=True, exist_ok=True)
    current.to_parquet(stamped, index=False)

    changes = [] if previous is None else diff_rank1(previous, current)
    qb1 = unique_qb1_teams(current)
    report = {
        "source": "nflverse_depth_charts",
        "official_nfl_dot_com": False,
        "usable_as_pregame_starter": False,
        "season": args.season,
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "dt": None if current.empty else str(current["dt"].astype("string").max()),
        "snapshot_rows": int(len(current)),
        "missing_gsis": int((~current["identity_ok"]).sum()) if not current.empty else 0,
        "imputed_gsis": 0,
        "qb1": qb1,
        "rank1_changes": changes,
        "rank1_change_count": len(changes),
        "first_snapshot": previous is None,
        "training_feature": False,
        "edge_claim_allowed": False,
        "retrieved_at_utc": retrieved_at,
        "output": str(latest_path.relative_to(root)).replace("\\", "/"),
        "note": "Listed depth only. A unique QB1 is not a proven starter.",
    }
    report_path = root / "reports" / "depth-chart-changes-latest.json"
    stamp_report = root / "reports" / f"depth-chart-changes-{capture_dir.name}.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    write_json(stamp_report, report)
    print(json.dumps({
        "ok": True,
        "dt": report["dt"],
        "snapshot_rows": report["snapshot_rows"],
        "missing_gsis": report["missing_gsis"],
        "qb1": qb1,
        "rank1_change_count": len(changes),
        "first_snapshot": report["first_snapshot"],
        "output": report["output"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
