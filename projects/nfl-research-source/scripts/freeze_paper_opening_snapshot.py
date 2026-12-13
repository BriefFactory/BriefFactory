"""Freeze the current paper desk + bets as a prospective opening snapshot (gate 6)."""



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
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from method_hashes import bet_key_hash, game_bet_key_hash, method_hash_d047  # noqa: E402

DESK = Path("data/processed/paper-prop-desk.parquet")
BETS = Path("reports/paper-bets-to-place-latest.csv")
LEDGER = Path("reports/paper-ledger-props-latest.csv")
DESK_JSON = Path("reports/paper-prop-desk-latest.json")
PROJ = Path("data/processed/season-projections.parquet")

OUT_DIR = Path("data/processed/paper-opening-freezes")
OUT_LATEST_PARQUET = Path("data/processed/paper-opening-freeze-latest.parquet")
OUT_LATEST_BETS = Path("reports/paper-opening-freeze-bets-latest.csv")
OUT_LATEST_JSON = Path("reports/paper-opening-freeze-latest.json")
OUT_LATEST_MD = Path("reports/paper-opening-freeze-latest.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    as_of = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")

    desk_path = root / DESK
    bets_path = root / BETS
    if not desk_path.is_file():
        raise SystemExit("missing paper desk; run build_paper_prop_desk.py first")
    if not bets_path.is_file():
        raise SystemExit("missing paper bets; run build_paper_prop_desk.py first")

    desk = pd.read_parquet(desk_path)
    bets = pd.read_csv(bets_path)
    desk = desk.copy()
    bets = bets.copy()
    desk["freeze_as_of_utc"] = as_of
    bets["freeze_as_of_utc"] = as_of
    for frame in (desk,bets):
        kickoff = pd.to_datetime(frame.get('kickoff_utc',pd.Series(index=frame.index,dtype='object')),utc=True,errors='coerce')
        created = pd.to_datetime(frame.get('as_of_utc',pd.Series(index=frame.index,dtype='object')),utc=True,errors='coerce')
        frame['prospective_freeze'] = kickoff.gt(pd.Timestamp(as_of)) & created.notna() & created.le(pd.Timestamp(as_of))
    desk["live_order"] = False
    bets["live_order"] = False
    desk["training_feature"] = False
    bets["training_feature"] = False

    freeze_dir = root / OUT_DIR / stamp
    freeze_dir.mkdir(parents=True, exist_ok=True)
    desk.to_parquet(freeze_dir / "desk.parquet", index=False)
    bets.to_csv(freeze_dir / "bets.csv", index=False)
    if (root / LEDGER).is_file():
        shutil.copy2(root / LEDGER, freeze_dir / "ledger.csv")
    if (root / DESK_JSON).is_file():
        shutil.copy2(root / DESK_JSON, freeze_dir / "desk-summary.json")
    if (root / PROJ).is_file():
        shutil.copy2(root / PROJ, freeze_dir / "season-projections.parquet")

    summary = {
        "created_at_utc": as_of,
        "freeze_as_of_utc": as_of,
        "freeze_id": stamp,
        "decision": "D-047",
        "method_hash": method_hash_d047(),
        "bet_key_hash": bet_key_hash(bets),
        "game_bet_key_hash": game_bet_key_hash(bets),
        "gate": "promotion_gate_6_prospective_freeze",
        "n_desk_rows": int(len(desk)),
        "n_bets": int(len(bets)),
        "n_season_bets": int((bets.get("market_scope") == "season").sum()) if not bets.empty else 0,
        "n_game_bets": int((bets.get("market_scope") == "game").sum()) if not bets.empty else 0,
        "live_order": False,
        "training_feature": False,
        "note": (
            "Immutable opening-style freeze of the paper desk/bets at as_of_utc. "
            "Stamps method_hash + season/game bet_key_hash for evidence sync (D-047). "
            "Not a live order batch."
        ),
        "artifacts": {
            "freeze_dir": str(OUT_DIR / stamp).replace("\\", "/"),
            "desk_latest": str(OUT_LATEST_PARQUET).replace("\\", "/"),
            "bets_latest": str(OUT_LATEST_BETS).replace("\\", "/"),
        },
    }

    for path, kind, payload in [
        (root / OUT_LATEST_PARQUET, "parquet", desk),
        (root / OUT_LATEST_BETS, "csv", bets),
        (root / OUT_LATEST_JSON, "json", summary),
        (
            root / OUT_LATEST_MD,
            "md",
            (
                f"# Paper opening freeze\n\n"
                f"- as_of_utc: **{as_of}**\n"
                f"- freeze_id: `{stamp}`\n"
                f"- method_hash: `{summary['method_hash']}`\n"
                f"- bet_key_hash: `{summary['bet_key_hash']}`\n"
                f"- game_bet_key_hash: `{summary['game_bet_key_hash']}`\n"
                f"- desk rows: {summary['n_desk_rows']}\n"
                f"- bets: {summary['n_bets']} "
                f"(season={summary['n_season_bets']}, game={summary['n_game_bets']})\n"
                f"- live_order: false\n"
            ),
        ),
        (freeze_dir / "freeze-summary.json", "json", summary),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "parquet":
            payload.to_parquet(path, index=False)
        elif kind == "csv":
            payload.to_csv(path, index=False)
        elif kind == "json":
            write_json(path, payload)
        else:
            path.write_text(payload, encoding="utf-8")

    print(json.dumps({"ok": True, "freeze_as_of_utc": as_of, "n_bets": summary["n_bets"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
