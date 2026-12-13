"""Build season recommendation trust / evidence snapshot (D-033–D-035)."""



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

BETS = Path("reports/paper-bets-to-place-latest.csv")
DESK_JSON = Path("reports/paper-prop-desk-latest.json")
GRADE = Path("reports/season-projection-grade-2025-latest.json")
OPENING = Path("reports/season-opening-quote-grade-latest.json")
OUT_JSON = Path("reports/season-rec-trust-latest.json")
OUT_MD = Path("reports/season-rec-trust-latest.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    bets_path = root / BETS
    if not bets_path.is_file():
        raise SystemExit("missing paper bets; build desk first")
    bets = pd.read_csv(bets_path)
    season = bets[bets["market_scope"].astype(str) == "season"].copy() if not bets.empty else bets
    if not season.empty and "paper_side" in season.columns:
        season = season[season["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()

    desk = {}
    if (root / DESK_JSON).is_file():
        desk = json.loads((root / DESK_JSON).read_text(encoding="utf-8"))
    opening = {}
    if (root / OPENING).is_file():
        opening = json.loads((root / OPENING).read_text(encoding="utf-8"))
    grade = {}
    if (root / GRADE).is_file():
        grade = json.loads((root / GRADE).read_text(encoding="utf-8"))

    by_family = {}
    if not season.empty:
        for fam, g in season.groupby("prop_family"):
            by_family[str(fam)] = {
                "n": int(len(g)),
                "buy_yes": int((g["paper_side"] == "BUY_YES").sum()),
                "buy_no": int((g["paper_side"] == "BUY_NO").sum()),
                "mean_abs_edge": float(g["paper_edge_yes"].abs().mean()),
                "mean_trust": float(g["trust_score"].mean()) if "trust_score" in g.columns else None,
            }

    payload = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-043",
        "n_season_fills": int(len(season)),
        "buy_yes": int((season["paper_side"] == "BUY_YES").sum()) if not season.empty else 0,
        "buy_no": int((season["paper_side"] == "BUY_NO").sum()) if not season.empty else 0,
        "mean_trust": float(season["trust_score"].mean())
        if not season.empty and "trust_score" in season.columns
        else None,
        "by_family": by_family,
        "desk_summary": {
            "n_paper_fills": desk.get("n_paper_fills"),
            "season_buy_yes": desk.get("season_buy_yes"),
            "season_buy_no": desk.get("season_buy_no"),
            "max_abs_edge": desk.get("max_abs_edge"),
            "method_hash": desk.get("method_hash"),
            "bet_key_hash": desk.get("bet_key_hash"),
        },
        "opening_quote_grade": {
            "passed": opening.get("passed"),
            "n_joined": opening.get("n_joined_archive_mid"),
            "join_rate": opening.get("join_rate"),
            "bet_key_hash": opening.get("bet_key_hash"),
            "synced_to_desk": (
                opening.get("bet_key_hash") == desk.get("bet_key_hash")
                if opening.get("bet_key_hash") and desk.get("bet_key_hash")
                else False
            ),
        },
        "projection_grade_overall_mae": grade.get("overall_mae"),
        "note": (
            "model_trust is identity/coverage/provenance/OOS only (no edge/prices). "
            "If opening bet_key_hash ≠ desk, status is PROSPECTIVE_UNGRADED_AFTER_METHOD_CHANGE."
        ),
        "live_order": False,
    }
    md = (
        f"# Season rec trust\n\n"
        f"- season fills: **{payload['n_season_fills']}** "
        f"(YES={payload['buy_yes']} / NO={payload['buy_no']})\n"
        f"- mean trust: **{payload['mean_trust']}**\n"
        f"- opening-quote grade passed: {payload['opening_quote_grade'].get('passed')}\n"
        f"- opening synced to desk: {payload['opening_quote_grade'].get('synced_to_desk')}\n"
        f"- decision: D-043\n"
        f"- live_order: false\n"
    )
    for path, kind, data in [
        (root / OUT_JSON, "json", payload),
        (root / OUT_MD, "md", md),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "json":
            write_json(path, data)
        else:
            path.write_text(data, encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                **{k: payload[k] for k in ("n_season_fills", "buy_yes", "buy_no", "mean_trust")},
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
