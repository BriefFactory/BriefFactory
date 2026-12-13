"""Build game recommendation trust / evidence snapshot (D-047)."""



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
LEDGER = Path("reports/paper-ledger-props-latest.csv")
DESK_JSON = Path("reports/paper-prop-desk-latest.json")
GRADE = Path("reports/game-projection-grade-2025-latest.json")
OPENING = Path("reports/game-opening-quote-grade-latest.json")
OUT_JSON = Path("reports/game-rec-trust-latest.json")
OUT_MD = Path("reports/game-rec-trust-latest.md")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    bets = pd.DataFrame()
    for rel in (BETS, LEDGER):
        path = root / rel
        if path.is_file():
            bets = pd.read_csv(path)
            break
    game = bets[bets["market_scope"].astype(str).str.lower() == "game"].copy() if not bets.empty else bets
    if not game.empty and "paper_side" in game.columns:
        game = game[game["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()

    desk = {}
    if (root / DESK_JSON).is_file():
        desk = json.loads((root / DESK_JSON).read_text(encoding="utf-8"))
    opening = {}
    if (root / OPENING).is_file():
        opening = json.loads((root / OPENING).read_text(encoding="utf-8"))
    grade = {}
    if (root / GRADE).is_file():
        grade = json.loads((root / GRADE).read_text(encoding="utf-8"))

    by_family: dict[str, dict] = {}
    if not game.empty:
        for fam, g in game.groupby("prop_family"):
            by_family[str(fam)] = {
                "n": int(len(g)),
                "buy_yes": int((g["paper_side"] == "BUY_YES").sum()),
                "buy_no": int((g["paper_side"] == "BUY_NO").sum()),
                "mean_abs_edge": float(g["paper_edge_yes"].abs().mean())
                if "paper_edge_yes" in g.columns
                else None,
                "mean_trust": float(g["trust_score"].mean()) if "trust_score" in g.columns else None,
            }

    clearing = grade.get("families_clearing_mae_limits") or {}
    allow = sorted([f for f, s in clearing.items() if s.get("clears")])

    payload = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-047",
        "n_game_fills": int(len(game)),
        "buy_yes": int((game["paper_side"] == "BUY_YES").sum()) if not game.empty else 0,
        "buy_no": int((game["paper_side"] == "BUY_NO").sum()) if not game.empty else 0,
        "mean_trust": float(game["trust_score"].mean())
        if not game.empty and "trust_score" in game.columns
        else None,
        "by_family": by_family,
        "mae_clearing_families": allow,
        "desk_summary": {
            "n_paper_fills": desk.get("n_paper_fills"),
            "n_game_fills": desk.get("n_game_fills"),
            "n_game_preds": desk.get("n_game_preds"),
            "method_hash": desk.get("method_hash"),
            "game_bet_key_hash": desk.get("game_bet_key_hash"),
        },
        "opening_quote_grade": {
            "passed": opening.get("passed"),
            "empty_book": opening.get("empty_book"),
            "n_joined": opening.get("n_joined_archive_mid"),
            "join_rate": opening.get("join_rate"),
            "game_bet_key_hash": opening.get("game_bet_key_hash"),
        },
        "live_order": False,
        "training_feature": False,
        "note": (
            "Game trust snapshot. Fills require D-047 policy gates. "
            "Prices never features. No live orders."
        ),
    }

    md = (
        f"# Game rec trust\n\n"
        f"- game fills: **{payload['n_game_fills']}** "
        f"(YES={payload['buy_yes']} NO={payload['buy_no']})\n"
        f"- mean trust: {payload['mean_trust']}\n"
        f"- MAE-clearing families: `{', '.join(allow) or 'none'}`\n"
        f"- opening grade passed: {opening.get('passed')} "
        f"(empty_book={opening.get('empty_book')})\n"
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

    print(json.dumps({"ok": True, "n_game_fills": payload["n_game_fills"], "mae_clearing": allow}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
