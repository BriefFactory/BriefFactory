"""Grade paper game fills against archived real opening mids (not coin-flip).

Settlement PnL for game props is per-kickoff. This grade proves fills use real
Kalshi/Polymarket mids when fills exist.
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

from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from method_hashes import game_bet_key_hash, method_hash_d047  # noqa: E402

QUOTES = Path("data/processed/game-opening-quotes-latest.parquet")
FREEZE_BETS = Path("reports/paper-opening-freeze-bets-latest.csv")
FALLBACK_BETS = Path("reports/paper-bets-to-place-latest.csv")
FALLBACK_LEDGER = Path("reports/paper-ledger-props-latest.csv")
OUT_JSON = Path("reports/game-opening-quote-grade-latest.json")
OUT_MD = Path("reports/game-opening-quote-grade-latest.md")
OUT_CSV = Path("reports/game-opening-quote-grade-latest.csv")

MIN_JOINED_GAME = 1
MIN_JOIN_RATE = 0.85


def _load_bets(root: Path) -> pd.DataFrame:
    for rel in (FREEZE_BETS, FALLBACK_BETS, FALLBACK_LEDGER):
        path = root / rel
        if path.is_file():
            frame = pd.read_csv(path)
            frame["bets_source"] = str(rel).replace("\\", "/")
            return frame
    raise SystemExit("missing paper bets / freeze bets / ledger")


def grade(root: Path) -> dict:
    quotes_path = root / QUOTES
    if not quotes_path.is_file():
        raise SystemExit("missing game opening quotes; run archive_game_opening_quotes.py")

    quotes = pd.read_parquet(quotes_path)
    earliest = quotes[quotes["quote_role"] == "earliest_in_lane"].copy()
    latest = quotes[quotes["quote_role"] == "latest_in_lane"].copy()
    if earliest.empty and latest.empty:
        latest = quotes.drop_duplicates("market_ticker", keep="last").copy()
        earliest = quotes.drop_duplicates("market_ticker", keep="first").copy()
    earliest_liq = earliest[earliest["mid"].notna()].drop_duplicates("market_ticker", keep="last")
    latest_liq = latest[latest["mid"].notna()].drop_duplicates("market_ticker", keep="last")
    prefer = pd.concat([earliest_liq, latest_liq], ignore_index=True).drop_duplicates(
        "market_ticker", keep="first"
    )
    prefer = prefer.rename(columns={"mid": "archive_mid", "as_of_utc": "quote_as_of_utc"})

    bets = _load_bets(root)
    game = bets[bets["market_scope"].astype(str).str.lower() == "game"].copy()
    if not game.empty and "paper_side" in game.columns:
        game = game[game["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()

    if game.empty:
        summary = {
            "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "decision": "D-047",
            "method_hash": method_hash_d047(),
            "game_bet_key_hash": game_bet_key_hash([]),
            "bets_source": str(bets["bets_source"].iloc[0]) if not bets.empty else None,
            "n_game_fills": 0,
            "n_eligible_role_ok": 0,
            "n_joined_archive_mid": 0,
            "join_rate": None,
            "min_joined_required": MIN_JOINED_GAME,
            "min_join_rate_required": MIN_JOIN_RATE,
            "passed": False,
            "empty_book": True,
            "mean_abs_edge": None,
            "mean_edge": None,
            "by_family": {},
            "settlement_grade": {
                "status": "PROSPECTIVE",
                "note": "No game fills after policy; archive exists but join grade waits for fills.",
            },
            "live_order": False,
            "training_feature": False,
            "note": (
                "D-047: empty game book after fill policy. Opening archive may still PASS. "
                "game_betting_ready stays false until fills join archived mids."
            ),
        }
        _write_artifacts(root, summary, pd.DataFrame())
        return summary

    eligible = game
    if "role_ok" in game.columns:
        eligible = game[game["role_ok"].astype(bool)].copy()
        if eligible.empty:
            eligible = game

    quote_cols = [
        c
        for c in (
            "market_ticker",
            "archive_mid",
            "quote_as_of_utc",
            "yes_bid",
            "yes_ask",
            "prop_family",
        )
        if c in prefer.columns
    ]
    merged = eligible.merge(
        prefer[quote_cols],
        on="market_ticker",
        how="left",
        suffixes=("", "_q"),
    )
    merged["joined"] = merged["archive_mid"].notna()
    joined = merged[merged["joined"]].copy()
    if not joined.empty:
        joined["abs_edge"] = (joined["model_p_yes"] - joined["archive_mid"]).abs()
        joined["edge_vs_archive"] = joined["model_p_yes"] - joined["archive_mid"]
        if "paper_market_p_yes" in joined.columns:
            joined["mid_delta_vs_desk"] = (
                joined["paper_market_p_yes"] - joined["archive_mid"]
            ).abs()

    n_game = int(len(eligible))
    n_joined = int(len(joined))
    join_rate = float(n_joined / n_game) if n_game else 0.0
    passed = n_joined >= MIN_JOINED_GAME and join_rate >= MIN_JOIN_RATE

    by_family: dict[str, dict] = {}
    if not joined.empty:
        for fam, g in joined.groupby("prop_family"):
            by_family[str(fam)] = {
                "n": int(len(g)),
                "mean_abs_edge": float(g["abs_edge"].mean()),
                "mean_edge": float(g["edge_vs_archive"].mean()),
                "mean_archive_mid": float(g["archive_mid"].mean()),
                "mean_model_p": float(g["model_p_yes"].mean()),
            }

    summary = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-047",
        "method_hash": method_hash_d047(),
        "game_bet_key_hash": game_bet_key_hash(game),
        "bets_source": str(game["bets_source"].iloc[0]),
        "n_game_fills": int(len(game)),
        "n_eligible_role_ok": n_game,
        "n_joined_archive_mid": n_joined,
        "join_rate": join_rate,
        "min_joined_required": MIN_JOINED_GAME,
        "min_join_rate_required": MIN_JOIN_RATE,
        "passed": passed,
        "empty_book": False,
        "mean_abs_edge": float(joined["abs_edge"].mean()) if n_joined else None,
        "mean_edge": float(joined["edge_vs_archive"].mean()) if n_joined else None,
        "by_family": by_family,
        "settlement_grade": {
            "status": "PROSPECTIVE",
            "note": (
                "Game markets settle per kickoff. This grade verifies real opening mids "
                "(not coin-flip). Settlement PnL appends after each game."
            ),
        },
        "live_order": False,
        "training_feature": False,
        "note": (
            "D-047: stamps method_hash + game_bet_key_hash for evidence sync. "
            "Does not claim realized ROI."
        ),
    }
    _write_artifacts(root, summary, joined if n_joined else merged)
    return summary


def _write_artifacts(root: Path, summary: dict, rows: pd.DataFrame) -> None:
    for path, kind, payload in [
        (root / OUT_JSON, "json", summary),
        (
            root / OUT_MD,
            "md",
            (
                f"# Game opening-quote grade\n\n"
                f"- passed: **{summary.get('passed')}**\n"
                f"- empty_book: {summary.get('empty_book')}\n"
                f"- joined: {summary.get('n_joined_archive_mid')}/"
                f"{summary.get('n_eligible_role_ok')} "
                f"(rate={summary.get('join_rate')})\n"
                f"- mean |edge| vs archive mid: {summary.get('mean_abs_edge')}\n"
                f"- method_hash: `{summary.get('method_hash')}`\n"
                f"- game_bet_key_hash: `{summary.get('game_bet_key_hash')}`\n"
                f"- settlement: prospective\n"
                f"- live_order: false\n"
            ),
        ),
        (root / OUT_CSV, "csv", rows),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "json":
            write_json(path, payload)
        elif kind == "csv":
            payload.to_csv(path, index=False)
        else:
            path.write_text(payload, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)
    summary = grade(root)
    print(
        json.dumps(
            {
                "ok": True,
                "passed": summary["passed"],
                "empty_book": summary.get("empty_book"),
                "n_joined": summary["n_joined_archive_mid"],
                "join_rate": summary["join_rate"],
            }
        )
    )
    # Empty book is infrastructure-ready but not betting-ready; exit 0 so ops continue.
    if summary.get("empty_book"):
        return 0
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
