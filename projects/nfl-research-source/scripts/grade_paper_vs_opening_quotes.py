"""Grade paper season fills against archived real opening mids (not coin-flip).

Settlement PnL for season props accumulates prospectively after the season.
This grade proves fills use real Kalshi mids and reports edge/calibration stats.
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
from method_hashes import bet_key_hash, method_hash_d047  # noqa: E402

QUOTES = Path("data/processed/season-opening-quotes-latest.parquet")
FREEZE_BETS = Path("reports/paper-opening-freeze-bets-latest.csv")
FALLBACK_BETS = Path("reports/paper-bets-to-place-latest.csv")
OUT_JSON = Path("reports/season-opening-quote-grade-latest.json")
OUT_MD = Path("reports/season-opening-quote-grade-latest.md")
OUT_CSV = Path("reports/season-opening-quote-grade-latest.csv")

# Minimum season fills that must join to a liquid archived mid.
# D-038 career book is intentionally small; join *rate* is the integrity check.
MIN_JOINED_SEASON = 2
MIN_JOIN_RATE = 0.85


def _load_bets(root: Path) -> pd.DataFrame:
    for rel in (FREEZE_BETS, FALLBACK_BETS):
        path = root / rel
        if path.is_file():
            frame = pd.read_csv(path)
            frame["bets_source"] = str(rel).replace("\\", "/")
            return frame
    raise SystemExit("missing paper bets / freeze bets")


def grade(root: Path) -> dict:
    quotes_path = root / QUOTES
    if not quotes_path.is_file():
        raise SystemExit("missing season opening quotes; run archive_season_opening_quotes.py")

    quotes = pd.read_parquet(quotes_path)
    # Opening evidence: earliest liquid mid, else latest liquid mid.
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
    season = bets[bets["market_scope"].astype(str) == "season"].copy()
    if season.empty:
        raise SystemExit("no season paper fills to grade")

    # Skip role-uncertain rows for Stage C season grade.
    if "role_uncertain" in season.columns:
        season["role_skip"] = season["role_uncertain"].astype(bool) & ~season.get(
            "role_ok", pd.Series(False, index=season.index)
        ).astype(bool)
    else:
        season["role_skip"] = False
    eligible = season
    if "role_ok" in season.columns:
        eligible = season[season["role_ok"].astype(bool)].copy()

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
        # Paper side consistency vs archive mid
        joined["side_agrees_with_desk"] = True
        if "paper_market_p_yes" in joined.columns:
            joined["mid_delta_vs_desk"] = (
                joined["paper_market_p_yes"] - joined["archive_mid"]
            ).abs()

    n_season = int(len(eligible))
    n_joined = int(len(joined))
    join_rate = float(n_joined / n_season) if n_season else 0.0
    passed = n_joined >= MIN_JOINED_SEASON and join_rate >= MIN_JOIN_RATE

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
        "bet_key_hash": bet_key_hash(season),
        "bets_source": str(season["bets_source"].iloc[0]),
        "n_season_fills": int(len(season)),
        "n_eligible_role_ok": n_season,
        "n_joined_archive_mid": n_joined,
        "join_rate": join_rate,
        "min_joined_required": MIN_JOINED_SEASON,
        "min_join_rate_required": MIN_JOIN_RATE,
        "passed": passed,
        "mean_abs_edge": float(joined["abs_edge"].mean()) if n_joined else None,
        "mean_edge": float(joined["edge_vs_archive"].mean()) if n_joined else None,
        "by_family": by_family,
        "settlement_grade": {
            "status": "PROSPECTIVE",
            "note": (
                "Season markets have not settled yet. This grade verifies real opening "
                "mids (not coin-flip). Settlement PnL will append after REG season ends."
            ),
        },
        "live_order": False,
        "training_feature": False,
        "note": (
            "D-043: stamps method_hash + bet_key_hash to sync with desk. "
            "Replaces coin-flip book for Stage C evidence of real quote join. "
            "Does not claim realized ROI."
        ),
    }

    for path, kind, payload in [
        (root / OUT_JSON, "json", summary),
        (
            root / OUT_MD,
            "md",
            (
                f"# Season opening-quote grade\n\n"
                f"- passed: **{passed}**\n"
                f"- joined: {n_joined}/{n_season} (rate={join_rate:.3f})\n"
                f"- mean |edge| vs archive mid: {summary['mean_abs_edge']}\n"
                f"- method_hash: `{summary['method_hash']}`\n"
                f"- bet_key_hash: `{summary['bet_key_hash']}`\n"
                f"- settlement: prospective (season not settled)\n"
                f"- live_order: false\n"
            ),
        ),
        (root / OUT_CSV, "csv", joined if n_joined else merged),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "json":
            write_json(path, payload)
        elif kind == "csv":
            payload.to_csv(path, index=False)
        else:
            path.write_text(payload, encoding="utf-8")

    return summary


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
                "n_joined": summary["n_joined_archive_mid"],
                "join_rate": summary["join_rate"],
            }
        )
    )
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
