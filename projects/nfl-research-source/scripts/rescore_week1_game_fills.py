"""Counterfactual Week-1 game fill rescore under D-052 (research only).

Rebuilds chrono means with backup-aware attempts + half-step game bias, then
compares would-be side vs settled actuals. Does not rewrite the paper ledger.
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
from game_projections import (  # noqa: E402
    build_chronological_game_forecasts,
    fit_game_calibration,
    last_forward_forecast,
)
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from paper_prop_diagnostics import STAKE_USD, paper_pnl  # noqa: E402
from season_rec_upgrades import apply_family_bias_correction  # noqa: E402

LEDGER = Path("reports/paper-ledger-props-latest.csv")
OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")
OUT_JSON = Path("reports/week1-game-fills-rescore-d052-latest.json")
OUT_MD = Path("reports/week1-game-fills-rescore-d052-latest.md")
OUT_CSV = Path("reports/week1-game-fills-rescore-d052-latest.csv")


def _yes_won(actual: float, line: float) -> bool:
    return bool(float(actual) >= float(line))


def rescore(root: Path, *, schedule_season: int = 2026, week: int = 1) -> dict:
    ledger_path = root / LEDGER
    if not ledger_path.is_file():
        raise SystemExit(f"missing ledger {ledger_path}")
    outcomes_path = root / OUTCOMES
    if not outcomes_path.is_file():
        raise SystemExit(f"missing outcomes {outcomes_path}")
    ledger = pd.read_csv(ledger_path)
    game = ledger[
        (ledger["market_scope"].astype(str).str.lower() == "game")
        & (ledger["status"].astype(str).str.upper() == "SETTLED")
        & (ledger["paper_side"].astype(str).isin(["BUY_YES", "BUY_NO"]))
    ].copy()
    if "week" in game.columns:
        week_hit = game[pd.to_numeric(game["week"], errors="coerce") == int(week)]
        if not week_hit.empty:
            game = week_hit
    if game.empty:
        raise SystemExit("no settled Week game fills to rescore")

    outcomes = pd.read_parquet(outcomes_path)
    cal = fit_game_calibration(outcomes, train_seasons=(2022, 2023, 2024))
    forecasts = build_chronological_game_forecasts(outcomes)
    lookup: dict[tuple[str, str], float] = {}
    source = "none"
    if not forecasts.empty:
        forecasts["season"] = pd.to_numeric(forecasts["season"], errors="coerce")
        forecasts["week"] = pd.to_numeric(forecasts["week"], errors="coerce")
        hit = forecasts[
            (forecasts["season"] == int(schedule_season))
            & (forecasts["week"] == int(week))
            & (forecasts["baseline_status"].astype(str) == "OK")
        ].copy()
        if not hit.empty:
            source = "chrono_same_week"
            for _, row in hit.iterrows():
                mean = row.get("predicted_mean")
                if mean is None or pd.isna(mean):
                    continue
                fam = str(row.get("prop_family") or "")
                adjusted, _flag = apply_family_bias_correction(
                    float(mean), fam, cal, strength=0.50
                )
                lookup[(str(row.get("player_id") or ""), fam)] = float(adjusted)

    # Fallback: last forward mean through prior season + bias (pregame-style).
    if not lookup:
        source = "forward_prior_season_plus_bias"
        prior = int(schedule_season) - 1
        families = sorted(set(game["prop_family"].astype(str)))
        for fam in families:
            try:
                fwd = last_forward_forecast(outcomes, fam, prior_season=prior)
            except Exception:
                continue
            if fwd is None or fwd.empty:
                continue
            for _, row in fwd.iterrows():
                mean = row.get("predicted_mean")
                if mean is None or pd.isna(mean):
                    continue
                adjusted, _flag = apply_family_bias_correction(
                    float(mean), fam, cal, strength=0.50
                )
                lookup[(str(row.get("player_id") or ""), fam)] = float(adjusted)

    # Last resort: ledger model_mean + bias if present.
    if not lookup and "model_mean" in game.columns:
        source = "ledger_mean_plus_bias"
        for _, fill in game.iterrows():
            mean = fill.get("model_mean")
            if mean is None or pd.isna(mean):
                continue
            fam = str(fill.get("prop_family") or "")
            adjusted, _flag = apply_family_bias_correction(
                float(mean), fam, cal, strength=0.50
            )
            lookup[(str(fill.get("player_id") or ""), fam)] = float(adjusted)

    rows: list[dict] = []
    for _, fill in game.iterrows():
        pid = str(fill.get("player_id") or "")
        fam = str(fill.get("prop_family") or "")
        line = fill.get("market_line")
        actual = fill.get("actual_outcome")
        side = str(fill.get("paper_side") or "")
        entry = fill.get("paper_entry_price")
        try:
            line_f = float(line)
            actual_f = float(actual)
            entry_f = float(entry) if entry is not None and not pd.isna(entry) else 0.5
        except (TypeError, ValueError):
            continue
        orig_pnl = float(fill.get("pnl_usd") or 0.0)
        yes = _yes_won(actual_f, line_f)
        new_mean = lookup.get((pid, fam))
        if new_mean is None:
            rows.append(
                {
                    "player_id": pid,
                    "player_name": fill.get("player_name"),
                    "prop_family": fam,
                    "market_line": line_f,
                    "actual_outcome": actual_f,
                    "paper_side": side,
                    "orig_pnl_usd": orig_pnl,
                    "d052_mean": None,
                    "counterfactual_side": None,
                    "counterfactual_pnl_usd": None,
                    "side_changed": False,
                    "note": "no_chrono_mean",
                }
            )
            continue
        # Counterfactual: if mean clears line → BUY_YES else BUY_NO (research proxy).
        cf_side = "BUY_YES" if new_mean >= line_f else "BUY_NO"
        # Opposite-side entry is unknowable without an archived executable quote.
        cf_pnl = paper_pnl(cf_side, entry_f, yes, stake=STAKE_USD) if cf_side == side else None
        rows.append(
            {
                "player_id": pid,
                "player_name": fill.get("player_name"),
                "prop_family": fam,
                "market_line": line_f,
                "actual_outcome": actual_f,
                "paper_side": side,
                "orig_pnl_usd": orig_pnl,
                "d052_mean": new_mean,
                "counterfactual_side": cf_side,
                "counterfactual_pnl_usd": cf_pnl,
                "side_changed": cf_side != side,
                "note": "same_side_only" if cf_side == side else "OPPOSITE_SIDE_QUOTE_UNAVAILABLE",
            }
        )

    frame = pd.DataFrame(rows)
    by_family: dict[str, dict] = {}
    if not frame.empty:
        for fam, g in frame.groupby("prop_family"):
            by_family[str(fam)] = {
                "n": int(len(g)),
                "orig_pnl": float(pd.to_numeric(g["orig_pnl_usd"], errors="coerce").sum()),
                "cf_pnl": complete_counterfactual_sum(g['counterfactual_pnl_usd']),
                "n_priced_counterfactuals": int(g['counterfactual_pnl_usd'].notna().sum()),
                "n_side_changed": int(g["side_changed"].astype(bool).sum()),
                "n_with_mean": int(g["d052_mean"].notna().sum()),
            }

    summary = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-052",
        "schedule_season": int(schedule_season),
        "week": int(week),
        "n_settled_fills": int(len(frame)),
        "orig_pnl_usd": float(pd.to_numeric(frame["orig_pnl_usd"], errors="coerce").sum())
        if not frame.empty
        else 0.0,
        "counterfactual_pnl_usd": complete_counterfactual_sum(frame['counterfactual_pnl_usd'])
        if not frame.empty
        else 0.0,
        "n_side_changed": int(frame["side_changed"].astype(bool).sum()) if not frame.empty else 0,
        "passing_yards": by_family.get("passing_yards"),
        "by_family": by_family,
        "family_bias_used": (cal or {}).get("family_bias") or {},
        "mean_source": source,
        "live_order": False,
        "training_feature": False,
        "note": (
            "Research counterfactual only. Chrono mean + 0.5× game bias vs settled "
            "actuals. Does not rewrite paper-ledger history. Prices never features."
        ),
    }

    for path, kind, payload in [
        (root / OUT_JSON, "json", summary),
        (
            root / OUT_MD,
            "md",
            (
                f"# Week {week} game fills rescore (D-052)\n\n"
                f"- settled fills: **{summary['n_settled_fills']}**\n"
                f"- original PnL: **{summary['orig_pnl_usd']:.3f}**\n"
                f"- counterfactual PnL: **{summary['counterfactual_pnl_usd'] if summary['counterfactual_pnl_usd'] is not None else 'UNAVAILABLE: opposite-side quotes missing'}**\n"
                f"- sides changed: {summary['n_side_changed']}\n"
                f"- passing_yards: {summary.get('passing_yards')}\n"
                f"- live_order: false\n"
            ),
        ),
        (root / OUT_CSV, "csv", frame),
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


def complete_counterfactual_sum(values) -> float | None:
    numeric=pd.to_numeric(values,errors='coerce')
    return float(numeric.sum()) if numeric.notna().all() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--schedule-season", type=int, default=2026)
    parser.add_argument("--week", type=int, default=1)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)
    summary = rescore(root, schedule_season=args.schedule_season, week=args.week)
    print(
        json.dumps(
            {
                "ok": True,
                "n": summary["n_settled_fills"],
                "orig_pnl": summary["orig_pnl_usd"],
                "cf_pnl": summary["counterfactual_pnl_usd"],
                "passing_yards": summary.get("passing_yards"),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
