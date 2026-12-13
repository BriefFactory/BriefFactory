"""Grade season projections on the prior season (research holdout).

Builds projections from 2024 -> scores vs 2025 actuals.
Also simulates paper fills on standard ladder lines vs a coin-flip book (p=0.5)
because historical opening market prices are not in-lane yet.

No market prices as training features. No live orders.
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
from paper_prop_diagnostics import (  # noqa: E402
    PAPER_EDGE_THRESHOLD,
    STAKE_USD,
    model_p_at_least,
    paper_pnl,
    paper_side,
)
from season_projections import (  # noqa: E402
    calibrated_season_sigma,
    fit_season_calibration,
    player_season_stats,
    project_season_from_prior,
    _grade_roles_from_prior,
)

OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")
OUT_JSON = Path("reports/season-projection-grade-2025-latest.json")
OUT_MD = Path("reports/season-projection-grade-2025-latest.md")
OUT_CSV = Path("reports/season-projection-grade-2025-rows.csv")

# Representative Kalshi-style season ladders by family (research only).
FAMILY_LINES: dict[str, list[float]] = {
    "passing_yards": [3000.0, 3500.0, 4000.0, 4500.0],
    "rushing_yards": [750.0, 1000.0, 1250.0, 1500.0],
    "receiving_yards": [750.0, 1000.0, 1250.0, 1500.0],
    "receptions": [75.0, 100.0, 120.0],
    "passing_tds": [20.0, 25.0, 30.0, 35.0],
    "rushing_tds": [8.0, 10.0, 12.0, 14.0],
    "receiving_tds": [6.0, 8.0, 10.0, 12.0],
}


def _require(path: Path, root: Path) -> Path:
    full = root / path
    if not full.is_file():
        raise FileNotFoundError(f"missing required artifact: {path}")
    return full


def grade_projections(
    outcomes: pd.DataFrame,
    *,
    prior_season: int = 2024,
    actual_season: int = 2025,
    root: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    # Fit calibration excluding the actual_season pair when possible.
    pairs = [(2022, 2023), (2023, 2024)]
    if prior_season >= 2024:
        pairs = [(2022, 2023), (2023, 2024)]
    calibration = fit_season_calibration(outcomes, train_pairs=pairs)

    # Historical roles: attempt-leader QBs as rank-1; others assumed primary.
    prior_stats = player_season_stats(outcomes, prior_season)
    roles = _grade_roles_from_prior(prior_stats, outcomes, prior_season)

    # D-043: attach structural bundles when root is provided (exact-policy scaffold).
    d040_bundle = None
    context_bundle = None
    if root is not None:
        try:
            from season_long_features_d040 import build_d040_bundle

            d040_bundle = build_d040_bundle(
                root,
                prior_season=prior_season,
                schedule_season=actual_season,
                prior_rec_stats=prior_stats,
            )
        except Exception:
            d040_bundle = None
        try:
            from team_context_features import build_context_bundle

            context_bundle = build_context_bundle(
                root,
                prior_season=prior_season,
                schedule_season=actual_season,
            )
        except Exception:
            context_bundle = None

    preds = project_season_from_prior(
        outcomes,
        prior_season=prior_season,
        roles=roles,
        calibration=calibration,
        context_bundle=context_bundle,
        d040_bundle=d040_bundle,
    )
    actual = player_season_stats(outcomes, actual_season)
    if preds.empty or actual.empty:
        return pd.DataFrame(), {"ok": False, "reason": "missing preds or actuals"}

    actual_map = {
        (str(r["player_id"]), str(r["prop_family"])): r for r in actual.to_dict(orient="records")
    }
    rows: list[dict] = []
    for pred in preds.to_dict(orient="records"):
        key = (str(pred["player_id"]), str(pred["prop_family"]))
        act = actual_map.get(key)
        if act is None:
            continue
        projected = float(pred["model_mean"])
        actual_total = float(act["season_total"])
        family = str(pred["prop_family"])
        sigma = calibrated_season_sigma(
            family, projected, calibration, role_uncertain=bool(pred.get("role_uncertain"))
        )
        rows.append(
            {
                "player_id": key[0],
                "player_name": pred.get("player_name") or act.get("display_name"),
                "prop_family": family,
                "projected": projected,
                "actual": actual_total,
                "error": actual_total - projected,
                "abs_error": abs(actual_total - projected),
                "prior_season_total": pred.get("prior_season_total"),
                "expected_games": pred.get("expected_games"),
                "model_sigma": sigma,
                "role_ok": bool(pred.get("role_ok")),
                "season_fill_ok": bool(pred.get("season_fill_ok")),
                "prediction_basis": pred.get("prediction_basis"),
                "role_flags": pred.get("role_flags"),
            }
        )
    scored = pd.DataFrame(rows)
    by_family: dict[str, dict] = {}
    by_family_fullish: dict[str, dict] = {}
    by_family_fill_eligible: dict[str, dict] = {}
    by_family_fill_eligible_all: dict[str, dict] = {}
    fullish = pd.DataFrame()
    if not scored.empty:
        for family, chunk in scored.groupby("prop_family"):
            by_family[str(family)] = {
                "n": int(len(chunk)),
                "mae": float(chunk["abs_error"].mean()),
                "bias": float(chunk["error"].mean()),
                "rmse": float((chunk["error"] ** 2).mean() ** 0.5),
            }
        actual_games = actual[["player_id", "prop_family", "n_games"]].rename(
            columns={"n_games": "actual_games"}
        )
        scored = scored.merge(actual_games, on=["player_id", "prop_family"], how="left")
        fullish = scored.loc[scored["actual_games"].fillna(0) >= 10].copy()
        if not fullish.empty:
            for family, chunk in fullish.groupby("prop_family"):
                by_family_fullish[str(family)] = {
                    "n": int(len(chunk)),
                    "mae": float(chunk["abs_error"].mean()),
                    "bias": float(chunk["error"].mean()),
                    "rmse": float((chunk["error"] ** 2).mean() ** 0.5),
                }
        # Fill-eligible slice matches desk gates (season_fill_ok) + actual games.
        eligible = fullish.loc[fullish["season_fill_ok"].astype(bool)].copy()
        if not eligible.empty:
            for family, chunk in eligible.groupby("prop_family"):
                by_family_fill_eligible[str(family)] = {
                    "n": int(len(chunk)),
                    "mae": float(chunk["abs_error"].mean()),
                    "bias": float(chunk["error"].mean()),
                    "rmse": float((chunk["error"] ** 2).mean() ** 0.5),
                }
        # D-043 R-03: fill-eligible at preseason — no look-ahead on actual games.
        preseason_eligible = scored.loc[scored["season_fill_ok"].astype(bool)].copy()
        if not preseason_eligible.empty:
            for family, chunk in preseason_eligible.groupby("prop_family"):
                by_family_fill_eligible_all[str(family)] = {
                    "n": int(len(chunk)),
                    "mae": float(chunk["abs_error"].mean()),
                    "bias": float(chunk["error"].mean()),
                    "rmse": float((chunk["error"] ** 2).mean() ** 0.5),
                }

    # Ladder paper grade vs coin-flip book (market_p=0.5). Not a real market grade.
    fill_rows: list[dict] = []
    for row in scored.to_dict(orient="records"):
        family = str(row["prop_family"])
        lines = FAMILY_LINES.get(family) or []
        mean = float(row["projected"])
        sigma = float(row["model_sigma"])
        actual_total = float(row["actual"])
        best = None
        for line in lines:
            model_p = model_p_at_least(mean, sigma, line)
            side = paper_side(model_p, 0.5, threshold=PAPER_EDGE_THRESHOLD)
            if side not in ("BUY_YES", "BUY_NO"):
                continue
            edge = model_p - 0.5
            cand = {
                "player_id": row["player_id"],
                "player_name": row["player_name"],
                "prop_family": family,
                "market_line": line,
                "model_p_yes": model_p,
                "market_p_yes": 0.5,
                "paper_edge_yes": edge,
                "paper_side": side,
                "yes_won": actual_total >= line,
            }
            if best is None or abs(edge) > abs(best["paper_edge_yes"]):
                best = cand
        if best is not None:
            entry = 0.5
            best["paper_entry_price"] = entry
            best["pnl_usd"] = paper_pnl(best["paper_side"], entry, best["yes_won"], stake=STAKE_USD)
            best["stake_usd"] = STAKE_USD
            fill_rows.append(best)

    fills = pd.DataFrame(fill_rows)
    paper = {
        "counterfactual_market": "flat_0.5_coin_flip_book",
        "note": (
            "No 2025 opening Kalshi/Polymarket season quotes archived in-lane yet. "
            "Paper PnL here is vs a coin-flip book only — not vs real opening prices."
        ),
        "n_fills": int(len(fills)),
        "n_wins": int(fills["yes_won"].eq(True).sum()) if not fills.empty else 0,
        # win for BUY_YES if yes_won; for BUY_NO if not yes_won
        "record": None,
        "pnl_usd": float(fills["pnl_usd"].sum()) if not fills.empty else 0.0,
        "roi_on_stake": None,
    }
    if not fills.empty:
        won = []
        for r in fills.to_dict(orient="records"):
            if r["paper_side"] == "BUY_YES":
                won.append(bool(r["yes_won"]))
            else:
                won.append(not bool(r["yes_won"]))
        fills["won"] = won
        paper["n_wins"] = int(sum(won))
        paper["n_losses"] = int(len(won) - sum(won))
        paper["record"] = f"{paper['n_wins']}-{paper['n_losses']}"
        stake_total = float(len(fills) * STAKE_USD)
        paper["pnl_usd"] = float(fills["pnl_usd"].sum())
        paper["roi_on_stake"] = float(paper["pnl_usd"] / stake_total) if stake_total else None

    summary = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-043",
        "prior_season": prior_season,
        "actual_season": actual_season,
        "n_scored": int(len(scored)),
        "overall_mae": float(scored["abs_error"].mean()) if not scored.empty else None,
        "overall_bias": float(scored["error"].mean()) if not scored.empty else None,
        "by_family": by_family,
        "by_family_actual_games_ge_10": by_family_fullish,
        "by_family_fill_eligible_actual_games_ge_10": by_family_fill_eligible,
        "by_family_fill_eligible": by_family_fill_eligible_all,
        "overall_mae_actual_games_ge_10": float(fullish["abs_error"].mean()) if not fullish.empty else None,
        "calibration_used": {
            "train_pairs": calibration.get("train_pairs"),
            "family_sigma": calibration.get("family_sigma"),
            "family_mae": calibration.get("family_mae"),
        },
        "paper_vs_coin_flip": paper,
        "edge_threshold": PAPER_EDGE_THRESHOLD,
        "training_feature": False,
        "live_order": False,
        "betting_ready": False,
        "d040_bundle_ok": d040_bundle is not None,
        "context_bundle_ok": context_bundle is not None,
        "exact_policy_note": (
            "D-043 scaffold: attaches d040/context when root provided. "
            "Historical OurLads/vacancy still approximate vs live desk. "
            "Use fill-eligible MAE for readiness. Rush fills blocked on desk."
        ),
        "note": (
            "passing_yards uses v2 (attempts×YPA + injury rebound). Allow-list must use "
            "by_family_fill_eligible_actual_games_ge_10 for all families (D-043). "
            "Coin-flip paper PnL is secondary."
        ),
    }
    return scored, summary


def _md(summary: dict) -> str:
    lines = [
        "# Season projection grade (2025 holdout)",
        "",
        f"- Prior season: **{summary.get('prior_season')}**",
        f"- Actual season: **{summary.get('actual_season')}**",
        f"- Scored players/families: **{summary.get('n_scored')}**",
        f"- Overall MAE: **{summary.get('overall_mae')}**",
        f"- Overall MAE (actual games ≥ 10): **{summary.get('overall_mae_actual_games_ge_10')}**",
        f"- Overall bias (actual-projected): **{summary.get('overall_bias')}**",
        f"- Betting ready: **{summary.get('betting_ready')}**",
        "",
        "## By family",
        "",
    ]
    for family, stats in sorted((summary.get("by_family") or {}).items()):
        lines.append(
            f"- `{family}`: n={stats['n']} MAE={stats['mae']:.1f} bias={stats['bias']:.1f} RMSE={stats['rmse']:.1f}"
        )
    fullish = summary.get("by_family_actual_games_ge_10") or {}
    if fullish:
        lines.extend(["", "## By family (actual games ≥ 10)", ""])
        for family, stats in sorted(fullish.items()):
            lines.append(
                f"- `{family}`: n={stats['n']} MAE={stats['mae']:.1f} bias={stats['bias']:.1f} RMSE={stats['rmse']:.1f}"
            )
    eligible = summary.get("by_family_fill_eligible_actual_games_ge_10") or {}
    if eligible:
        lines.extend(["", "## By family (fill-eligible ∩ actual games ≥ 10)", ""])
        for family, stats in sorted(eligible.items()):
            lines.append(
                f"- `{family}`: n={stats['n']} MAE={stats['mae']:.1f} bias={stats['bias']:.1f} RMSE={stats['rmse']:.1f}"
            )
    paper = summary.get("paper_vs_coin_flip") or {}
    lines.extend(
        [
            "",
            "## Paper vs coin-flip book (not real opening markets)",
            "",
            f"- Fills: {paper.get('n_fills')}",
            f"- Record: {paper.get('record')}",
            f"- PnL: {paper.get('pnl_usd')}",
            f"- ROI: {paper.get('roi_on_stake')}",
            f"- Note: {paper.get('note')}",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade season projections on 2025")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    outcomes = pd.read_parquet(_require(OUTCOMES, root))
    scored, summary = grade_projections(outcomes, root=root)

    for path, kind, payload in [
        (root / OUT_CSV, "csv", scored),
        (root / OUT_JSON, "json", summary),
        (root / OUT_MD, "md", _md(summary)),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "csv":
            payload.to_csv(path, index=False)
        elif kind == "json":
            write_json(path, payload)
        else:
            path.write_text(payload, encoding="utf-8")

    print(json.dumps({"ok": True, "n_scored": summary.get("n_scored"), "overall_mae": summary.get("overall_mae"), "paper_fills": (summary.get("paper_vs_coin_flip") or {}).get("n_fills")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
