"""Grade game projections on a chronological holdout (2025 REG).

Trains calibration on 2022–2024 game-level residuals; scores 2025 per-game MAE.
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

from box_score_baseline import ATTEMPT_BINS, attach_attempts  # noqa: E402
from common import utc_now, write_json  # noqa: E402
from game_projections import (  # noqa: E402
    FILL_ELIGIBLE_MIN_PRIOR_GAMES,
    GAME_FAMILY_MAE_LIMITS,
    build_chronological_game_forecasts,
    calibrated_game_sigma,
    fit_game_calibration,
)
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from paper_prop_diagnostics import (  # noqa: E402
    PAPER_EDGE_THRESHOLD,
    STAKE_USD,
    model_p_at_least,
    paper_pnl,
    paper_side,
)

OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")
OUT_JSON = Path("reports/game-projection-grade-2025-latest.json")
OUT_MD = Path("reports/game-projection-grade-2025-latest.md")
OUT_CSV = Path("reports/game-projection-grade-2025-rows.csv")
CAL_JSON = Path("reports/game-projection-calibration-latest.json")

FAMILY_LINES: dict[str, list[float]] = {
    "passing_yards": [199.5, 224.5, 249.5, 274.5, 299.5],
    "rushing_yards": [39.5, 49.5, 59.5, 69.5, 79.5],
    "receiving_yards": [39.5, 49.5, 59.5, 69.5, 79.5],
    "receptions": [2.5, 3.5, 4.5, 5.5, 6.5],
    "passing_tds": [0.5, 1.5, 2.5],
    "rushing_tds": [0.5, 1.5],
    "receiving_tds": [0.5, 1.5],
}


def _require(path: Path, root: Path) -> Path:
    full = root / path
    if not full.is_file():
        raise FileNotFoundError(f"missing required artifact: {path}")
    return full


def _family_stats(chunk: pd.DataFrame) -> dict[str, float | int]:
    return {
        "n": int(len(chunk)),
        "mae": float(chunk["abs_error"].mean()),
        "bias": float(chunk["error"].mean()),
        "rmse": float((chunk["error"] ** 2).mean() ** 0.5),
    }


def grade_game_projections(
    outcomes: pd.DataFrame,
    *,
    holdout_season: int = 2025,
    train_seasons: tuple[int, ...] = (2022, 2023, 2024),
    root: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    inactives = pd.DataFrame()
    if root is not None:
        for rel in ("data/canonical/nfl-inactives.parquet", "data/canonical/nfl-inactives-latest.parquet"):
            path = root / rel
            if path.is_file():
                try:
                    inactives = pd.read_parquet(path)
                    break
                except Exception:
                    inactives = pd.DataFrame()

    calibration = fit_game_calibration(outcomes, train_seasons=train_seasons, inactives=inactives)
    forecasts = build_chronological_game_forecasts(outcomes, inactives=inactives)
    if forecasts.empty:
        return pd.DataFrame(), {"ok": False, "reason": "no forecasts"}

    holdout = forecasts.loc[
        (pd.to_numeric(forecasts["season"], errors="coerce") == int(holdout_season))
        & (forecasts["baseline_status"].astype(str) == "OK")
        & forecasts["predicted_mean"].notna()
        & forecasts["official_outcome"].notna()
    ].copy()
    if holdout.empty:
        return pd.DataFrame(), {"ok": False, "reason": "empty holdout"}

    holdout["projected"] = pd.to_numeric(holdout["predicted_mean"], errors="coerce")
    holdout["actual"] = pd.to_numeric(holdout["official_outcome"], errors="coerce")
    holdout["error"] = holdout["actual"] - holdout["projected"]
    holdout["abs_error"] = holdout["error"].abs()
    holdout["prior_n"] = pd.to_numeric(holdout.get("prior_n"), errors="coerce").fillna(0)
    holdout["fill_eligible"] = holdout["prior_n"] >= float(FILL_ELIGIBLE_MIN_PRIOR_GAMES)

    scored = holdout.copy()
    if "display_name" in scored.columns:
        scored["player_name"] = scored["display_name"]
    scored["model_sigma"] = [
        calibrated_game_sigma(str(r["prop_family"]), float(r["projected"]), calibration)
        for r in scored.to_dict(orient="records")
    ]

    by_family: dict[str, dict] = {}
    by_family_fill_eligible: dict[str, dict] = {}
    families_clearing_limits: dict[str, dict] = {}
    for family, chunk in scored.groupby("prop_family"):
        fam = str(family)
        by_family[fam] = _family_stats(chunk)
        eligible = chunk.loc[chunk["fill_eligible"].astype(bool)]
        if not eligible.empty:
            by_family_fill_eligible[fam] = _family_stats(eligible)
        limit = GAME_FAMILY_MAE_LIMITS.get(fam)
        stats = by_family_fill_eligible.get(fam) or by_family.get(fam)
        if limit is not None and stats:
            families_clearing_limits[fam] = {
                "mae": float(stats["mae"]),
                "limit": float(limit),
                "clears": bool(float(stats["mae"]) <= float(limit)),
                "n": int(stats["n"]),
                "slice": "fill_eligible" if fam in by_family_fill_eligible else "all",
            }

    passing_attempt_slices: dict[str, object] = {}
    py = scored.loc[scored["prop_family"].astype(str) == "passing_yards"].copy()
    if not py.empty:
        with_att = attach_attempts(py, outcomes)
        err = (with_att["projected"] - with_att["actual"]).abs()
        for name, lo, hi in ATTEMPT_BINS:
            mask = pd.to_numeric(with_att.get("attempts"), errors="coerce").ge(lo) & pd.to_numeric(
                with_att.get("attempts"), errors="coerce"
            ).lt(hi)
            hit = err.loc[mask]
            passing_attempt_slices[name] = {
                "n": int(mask.sum()),
                "mae": None if hit.empty else round(float(hit.mean()), 4),
            }

    fill_rows: list[dict] = []
    for row in scored.loc[scored["fill_eligible"].astype(bool)].to_dict(orient="records"):
        family = str(row["prop_family"])
        lines = FAMILY_LINES.get(family) or []
        mean = float(row["projected"])
        sigma = float(row["model_sigma"])
        actual = float(row["actual"])
        best = None
        for line in lines:
            model_p = model_p_at_least(mean, sigma, line)
            side = paper_side(model_p, 0.5, threshold=PAPER_EDGE_THRESHOLD)
            if side not in ("BUY_YES", "BUY_NO"):
                continue
            edge = model_p - 0.5
            cand = {
                "player_id": row["player_id"],
                "player_name": row.get("player_name"),
                "prop_family": family,
                "market_line": line,
                "model_p_yes": model_p,
                "market_p_yes": 0.5,
                "paper_edge_yes": edge,
                "paper_side": side,
                "yes_won": actual >= line,
            }
            if best is None or abs(edge) > abs(best["paper_edge_yes"]):
                best = cand
        if best is not None:
            best["paper_entry_price"] = 0.5
            best["pnl_usd"] = paper_pnl(best["paper_side"], 0.5, best["yes_won"], stake=STAKE_USD)
            best["stake_usd"] = STAKE_USD
            fill_rows.append(best)

    fills = pd.DataFrame(fill_rows)
    paper = {
        "counterfactual_market": "flat_0.5_coin_flip_book",
        "note": (
            "No 2025 opening game-quote archive graded here. Paper PnL is vs a coin-flip "
            "book only — not vs real opening prices."
        ),
        "n_fills": int(len(fills)),
        "pnl_usd": float(fills["pnl_usd"].sum()) if not fills.empty else 0.0,
        "record": None,
        "roi_on_stake": None,
    }
    if not fills.empty:
        won = []
        for r in fills.to_dict(orient="records"):
            won.append(bool(r["yes_won"]) if r["paper_side"] == "BUY_YES" else not bool(r["yes_won"]))
        paper["n_wins"] = int(sum(won))
        paper["n_losses"] = int(len(won) - sum(won))
        paper["record"] = f"{paper['n_wins']}-{paper['n_losses']}"
        stake_total = float(len(fills) * STAKE_USD)
        paper["roi_on_stake"] = float(paper["pnl_usd"] / stake_total) if stake_total else None

    summary = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-047",
        "holdout_season": int(holdout_season),
        "train_seasons": list(train_seasons),
        "n_scored": int(len(scored)),
        "overall_mae": float(scored["abs_error"].mean()) if not scored.empty else None,
        "overall_bias": float(scored["error"].mean()) if not scored.empty else None,
        "overall_mae_fill_eligible": float(
            scored.loc[scored["fill_eligible"].astype(bool), "abs_error"].mean()
        )
        if scored["fill_eligible"].any()
        else None,
        "by_family": by_family,
        "by_family_fill_eligible": by_family_fill_eligible,
        "families_clearing_mae_limits": families_clearing_limits,
        "mae_limits": GAME_FAMILY_MAE_LIMITS,
        "passing_yards_holdout_by_attempts": passing_attempt_slices,
        "calibration_used": {
            "train_seasons": calibration.get("train_seasons"),
            "family_sigma": calibration.get("family_sigma"),
            "family_mae": calibration.get("family_mae"),
        },
        "calibration_artifact": calibration,
        "paper_vs_coin_flip": paper,
        "edge_threshold": PAPER_EDGE_THRESHOLD,
        "fill_eligible_min_prior_games": int(FILL_ELIGIBLE_MIN_PRIOR_GAMES),
        "training_feature": False,
        "live_order": False,
        "game_betting_ready": False,
        "note": (
            "Chronological per-game baselines (passing=attempts×YPA). Fill-eligible slice "
            "requires prior_n >= 5. Use families_clearing_mae_limits for provisional allow-list."
        ),
    }
    return scored, summary


def _md(summary: dict) -> str:
    lines = [
        "# Game projection grade (2025 holdout)",
        "",
        f"- Holdout season: **{summary.get('holdout_season')}**",
        f"- Train seasons: **{summary.get('train_seasons')}**",
        f"- Scored game rows: **{summary.get('n_scored')}**",
        f"- Overall MAE: **{summary.get('overall_mae')}**",
        f"- Overall MAE (fill-eligible): **{summary.get('overall_mae_fill_eligible')}**",
        f"- Overall bias: **{summary.get('overall_bias')}**",
        "",
        "## By family",
        "",
    ]
    for family, stats in sorted((summary.get("by_family") or {}).items()):
        lines.append(
            f"- `{family}`: n={stats['n']} MAE={stats['mae']:.2f} bias={stats['bias']:.2f} RMSE={stats['rmse']:.2f}"
        )
    eligible = summary.get("by_family_fill_eligible") or {}
    if eligible:
        lines.extend(["", "## By family (fill-eligible)", ""])
        for family, stats in sorted(eligible.items()):
            lines.append(
                f"- `{family}`: n={stats['n']} MAE={stats['mae']:.2f} bias={stats['bias']:.2f} RMSE={stats['rmse']:.2f}"
            )
    clearing = summary.get("families_clearing_mae_limits") or {}
    if clearing:
        lines.extend(["", "## MAE limit check (D-047)", ""])
        for family, stats in sorted(clearing.items()):
            mark = "PASS" if stats.get("clears") else "FAIL"
            lines.append(
                f"- `{family}` [{mark}]: MAE={stats['mae']:.2f} limit={stats['limit']} n={stats['n']} ({stats['slice']})"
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
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade game projections on 2025 holdout")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--holdout-season", type=int, default=2025)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    outcomes = pd.read_parquet(_require(OUTCOMES, root))
    scored, summary = grade_game_projections(outcomes, holdout_season=args.holdout_season, root=root)
    full_cal = summary.pop("calibration_artifact", {}) or {}

    for path, kind, payload in [
        (root / OUT_CSV, "csv", scored),
        (root / OUT_JSON, "json", summary),
        (root / OUT_MD, "md", _md(summary)),
        (root / CAL_JSON, "json", full_cal),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "csv":
            payload.to_csv(path, index=False)
        elif kind == "json":
            write_json(path, payload)
        else:
            path.write_text(payload, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "n_scored": summary.get("n_scored"),
                "overall_mae": summary.get("overall_mae"),
                "families_clearing": {
                    k: v.get("clears")
                    for k, v in (summary.get("families_clearing_mae_limits") or {}).items()
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
