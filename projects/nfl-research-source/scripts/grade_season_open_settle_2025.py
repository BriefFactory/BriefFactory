"""D-043: 2025 open→settle smoke test for the season filter stack.

Not an exact-policy holdout (coin-flip mid = 0.5 research proxy). Prefer
`grade_season_projections.py` + opening-quote grade for evidence.

No market prices as training features. No live orders. Not claimed ROI.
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
    diagnose_row,
    paper_pnl,
)
from season_projections import (  # noqa: E402
    calibrated_season_sigma,
    fit_season_calibration,
    player_season_stats,
    project_season_from_prior,
    _grade_roles_from_prior,
)
from season_rec_upgrades import (  # noqa: E402
    apply_season_policy,
    rung_score,
)
from method_hashes import method_hash_d043  # noqa: E402

OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")
OUT_JSON = Path("reports/season-open-settle-2025-latest.json")
OUT_MD = Path("reports/season-open-settle-2025-latest.md")
OUT_CSV = Path("reports/season-open-settle-2025-rows.csv")

FAMILY_LINES: dict[str, list[float]] = {
    "passing_yards": [3000.0, 3500.0, 4000.0, 4500.0],
    "rushing_yards": [750.0, 1000.0, 1250.0, 1500.0],
    "receiving_yards": [750.0, 1000.0, 1250.0, 1500.0],
    "receptions": [75.0, 100.0, 120.0],
    "passing_tds": [20.0, 25.0, 30.0, 35.0],
    "rushing_tds": [8.0, 10.0, 12.0, 14.0],
    "receiving_tds": [6.0, 8.0, 10.0, 12.0],
}


def _build_ladder_desk(preds: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for pred in preds.to_dict(orient="records"):
        if not pred.get("role_ok") or not pred.get("season_fill_ok"):
            continue
        family = str(pred["prop_family"])
        lines = FAMILY_LINES.get(family)
        if not lines:
            continue
        mean = float(pred["model_mean"])
        sigma = calibrated_season_sigma(
            family,
            mean,
            calibration,
            role_uncertain=bool(pred.get("role_uncertain")),
            sigma_inflate=float(pred.get("sigma_inflate") or 1.0),
        )
        for line in lines:
            diag = diagnose_row(
                model_mean=mean,
                model_sigma=sigma,
                market_line=float(line),
                market_p_yes=0.5,
                venue="coin_flip_research",
                threshold=PAPER_EDGE_THRESHOLD,
            )
            row = {
                **pred,
                "market_line": float(line),
                "market_scope": "season",
                "paper_venue": "coin_flip_research",
                "rec_flags": "",
                "ladder_rung_selected": False,
            }
            row.update(diag)
            rows.append(row)
    desk = pd.DataFrame(rows)
    if desk.empty:
        return desk
    family_limits = {
        "rushing_tds": 1.5,
        "receiving_tds": 2.5,
        "receptions": 20.0,
        "rushing_yards": 110.0,
        "receiving_yards": 180.0,
        "passing_tds": 8.0,
        "passing_yards": 500.0,
    }
    family_mae = {k: float(v) for k, v in ((calibration or {}).get("family_mae") or {}).items()}
    desk = apply_season_policy(desk, flipped_ids=set(), family_mae=family_mae, family_limits=family_limits)
    # Mark selected ladder rungs
    fills = desk.loc[desk["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
    if not fills.empty:
        fills = fills.assign(_score=fills.apply(rung_score, axis=1))
        winners = fills.sort_values("_score", ascending=False).drop_duplicates(
            subset=["player_id", "prop_family"], keep="first"
        )
        desk.loc[winners.index, "ladder_rung_selected"] = True
    return desk


def main() -> int:
    parser = argparse.ArgumentParser(description="D-043 2025 open→settle smoke test")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--prior-season", type=int, default=2024)
    parser.add_argument("--actual-season", type=int, default=2025)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    outcomes = pd.read_parquet(root / OUTCOMES)
    calibration = fit_season_calibration(
        outcomes, train_pairs=[(2022, 2023), (2023, 2024)]
    )
    prior_stats = player_season_stats(outcomes, args.prior_season)
    roles = _grade_roles_from_prior(prior_stats, outcomes, args.prior_season)

    ourlads = pd.DataFrame()
    ol_path = root / "data" / "canonical" / "ourlads-depth-chart-latest.parquet"
    if ol_path.is_file():
        try:
            ourlads = pd.read_parquet(ol_path)
        except Exception:
            ourlads = pd.DataFrame()

    d040_bundle = None
    try:
        from season_long_features_d040 import build_d040_bundle

        d040_bundle = build_d040_bundle(
            root,
            prior_season=args.prior_season,
            schedule_season=args.actual_season,
            ourlads=ourlads if not ourlads.empty else None,
            prior_rec_stats=prior_stats,
        )
    except Exception as exc:
        print(json.dumps({"d040_warning": str(exc)}))

    context_bundle = None
    try:
        from team_context_features import build_context_bundle

        context_bundle = build_context_bundle(
            root,
            prior_season=args.prior_season,
            schedule_season=args.actual_season,
        )
    except Exception as exc:
        print(json.dumps({"context_warning": str(exc)}))

    preds = project_season_from_prior(
        outcomes,
        prior_season=args.prior_season,
        roles=roles,
        calibration=calibration,
        context_bundle=context_bundle,
        d040_bundle=d040_bundle,
    )
    desk = _build_ladder_desk(preds, calibration)
    fills = desk.loc[desk["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()

    actual = player_season_stats(outcomes, args.actual_season)
    actual_map = {
        (str(r["player_id"]), str(r["prop_family"])): float(r["season_total"])
        for r in actual.to_dict(orient="records")
    }

    graded_rows: list[dict] = []
    wins = 0
    losses = 0
    pnl = 0.0
    for row in fills.to_dict(orient="records"):
        key = (str(row["player_id"]), str(row["prop_family"]))
        if key not in actual_map:
            continue
        actual_total = actual_map[key]
        yes_won = actual_total >= float(row["market_line"])
        side = str(row["paper_side"])
        entry = float(row["paper_entry_price"] or 0.5)
        row_pnl = paper_pnl(side, entry, yes_won, stake=STAKE_USD)
        won = row_pnl > 0
        wins += int(won)
        losses += int(not won)
        pnl += row_pnl
        graded_rows.append(
            {
                "player_id": key[0],
                "player_name": row.get("player_name"),
                "prop_family": key[1],
                "market_line": row["market_line"],
                "model_mean": row.get("model_mean"),
                "paper_side": side,
                "actual_total": actual_total,
                "yes_won": yes_won,
                "pnl_usd": row_pnl,
                "ladder_rung_selected": bool(row.get("ladder_rung_selected")),
                "archetype": row.get("archetype"),
                "role_flags": row.get("role_flags"),
            }
        )

    n = wins + losses
    payload = {
        "decision": "D-043",
        "artifact_role": "smoke_test_not_exact_policy_holdout",
        "method_hash": method_hash_d043(),
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prior_season": args.prior_season,
        "actual_season": args.actual_season,
        "n_preds": int(len(preds)),
        "n_ladder_candidates": int(len(desk)),
        "n_fills": int(len(fills)),
        "n_graded": int(n),
        "wins": int(wins),
        "losses": int(losses),
        "hit_rate": float(wins / n) if n else None,
        "pnl_usd_unit_stake": float(pnl),
        "market_proxy": "coin_flip_mid_0.5",
        "d040_bundle_ok": d040_bundle is not None,
        "note": (
            "SMOKE ONLY. Coin-flip mid is not opening quotes. Not exact D-043 desk "
            "policy evidence. Prices never training features. No live orders."
        ),
        "pff_used": False,
    }
    md = "\n".join(
        [
            "# Season open→settle 2025 smoke (D-043)",
            "",
            f"- Fills: **{payload['n_fills']}** · graded: **{payload['n_graded']}**",
            f"- Hit rate: **{payload['hit_rate']}** · unit PnL: **{payload['pnl_usd_unit_stake']:.2f}**",
            f"- Market proxy: `{payload['market_proxy']}` (not opening quotes)",
            "",
            payload["note"],
            "",
        ]
    )

    for path, kind, obj in (
        (root / OUT_JSON, "json", payload),
        (root / OUT_MD, "md", md),
        (root / OUT_CSV, "csv", pd.DataFrame(graded_rows)),
    ):
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "json":
            write_json(path, obj)
        elif kind == "md":
            path.write_text(str(obj), encoding="utf-8")
        else:
            assert isinstance(obj, pd.DataFrame)
            obj.to_csv(path, index=False)

    print(json.dumps({"ok": True, **{k: payload[k] for k in (
        "n_fills", "n_graded", "hit_rate", "pnl_usd_unit_stake"
    )}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
