"""Build NFL player-prop paper desk: season projections + calibrated edges (D-028/D-029).

Paper only. No live orders. Prices are not training features (D-003).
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
    explain_paper_bet,
    market_yes_mid,
)
from season_projections import (  # noqa: E402
    BINARY_GAME_FAMILIES,
    COUNT_FAMILIES,
    calibrated_season_sigma,
    fit_season_calibration,
    listed_role_index,
    player_season_stats,
    project_season_from_prior,
)
from season_rec_upgrades import (  # noqa: E402
    MAX_ABS_EDGE,
    apply_game_policy,
    apply_season_policy,
    current_team_by_player,
    detect_role_flips,
    trust_score,
)
from schedule_kickoffs import (  # noqa: E402
    apply_schedule_kickoffs,
    infer_current_reg_week,
    void_kalshi_ticker_kickoff_mismatches,
)
from game_projections import (  # noqa: E402
    GAME_CAL_JSON,
    GAME_FAMILY_MAE_LIMITS,
    calibrated_game_sigma,
    fit_game_calibration,
    load_games_for_root,
    project_game_week,
    write_game_projection_artifacts,
)
from method_hashes import bet_key_hash, game_bet_key_hash, method_hash_d047  # noqa: E402

OUTCOMES = Path("data/canonical/player-prop-outcomes.parquet")
NAMED_WATCH = Path("data/processed/named-watch-list.parquet")
OURLADS = Path("data/canonical/ourlads-depth-chart-latest.parquet")
KALSHI = Path("data/canonical/kalshi-player-props.parquet")
# D-051: Polymarket US only — international Gamma parquet must not feed the desk.
POLY = Path("data/canonical/polymarket-us-player-props.parquet")

DESK_MARKET_FAMILIES = COUNT_FAMILIES | BINARY_GAME_FAMILIES | frozenset(
    {"most_receiving_yards", "most_rushing_yards", "most_passing_yards"}
)

DESK_PARQUET = Path("data/processed/paper-prop-desk.parquet")
DESK_CSV = Path("reports/paper-prop-desk-latest.csv")
DESK_JSON = Path("reports/paper-prop-desk-latest.json")
BETS_CSV = Path("reports/paper-bets-to-place-latest.csv")
BETS_JSON = Path("reports/paper-bets-to-place-latest.json")
LEDGER_CSV = Path("reports/paper-ledger-props-latest.csv")
LEDGER_JSON = Path("reports/paper-ledger-props-latest.json")
PROJ_PARQUET = Path("data/processed/season-projections.parquet")
PROJ_CSV = Path("reports/season-projections-latest.csv")
GAME_PROJ_PARQUET = Path("data/processed/game-projections.parquet")
GAME_PROJ_CSV = Path("reports/game-projections-latest.csv")
ACTIVE_ROSTER = Path("data/canonical/active-roster-latest.parquet")
CAL_JSON = Path("reports/season-projection-calibration-latest.json")

KALSHI_ACTIVE = frozenset({"active", "open"})
PRIOR_SEASON = 2025


def _require(path: Path, root: Path) -> Path:
    full = root / path
    if not full.is_file():
        raise FileNotFoundError(f"missing required artifact: {path}")
    return full


def game_predictions_from_watch(
    watch: pd.DataFrame,
    context_bundle: dict | None = None,
    *,
    inactives: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if watch.empty:
        return pd.DataFrame()
    work = watch.loc[
        (watch.get("identity_status", pd.Series(dtype=str)) == "JOINED")
        & watch["player_id"].notna()
        & watch["prop_family"].isin(COUNT_FAMILIES)
        & watch["predicted_mean"].notna()
    ].copy()
    if work.empty:
        return pd.DataFrame()
    out = work[["player_id", "prop_family", "predicted_mean", "player_name", "team"]].copy()
    out = out.rename(columns={"predicted_mean": "model_mean"})
    out["model_mean"] = pd.to_numeric(out["model_mean"], errors="coerce")
    out["prediction_basis"] = "last_2025_game_guess"
    out["market_scope"] = "game"
    out["role_ok"] = True
    out["role_uncertain"] = True  # game guesses remain research-thin
    out["listed_rank"] = 1.0
    out["pos_abb"] = work.get("pos_abb")
    out["role_flags"] = "game_scope_last_guess"
    out["opp_flags"] = ""
    out["context_mult"] = 1.0
    if "kickoff_utc" in work.columns:
        out["kickoff_utc"] = work["kickoff_utc"]
    if context_bundle:
        from team_context_features import apply_bundle_to_projection

        means: list[float] = []
        flags: list[str] = []
        mults: list[float] = []
        for _, row in out.iterrows():
            mean, ctx_flags, detail = apply_bundle_to_projection(
                float(row["model_mean"]),
                family=str(row["prop_family"]),
                team=row.get("team"),
                bundle=context_bundle,
                scope="game",
            )
            means.append(mean)
            flag_parts = list(ctx_flags)
            if detail.get("next_opponent"):
                flag_parts.append(f"next_opp_{detail['next_opponent']}")
            flags.append(",".join(flag_parts) if flag_parts else "")
            mults.append(float(detail.get("context_mult") or 1.0))
        out["model_mean"] = means
        out["opp_flags"] = flags
        out["context_mult"] = mults
        out["prediction_basis"] = "last_2025_game_guess_plus_team_context"
    # D-040 #11: void listed pregame inactives when kickoff is known.
    if inactives is not None and not inactives.empty and "kickoff_utc" in out.columns:
        try:
            from nfl_inactives import apply_pregame_inactives

            voided = apply_pregame_inactives(out.assign(baseline_status="OK"), inactives)
            inactive_mask = voided.get("baseline_status", pd.Series(dtype=str)).astype(str).eq(
                "INACTIVE"
            )
            if inactive_mask.any():
                out.loc[inactive_mask.values, "role_ok"] = False
                out.loc[inactive_mask.values, "role_flags"] = (
                    out.loc[inactive_mask.values, "role_flags"].astype(str) + ",listed_inactive"
                )
                out.loc[inactive_mask.values, "prediction_basis"] = "void_listed_inactive"
        except Exception:
            pass
    return out.drop_duplicates(["player_id", "prop_family"], keep="first")


def filter_kalshi_markets(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    status = frame.get("status", pd.Series(dtype=str)).astype(str).str.lower()
    hit = frame.loc[
        (frame.get("identity_status") == "JOINED")
        & frame["player_id"].notna()
        & frame["prop_family"].isin(DESK_MARKET_FAMILIES)
        & frame["market_line"].notna()
        & status.isin(KALSHI_ACTIVE)
    ].copy()
    hit["paper_venue"] = "kalshi"
    hit["market_scope"] = hit["market_scope"].astype(str).str.lower()
    return hit


def filter_polymarket_markets(frame: pd.DataFrame) -> pd.DataFrame:
    """D-051: accept Polymarket US rows only (source=polymarket_us / venue_region=US)."""
    if frame.empty:
        return frame
    source = frame.get("source", pd.Series("", index=frame.index)).astype(str).str.lower()
    region = frame.get("venue_region", pd.Series("", index=frame.index)).astype(str).str.upper()
    us_ok = source.str.contains("polymarket_us") | (region == "US")
    if not us_ok.any():
        return frame.iloc[0:0].copy()
    closed = frame.get("closed", pd.Series(False, index=frame.index))
    hit = frame.loc[
        us_ok
        & (frame.get("identity_status") == "JOINED")
        & frame["player_id"].notna()
        & frame["prop_family"].isin(DESK_MARKET_FAMILIES)
        & frame["market_line"].notna()
        & (~closed.fillna(False))
    ].copy()
    hit["paper_venue"] = "polymarket_us"
    hit["market_scope"] = hit["market_scope"].astype(str).str.lower()
    if "market_ticker" not in hit.columns or hit["market_ticker"].isna().all():
        hit["market_ticker"] = hit.get("market_slug", hit.get("market_id")).astype(str)
    else:
        hit["market_ticker"] = hit["market_ticker"].fillna(
            hit.get("market_slug", hit.get("market_id")).astype(str)
        )
    return hit


def prefer_kalshi(kalshi: pd.DataFrame, polymarket: pd.DataFrame) -> pd.DataFrame:
    """Merge venues; Kalshi wins on exact line, and covers whole player/family/scope.

    D-050: when Kalshi lists any line for (player, family, scope), drop Polymarket
    rungs for that key so season fills use findable Kalshi ladders instead of
    obscure Poly thresholds with placeholder mids.
    """
    keys = ["player_id", "prop_family", "market_scope", "market_line"]
    parts: list[pd.DataFrame] = []
    if not kalshi.empty:
        parts.append(kalshi)
    if not polymarket.empty:
        parts.append(polymarket)
    if not parts:
        return pd.DataFrame()
    # Kalshi first so drop_duplicates keeps it on exact-line ties
    merged = pd.concat(parts, ignore_index=True, sort=False)
    merged["market_line"] = pd.to_numeric(merged["market_line"], errors="coerce")
    merged = merged.dropna(subset=["market_line"])
    merged = merged.drop_duplicates(keys, keep="first")
    if merged.empty or "paper_venue" not in merged.columns:
        return merged
    kalshi_cover = {
        (str(r.player_id), str(r.prop_family), str(r.market_scope).lower())
        for r in merged.loc[merged["paper_venue"].astype(str).str.lower() == "kalshi"].itertuples()
    }
    if not kalshi_cover:
        return merged
    def _poly_covered(row: pd.Series) -> bool:
        if str(row.get("paper_venue") or "").lower() not in {"polymarket", "polymarket_us"}:
            return False
        key = (
            str(row.get("player_id") or ""),
            str(row.get("prop_family") or ""),
            str(row.get("market_scope") or "").lower(),
        )
        return key in kalshi_cover

    return merged.loc[~merged.apply(_poly_covered, axis=1)].copy()


def _prediction_lookup(season_preds: pd.DataFrame, game_preds: pd.DataFrame) -> dict[tuple[str, str, str], dict]:
    lookup: dict[tuple[str, str, str], dict] = {}
    for frame in (season_preds, game_preds):
        if frame is None or frame.empty:
            continue
        for row in frame.to_dict(orient="records"):
            key = (str(row["player_id"]), str(row["prop_family"]), str(row["market_scope"]))
            lookup[key] = row
    return lookup


def apply_one_rung_rule(desk: pd.DataFrame) -> pd.DataFrame:
    """Deprecated alias — smart rung scoring (D-033)."""
    from season_rec_upgrades import apply_smart_rung_rule
    return apply_smart_rung_rule(desk)


def _load_previous_ourlads(root: Path, current: pd.DataFrame) -> pd.DataFrame | None:
    """Best-effort previous OurLads parquet under data/raw/ourlads-depth-charts."""
    base = root / "data" / "raw" / "ourlads-depth-charts"
    if not base.is_dir():
        return None
    stamps = sorted([p for p in base.iterdir() if p.is_dir()], reverse=True)
    for stamp in stamps[1:6]:  # skip newest; try a few older
        for cand in stamp.rglob("*.parquet"):
            try:
                prev = pd.read_parquet(cand)
            except Exception:
                continue
            if "player_id" in prev.columns:
                return prev
    return None


def finalize_season_fills(
    desk: pd.DataFrame,
    flipped_ids: set[str],
    family_mae: dict[str, float] | None = None,
    family_limits: dict[str, float] | None = None,
) -> pd.DataFrame:
    """D-043: unary → trust → rung → portfolio backfill (see apply_season_policy)."""
    return apply_season_policy(
        desk,
        flipped_ids,
        family_mae or {},
        family_limits or {},
    )


def finalize_game_fills(
    desk: pd.DataFrame,
    family_mae: dict[str, float] | None = None,
    family_limits: dict[str, float] | None = None,
    *,
    schedule_season: int = 2026,
    week: int = 1,
    prior_teams: dict[str, str] | None = None,
    current_teams: dict[str, str] | None = None,
) -> pd.DataFrame:
    """D-047: game role/roster/kickoff/freshness → trust → rung → portfolio.

    D-053: after policy, void Kalshi fills whose event ticker gameday still
    disagrees with the stamped kickoff (fail closed).
    """
    out = apply_game_policy(
        desk,
        family_mae or {},
        family_limits or GAME_FAMILY_MAE_LIMITS,
        schedule_season=schedule_season,
        week=week,
        prior_teams=prior_teams,
        current_teams=current_teams,
    )
    return void_kalshi_ticker_kickoff_mismatches(out)


def build_desk_rows(
    markets: pd.DataFrame,
    season_preds: pd.DataFrame,
    game_preds: pd.DataFrame,
    calibration: dict,
    game_calibration: dict | None = None,
) -> pd.DataFrame:
    if markets.empty:
        return pd.DataFrame()
    lookup = _prediction_lookup(season_preds, game_preds)
    rows: list[dict] = []
    for _, market in markets.iterrows():
        player_id = str(market["player_id"])
        prop_family = str(market["prop_family"])
        scope = str(market["market_scope"])
        pred = lookup.get((player_id, prop_family, scope))
        model_mean = None if pred is None else pred.get("model_mean")
        model_sigma = None
        role_ok = bool(pred.get("role_ok")) if pred is not None else False
        role_uncertain = bool(pred.get("role_uncertain")) if pred is not None else True
        season_fill_ok = bool(pred.get("season_fill_ok")) if pred is not None else role_ok

        if pred is not None and model_mean is not None and not pd.isna(model_mean):
            mean = float(model_mean)
            if prop_family in BINARY_GAME_FAMILIES and scope == "game":
                model_sigma = 1.0  # unused when probability_mean=True
            elif scope == "season":
                model_sigma = calibrated_season_sigma(
                    prop_family,
                    mean,
                    calibration,
                    role_uncertain=role_uncertain,
                    sigma_inflate=float(pred.get("sigma_inflate") or 1.0) if pred else 1.0,
                )
            else:
                model_sigma = calibrated_game_sigma(
                    prop_family,
                    mean,
                    game_calibration,
                    role_uncertain=role_uncertain,
                )

        venue = str(market.get("paper_venue") or "unknown")
        market_p = market_yes_mid(market)
        diag = diagnose_row(
            model_mean=None if model_mean is None or pd.isna(model_mean) else float(model_mean),
            model_sigma=model_sigma,
            market_line=float(market["market_line"]),
            market_p_yes=market_p,
            venue=venue,
            threshold=PAPER_EDGE_THRESHOLD,
            market_row=market,
            probability_mean=prop_family in BINARY_GAME_FAMILIES and scope == "game",
        )

        # Season fills require stable listed role + JOINED identity (already on market).
        # passing_yards also needs v2 season_fill_ok (career/volume sample).
        # Game fills: provisional role gate here; finalize_game_fills enforces full policy.
        if scope == "season" and diag.get("paper_side") in ("BUY_YES", "BUY_NO"):
            if not role_ok or not season_fill_ok:
                diag["paper_side"] = "NO_TRADE_ROLE"
                diag["paper_entry_price"] = None
        if scope == "game" and diag.get("paper_side") in ("BUY_YES", "BUY_NO"):
            if not role_ok:
                diag["paper_side"] = "NO_TRADE_ROLE"
                diag["paper_entry_price"] = None

        kickoff = market.get("kickoff_utc")
        if (kickoff is None or (isinstance(kickoff, float) and pd.isna(kickoff))) and pred is not None:
            kickoff = pred.get("kickoff_utc")

        row = {
            "player_id": player_id,
            "player_name": market.get("display_name_raw")
            or market.get("identity_display_name")
            or (pred.get("player_name") if pred else None),
            "prop_family": prop_family,
            "market_scope": scope,
            "market_line": float(market["market_line"]),
            "prediction_basis": None if pred is None else pred.get("prediction_basis"),
            "team": pred.get("team") if pred is not None else None,
            "opponent": pred.get("opponent") if pred is not None else None,
            "week": pred.get("week") if pred is not None else None,
            "schedule_season": pred.get("schedule_season") if pred is not None else None,
            "on_53": pred.get("on_53") if pred is not None else None,
            "pos_abb": pred.get("pos_abb") if pred is not None else None,
            "listed_rank": pred.get("listed_rank") if pred is not None else None,
            "role_ok": role_ok,
            "role_uncertain": role_uncertain,
            "season_fill_ok": season_fill_ok,
            "role_flags": pred.get("role_flags") if pred is not None else None,
            "pass_catcher_qb_risk": pred.get("pass_catcher_qb_risk") if pred is not None else None,
            "team_qb_status": pred.get("team_qb_status") if pred is not None else None,
            "participation_status_pregame": pred.get("participation_status_pregame")
            if pred is not None
            else None,
            "opp_pass_game_boost": pred.get("opp_pass_game_boost") if pred is not None else None,
            "opp_rush_game_boost": pred.get("opp_rush_game_boost") if pred is not None else None,
            "career_games": pred.get("career_games") if pred is not None else None,
            "career_seasons": pred.get("career_seasons") if pred is not None else None,
            "career_seasons_list": pred.get("career_seasons_list") if pred is not None else None,
            "context_mult": pred.get("context_mult") if pred is not None else None,
            "context_sos_pass": pred.get("context_sos_pass") if pred is not None else None,
            "context_sos_rush": pred.get("context_sos_rush") if pred is not None else None,
            "context_qb_rank": pred.get("context_qb_rank") if pred is not None else None,
            "context_ol_rank": pred.get("context_ol_rank") if pred is not None else None,
            "opp_flags": pred.get("opp_flags") if pred is not None else None,
            "rec_flags": "",
            "expected_games": pred.get("expected_games") if pred is not None else None,
            "per_game_rate": pred.get("per_game_rate") if pred is not None else None,
            "prior_season_total": pred.get("prior_season_total") if pred is not None else None,
            "player_age": pred.get("player_age") if pred is not None else None,
            "draft_round": pred.get("draft_round") if pred is not None else None,
            "target_share": pred.get("target_share") if pred is not None else None,
            "air_yards_share": pred.get("air_yards_share") if pred is not None else None,
            "dome_frac": pred.get("dome_frac") if pred is not None else None,
            "archetype": pred.get("archetype") if pred is not None else None,
            "vacated_target_share": pred.get("vacated_target_share") if pred is not None else None,
            "absorbed_target_share": pred.get("absorbed_target_share") if pred is not None else None,
            "sigma_inflate": pred.get("sigma_inflate") if pred is not None else None,
            "kickoff_utc": kickoff,
            "retrieved_at_utc": market.get("retrieved_at_utc"),
            "question": market.get("question"),
            "market_ticker": market.get("market_ticker"),
            "market_id": market.get("market_id"),
            "yes_bid": market.get("yes_bid"),
            "yes_ask": market.get("yes_ask"),
            "last_price": market.get("last_price"),
            "over_price": market.get("over_price"),
            "yes_price": market.get("yes_price"),
            "training_feature": False,
            "live_order": False,
            "usable_as_pregame_starter": False,
        }
        row.update(diag)
        if model_mean is not None and not pd.isna(model_mean):
            row["line_edge"] = float(model_mean) - float(market["market_line"])
        rows.append(row)
    desk = pd.DataFrame(rows)
    return desk


def ledger_from_desk(
    desk: pd.DataFrame,
    *,
    family_mae: dict[str, float] | None = None,
    family_limits: dict[str, float] | None = None,
) -> pd.DataFrame:
    if desk.empty:
        return pd.DataFrame()
    fills = desk.loc[desk["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
    if fills.empty:
        return fills
    mae = family_mae or {}
    limits = family_limits or {}
    records = fills.to_dict(orient="records")
    trusts = [trust_score(r, mae, limits) for r in records]
    for r, t in zip(records, trusts):
        r["trust_score"] = t
    why = [explain_paper_bet(r) for r in records]
    return pd.DataFrame(
        {
            "player_id": fills["player_id"],
            "player_name": fills["player_name"],
            "prop_family": fills["prop_family"],
            "market_scope": fills["market_scope"],
            "market_line": fills["market_line"],
            "prediction_basis": fills["prediction_basis"],
            "team": fills.get("team"),
            "pos_abb": fills.get("pos_abb"),
            "role_ok": fills.get("role_ok"),
            "role_uncertain": fills.get("role_uncertain"),
            "season_fill_ok": fills.get("season_fill_ok"),
            "opp_flags": fills.get("opp_flags") if "opp_flags" in fills.columns else None,
            "rec_flags": fills.get("rec_flags") if "rec_flags" in fills.columns else None,
            "career_games": fills.get("career_games") if "career_games" in fills.columns else None,
            "career_seasons": fills.get("career_seasons") if "career_seasons" in fills.columns else None,
            "career_seasons_list": fills.get("career_seasons_list")
            if "career_seasons_list" in fills.columns
            else None,
            "context_mult": fills.get("context_mult") if "context_mult" in fills.columns else None,
            "context_sos_pass": fills.get("context_sos_pass")
            if "context_sos_pass" in fills.columns
            else None,
            "context_qb_rank": fills.get("context_qb_rank")
            if "context_qb_rank" in fills.columns
            else None,
            "context_ol_rank": fills.get("context_ol_rank")
            if "context_ol_rank" in fills.columns
            else None,
            "paper_side": fills["paper_side"],
            "paper_venue": fills["paper_venue"],
            "model_mean": fills["model_mean"],
            "model_sigma": fills.get("model_sigma"),
            "model_p_yes": fills["model_p_yes"],
            "paper_market_p_yes": fills["paper_market_p_yes"],
            "paper_edge_yes": fills["paper_edge_yes"],
            "paper_entry_price": fills["paper_entry_price"],
            "paper_dollar_ev": fills.get("paper_dollar_ev")
            if "paper_dollar_ev" in fills.columns
            else None,
            "expected_games": fills.get("expected_games"),
            "prior_season_total": fills.get("prior_season_total")
            if "prior_season_total" in fills.columns
            else None,
            "player_age": fills.get("player_age") if "player_age" in fills.columns else None,
            "target_share": fills.get("target_share") if "target_share" in fills.columns else None,
            "dome_frac": fills.get("dome_frac") if "dome_frac" in fills.columns else None,
            "archetype": fills.get("archetype") if "archetype" in fills.columns else None,
            "ladder_rung_selected": True,
            "trust_score": trusts,
            "why_bet": why,
            "quote_age_hours": fills.get("quote_age_hours") if "quote_age_hours" in fills.columns else None,
            "question": fills["question"],
            "market_ticker": fills.get("market_ticker"),
            "market_id": fills.get("market_id"),
            "kickoff_utc": fills.get("kickoff_utc"),
            "stake_usd": STAKE_USD,
            "status": "OPEN",
            "pnl_usd": pd.NA,
            "live_order": False,
            "training_feature": False,
        }
    )
    out = pd.DataFrame(payload)
    if not out.empty:
        try:
            from paper_ledger import ensure_fill_keys

            out = ensure_fill_keys(out)
        except Exception:
            pass
    return out


def bets_to_place(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty or "paper_edge_yes" not in ledger.columns:
        return ledger
    work = ledger.copy()
    # D-040: sort by dollar EV then trust then |edge|.
    if "paper_dollar_ev" in work.columns:
        ev = pd.to_numeric(work["paper_dollar_ev"], errors="coerce").fillna(-1.0)
    else:
        ev = pd.Series(0.0, index=work.index)
    if "trust_score" in work.columns:
        trust = work["trust_score"].fillna(0) * 0.01
    else:
        trust = pd.Series(0.0, index=work.index)
    work["_rank"] = ev * 2.0 + trust + work["paper_edge_yes"].abs()
    return work.sort_values("_rank", ascending=False).drop(columns=["_rank"])


def _summary(desk: pd.DataFrame, ledger: pd.DataFrame, calibration: dict) -> dict:
    by_side = desk.groupby("paper_side").size().astype(int).to_dict() if not desk.empty else {}
    season_fills = ledger.loc[ledger["market_scope"] == "season"] if not ledger.empty else ledger
    game_fills = ledger.loc[ledger["market_scope"] == "game"] if not ledger.empty else ledger
    buy_yes = int((season_fills["paper_side"] == "BUY_YES").sum()) if not season_fills.empty else 0
    buy_no = int((season_fills["paper_side"] == "BUY_NO").sum()) if not season_fills.empty else 0
    return {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-047",
        "method_hash": method_hash_d047(),
        "bet_key_hash": bet_key_hash(ledger) if not ledger.empty else bet_key_hash([]),
        "game_bet_key_hash": game_bet_key_hash(ledger) if not ledger.empty else game_bet_key_hash([]),
        "n_desk_rows": int(len(desk)),
        "n_season": int((desk["market_scope"] == "season").sum()) if not desk.empty else 0,
        "n_game": int((desk["market_scope"] == "game").sum()) if not desk.empty else 0,
        "n_with_model": int(desk["paper_side"].ne("NO_MODEL").sum()) if not desk.empty else 0,
        "n_paper_fills": int(len(ledger)),
        "n_season_fills": int((ledger["market_scope"] == "season").sum()) if not ledger.empty else 0,
        "n_game_fills": int((ledger["market_scope"] == "game").sum()) if not ledger.empty else 0,
        "season_buy_yes": buy_yes,
        "season_buy_no": buy_no,
        "by_side": by_side,
        "paper_edge_threshold": PAPER_EDGE_THRESHOLD,
        "max_abs_edge": MAX_ABS_EDGE,
        "stake_usd": STAKE_USD,
        "live_order": False,
        "training_feature": False,
        "edge_claim_allowed": False,
        "season_projection": "v2_d043_challenger",
        "game_projection": "forward_chrono_d047",
        "prior_season": PRIOR_SEASON,
        "calibration_family_sigma": (calibration or {}).get("family_sigma") or {},
        "calibration_family_mae": (calibration or {}).get("family_mae") or {},
        "calibration_family_bias": (calibration or {}).get("family_bias") or {},
        "calibration_archetype_n": len((calibration or {}).get("archetype_bias") or {}),
        "note": (
            "D-047: season D-043 stack + game fill policy (roster/inactive/kickoff/"
            "freshness/trust/ladder/portfolio). Rush game fills blocked. Prices never "
            "training features. No live orders."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build NFL player-prop paper desk (D-029)")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--prior-season", type=int, default=PRIOR_SEASON)
    parser.add_argument(
        "--week",
        type=int,
        default=None,
        help="Game projection week (default: next REG week with a future kickoff)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    schedule_season = int(args.prior_season + 1)
    week = int(args.week) if args.week is not None else infer_current_reg_week(
        root, schedule_season=schedule_season
    )
    print(json.dumps({"schedule_season": schedule_season, "game_week": week}))

    outcomes = pd.read_parquet(_require(OUTCOMES, root))
    watch = pd.read_parquet(_require(NAMED_WATCH, root))
    ourlads = pd.read_parquet(root / OURLADS) if (root / OURLADS).is_file() else pd.DataFrame()
    kalshi = pd.read_parquet(root / KALSHI) if (root / KALSHI).is_file() else pd.DataFrame()
    poly = pd.read_parquet(root / POLY) if (root / POLY).is_file() else pd.DataFrame()

    roles = listed_role_index(watch, ourlads)
    calibration = fit_season_calibration(outcomes)
    game_calibration = fit_game_calibration(outcomes)

    context_bundle = None
    try:
        from team_context_features import build_context_bundle, write_context_report

        context_bundle = build_context_bundle(
            root,
            prior_season=args.prior_season,
            schedule_season=schedule_season,
            week=week,
        )
        write_context_report(root, context_bundle)
    except Exception as exc:  # fail open: projections still build without context
        context_bundle = None
        print(json.dumps({"team_context_warning": str(exc)}))

    d040_bundle = None
    try:
        from season_long_features_d040 import build_d040_bundle
        from common import write_json as _wj
        from lane06_paths import assert_lane06_write_allowed as _aw

        d040_bundle = build_d040_bundle(
            root,
            prior_season=args.prior_season,
            schedule_season=args.prior_season + 1,
            ourlads=ourlads,
            prior_rec_stats=player_season_stats(outcomes, args.prior_season)
            if not outcomes.empty
            else None,
        )
        d040_path = root / "reports" / "season-long-d040-latest.json"
        _aw(d040_path, root=root)
        # Drop large indexes from report (keep counts)
        report = {
            k: v
            for k, v in d040_bundle.items()
            if k
            not in {
                "player_meta",
                "share_index",
                "roof_mix",
                "depth_index",
                "rush_shares",
                "vacated_share_index",
            }
        }
        report["n_share_players"] = len(d040_bundle.get("share_index") or {})
        report["n_roof_teams"] = len(d040_bundle.get("roof_mix") or {})
        report["n_depth_primaries"] = len(d040_bundle.get("depth_index") or {})
        report["n_vacated_heirs"] = len(d040_bundle.get("vacated_share_index") or {})
        heirs = d040_bundle.get("vacated_share_index") or {}
        report["vacated_heir_sample"] = [
            {
                "player_id": pid,
                **{k: info[k] for k in info if k != "departed_player_ids"},
                "departed_n": len(info.get("departed_player_ids") or []),
            }
            for pid, info in list(heirs.items())[:8]
        ]
        _wj(d040_path, report)
    except Exception as exc:
        d040_bundle = None
        print(json.dumps({"d040_warning": str(exc)}))

    season_preds = project_season_from_prior(
        outcomes,
        prior_season=args.prior_season,
        roles=roles,
        calibration=calibration,
        context_bundle=context_bundle,
        d040_bundle=d040_bundle,
    )
    inactives = pd.DataFrame()
    for ina_rel in ("data/canonical/nfl-inactives.parquet", "data/canonical/nfl-inactives-latest.parquet"):
        ina_path = root / ina_rel
        if ina_path.is_file():
            try:
                inactives = pd.read_parquet(ina_path)
                break
            except Exception:
                inactives = pd.DataFrame()

    active_roster = None
    roster_path = root / ACTIVE_ROSTER
    if roster_path.is_file():
        try:
            active_roster = pd.read_parquet(roster_path)
        except Exception:
            active_roster = None

    markets_pre = prefer_kalshi(filter_kalshi_markets(kalshi), filter_polymarket_markets(poly))
    game_targets = None
    if not markets_pre.empty and "market_scope" in markets_pre.columns:
        game_targets = markets_pre.loc[
            markets_pre["market_scope"].astype(str).str.lower() == "game",
            ["player_id", "prop_family"],
        ].drop_duplicates()

    availability = pd.DataFrame()
    avail_path = root / "data" / "canonical" / "player-availability-latest.parquet"
    if avail_path.is_file():
        try:
            availability = pd.read_parquet(avail_path)
        except Exception:
            availability = pd.DataFrame()
    team_defense = pd.DataFrame()
    team_def_path = root / "data" / "canonical" / "team-defense-availability-latest.parquet"
    if team_def_path.is_file():
        try:
            team_defense = pd.read_parquet(team_def_path)
        except Exception:
            team_defense = pd.DataFrame()

    game_preds = project_game_week(
        outcomes,
        schedule_season=schedule_season,
        week=week,
        prior_season=args.prior_season,
        roles=roles,
        games=load_games_for_root(root),
        active_roster=active_roster,
        context_bundle=context_bundle,
        season_preds=season_preds,
        market_targets=game_targets,
        inactives=inactives,
        availability=availability,
        team_defense=team_defense,
        game_calibration=game_calibration,
    )
    write_game_projection_artifacts(root, game_preds)
    markets = markets_pre
    desk = build_desk_rows(markets, season_preds, game_preds, calibration, game_calibration)
    # One kickoff per matchup: Kalshi window-close times must not split the slate.
    desk = apply_schedule_kickoffs(desk, root)
    prev_ourlads = _load_previous_ourlads(root, ourlads)
    flipped = detect_role_flips(ourlads, prev_ourlads)

    # Trust / portfolio MAE limits before finalize (policy applies trust once).
    family_limits = {
        "rushing_tds": 1.5,
        "receiving_tds": 2.5,
        "receptions": 20.0,
        "rushing_yards": 110.0,
        "receiving_yards": 180.0,
        "passing_tds": 8.0,
        "passing_yards": 500.0,
    }
    family_mae = {
        k: float(v)
        for k, v in ((calibration or {}).get("family_mae") or {}).items()
    }
    grade_path = root / "reports" / "season-projection-grade-2025-latest.json"
    if grade_path.is_file():
        grade = json.loads(grade_path.read_text(encoding="utf-8"))
        eligible = grade.get("by_family_fill_eligible_actual_games_ge_10") or {}
        fullish = grade.get("by_family_actual_games_ge_10") or {}
        # Prefer fill-eligible MAE when present (D-043).
        for fam, stats in {**fullish, **eligible}.items():
            family_mae[str(fam)] = float(stats["mae"])
        for fam, stats in eligible.items():
            family_mae[str(fam)] = float(stats["mae"])

    desk = finalize_season_fills(desk, flipped, family_mae=family_mae, family_limits=family_limits)

    game_family_limits = dict(GAME_FAMILY_MAE_LIMITS)
    game_family_mae = {
        k: float(v) for k, v in ((game_calibration or {}).get("family_mae") or {}).items()
    }
    game_grade_path = root / "reports" / "game-projection-grade-2025-latest.json"
    if game_grade_path.is_file():
        game_grade = json.loads(game_grade_path.read_text(encoding="utf-8"))
        eligible = game_grade.get("by_family_fill_eligible") or {}
        for fam, stats in eligible.items():
            game_family_mae[str(fam)] = float(stats["mae"])
    desk = finalize_game_fills(
        desk,
        family_mae=game_family_mae,
        family_limits=game_family_limits,
        schedule_season=schedule_season,
        week=week,
        current_teams=current_team_by_player(active_roster)
        if active_roster is not None
        else None,
    )

    ledger = ledger_from_desk(
        desk,
        family_mae=family_mae,
        family_limits=family_limits,
    )
    current_recommendation_fills = ledger.copy()
    settle_meta: dict = {}
    try:
        from paper_ledger import (
            ledger_summary as persistent_ledger_summary,
            load_history,
            merge_new_fills,
            seed_history_from_freezes,
            settle_game_rows,
            write_ledger_artifacts,
        )

        history = load_history(root)
        if history.empty:
            history = seed_history_from_freezes(root, history)
        ledger = merge_new_fills(history, ledger)
        ledger, settle_meta = settle_game_rows(ledger)
    except Exception as exc:
        settle_meta = {"settle_error": type(exc).__name__, "settle_detail": str(exc)[:200]}

    open_ledger = (
        ledger.loc[ledger["status"].astype(str).str.upper().eq("OPEN")].copy()
        if not ledger.empty and "status" in ledger.columns
        else ledger
    )
    bets = bets_to_place(current_recommendation_fills)
    summary = _summary(desk, current_recommendation_fills, calibration)
    if not ledger.empty and "status" in ledger.columns:
        try:
            from paper_ledger import ledger_summary as persistent_ledger_summary

            summary.update(
                persistent_ledger_summary(
                    ledger,
                    extra={"created_at_utc": summary.get("created_at_utc"), **settle_meta},
                )
            )
        except Exception:
            status = ledger["status"].astype(str).str.upper()
            summary["n_open"] = int((status == "OPEN").sum())
            summary["n_settled"] = int((status == "SETTLED").sum())
            summary["n_void"] = int((status == "VOID").sum())
            pnl = pd.to_numeric(ledger.loc[status == "SETTLED", "pnl_usd"], errors="coerce")
            summary["pnl_usd"] = float(pnl.sum()) if not pnl.empty else 0.0
    summary["n_role_flips_voided"] = int(len(flipped))
    summary["d040_bundle_ok"] = d040_bundle is not None

    summary["n_game_preds"] = int(len(game_preds))
    summary["n_game_preds_with_mean"] = (
        int(game_preds["model_mean"].notna().sum()) if not game_preds.empty else 0
    )

    outputs: list[tuple[Path, str, object]] = [
        (root / PROJ_PARQUET, "parquet", season_preds),
        (root / PROJ_CSV, "csv", season_preds),
        (root / GAME_PROJ_PARQUET, "parquet", game_preds),
        (root / GAME_PROJ_CSV, "csv", game_preds),
        (root / GAME_CAL_JSON, "json", game_calibration),
        (root / CAL_JSON, "json", calibration),
        (root / DESK_PARQUET, "parquet", desk),
        (root / DESK_CSV, "csv", desk),
        (root / DESK_JSON, "json", summary),
        (root / BETS_CSV, "csv", bets),
        (root / BETS_JSON, "json", {**summary, "n_rows": int(len(bets)), "artifact": str(BETS_CSV)}),
        (root / LEDGER_CSV, "csv", ledger),
        (root / LEDGER_JSON, "json", {**summary, "n_rows": int(len(ledger)), "artifact": str(LEDGER_CSV)}),
    ]
    for path, kind, payload in outputs:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "parquet":
            assert isinstance(payload, pd.DataFrame)
            payload.to_parquet(path, index=False)
        elif kind == "csv":
            assert isinstance(payload, pd.DataFrame)
            payload.to_csv(path, index=False)
        else:
            write_json(path, payload)

    try:
        from paper_ledger import write_ledger_artifacts

        write_ledger_artifacts(root, ledger, {**summary, "n_rows": int(len(ledger))})
    except Exception:
        pass

    print(
        json.dumps(
            {
                "ok": True,
                "n_desk_rows": summary["n_desk_rows"],
                "n_paper_fills": summary["n_paper_fills"],
                "n_season_fills": summary["n_season_fills"],
                "n_game_fills": summary.get("n_game_fills", 0),
                "n_open": summary.get("n_open"),
                "n_settled": summary.get("n_settled"),
                "n_void": summary.get("n_void"),
                "pnl_usd": summary.get("pnl_usd"),
                "n_season_preds": int(len(season_preds)),
                "n_game_preds": int(len(game_preds)),
                "n_game_preds_with_mean": int(game_preds["model_mean"].notna().sum())
                if not game_preds.empty
                else 0,
                "n_role_ok": int(season_preds["role_ok"].sum()) if not season_preds.empty else 0,
                "edge_threshold": PAPER_EDGE_THRESHOLD,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
