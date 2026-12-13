"""Paper edge / EV diagnostics for NFL player-prop O/U (Stage A).

Prices are comparison-only (D-003). Live orders stay blocked (Stage C).
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

# Stricter than Lane 07 ML 0.03 — season props need a thicker edge before paper fills.
PAPER_EDGE_THRESHOLD = 0.08
STAKE_USD = 1.0
LIQUID_ML_MIN = 0.05
LIQUID_ML_MAX = 0.95
MAX_BID_ASK_SPREAD = 0.15
# D-050: Gamma season ladders often quote ~0.50 with no book — not a real mid.
POLY_PLACEHOLDER_MID_BAND = 0.08

# Fallback game-level residual scales (used only if season calibration missing).
FAMILY_GAME_SIGMA: dict[str, float] = {
    "passing_yards": 93.5,
    "rushing_yards": 25.5,
    "receiving_yards": 23.6,
    "receptions": 1.71,
    "passing_tds": 1.16,
    "rushing_tds": 0.50,
    "receiving_tds": 0.40,
    "field_goals": 1.33,
    "completions": 7.94,
    "attempts": 11.89,
    "fantasy_points_ppr": 7.5,
    "rushing_attempts": 4.5,
    "scrimmage_yards": 32.0,
    "interceptions": 0.70,
    "longest_reception": 16.0,
    "longest_rush": 11.0,
}

SEASON_GAMES_DEFAULT = 17
MIN_SEASON_SIGMA_FRAC = 0.08


def valid_yes_price(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    try:
        price = float(value)
    except (TypeError, ValueError):
        return False
    return LIQUID_ML_MIN <= price <= LIQUID_ML_MAX


def bid_ask_spread(row: pd.Series | dict[str, Any]) -> float | None:
    bid = row.get("yes_bid")
    ask = row.get("yes_ask")
    if bid is None or ask is None or pd.isna(bid) or pd.isna(ask):
        return None
    try:
        b = float(bid)
        a = float(ask)
    except (TypeError, ValueError):
        return None
    if a < b:
        return None
    return a - b


def market_yes_mid(row: pd.Series | dict[str, Any]) -> float | None:
    """Prefer bid/ask mid; else last/over/yes when liquid. Reject wide spreads.

    D-050: Polymarket Gamma last/yes prices near 0.50 with no bid/ask are treated as
    placeholders (coin-flip), not tradeable mids — they were inventing season edges on
    obscure ladder rungs users cannot match on Kalshi.
    """
    spread = bid_ask_spread(row)
    if spread is not None and spread > MAX_BID_ASK_SPREAD:
        return None
    bid = row.get("yes_bid")
    ask = row.get("yes_ask")
    has_book = (
        bid is not None
        and ask is not None
        and not (isinstance(bid, float) and pd.isna(bid))
        and not (isinstance(ask, float) and pd.isna(ask))
    )
    if has_book:
        try:
            b = float(bid)
            a = float(ask)
            if 0.0 <= b <= a <= 1.0 and valid_yes_price((b + a) / 2.0):
                return (b + a) / 2.0
        except (TypeError, ValueError):
            pass
    venue = str(row.get("paper_venue") or row.get("venue") or row.get("source") or "").lower()
    is_poly = "polymarket" in venue or "gamma" in venue
    for key in ("last_price", "over_price", "yes_price"):
        val = row.get(key)
        if not valid_yes_price(val):
            continue
        price = float(val)
        if is_poly and abs(price - 0.5) < POLY_PLACEHOLDER_MID_BAND:
            continue
        return price
    return None


def executable_yes_ask(row: pd.Series | dict[str, Any]) -> float | None:
    """Price to buy YES (at-least / over). Prefer yes_ask."""
    spread = bid_ask_spread(row)
    if spread is not None and spread > MAX_BID_ASK_SPREAD:
        return None
    ask = row.get("yes_ask")
    if ask is not None and not (isinstance(ask, float) and pd.isna(ask)) and valid_yes_price(ask):
        return float(ask)
    return None


def executable_no_ask(row: pd.Series | dict[str, Any]) -> float | None:
    """Price to buy NO (under). Prefer no_ask, else 1 - yes_bid."""
    spread = bid_ask_spread(row)
    if spread is not None and spread > MAX_BID_ASK_SPREAD:
        return None
    no_ask = row.get("no_ask")
    if no_ask is not None and not (isinstance(no_ask, float) and pd.isna(no_ask)) and valid_yes_price(no_ask):
        return float(no_ask)
    bid = row.get("yes_bid")
    if bid is not None and not (isinstance(bid, float) and pd.isna(bid)):
        try:
            b = float(bid)
            if 0.0 <= b <= 1.0:
                entry = 1.0 - b
                if valid_yes_price(entry):
                    return entry
        except (TypeError, ValueError):
            pass
    return None


def paper_entry_price(side: str, market_p_yes: float) -> float | None:
    """Legacy mid-based entry (diagnostic). Prefer executable_entry_price."""
    if side == "BUY_YES":
        return float(market_p_yes)
    if side == "BUY_NO":
        return float(1.0 - market_p_yes)
    return None


def executable_entry_price(side: str, row: pd.Series | dict[str, Any]) -> float | None:
    """D-043: paper fill at executable ask for the side being bought."""
    if side == "BUY_YES":
        return executable_yes_ask(row)
    if side == "BUY_NO":
        return executable_no_ask(row)
    return None


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def model_p_at_least(mean: float, sigma: float, line: float) -> float:
    """Legacy integer-valued Normal diagnostic; exact half-line threshold correction."""
    if sigma <= 0:
        return 1.0 if mean >= line else 0.0
    z = ((math.ceil(line) - 0.5) - float(mean)) / float(sigma)
    p = 1.0 - normal_cdf(z)
    return float(min(1.0, max(0.0, p)))


def season_sigma(family: str, mean: float, n_games: float | int | None) -> float:
    """Legacy fallback width. Prefer calibrated_season_sigma from season_projections."""
    game_sig = FAMILY_GAME_SIGMA.get(family, 30.0)
    n = float(n_games) if n_games is not None and not pd.isna(n_games) else float(SEASON_GAMES_DEFAULT)
    n = max(n, 1.0)
    sigma = game_sig * math.sqrt(n)
    floor = abs(float(mean)) * MIN_SEASON_SIGMA_FRAC
    return float(max(sigma, floor, 1.0))


def game_sigma(family: str, mean: float) -> float:
    base = FAMILY_GAME_SIGMA.get(family, 30.0)
    floor = abs(float(mean)) * 0.15
    return float(max(base, floor, 1.0))


def paper_dollar_ev(side: str, model_p_yes: float, entry_price: float) -> float | None:
    """Unit-contract EV: P(win) - entry. Same stake convention as paper_pnl ($1 face)."""
    if side not in {"BUY_YES", "BUY_NO"}:
        return None
    try:
        entry = float(entry_price)
        model_p = float(model_p_yes)
    except (TypeError, ValueError):
        return None
    if entry <= 0.0 or entry >= 1.0:
        return None
    p_win = model_p if side == "BUY_YES" else (1.0 - model_p)
    return float(p_win - entry)


def paper_ev_buy_yes(model_p: float, market_p: float) -> float:
    return float(model_p) - float(market_p)


def paper_side(
    model_p: float,
    market_p: float,
    threshold: float = PAPER_EDGE_THRESHOLD,
) -> str:
    edge = paper_ev_buy_yes(model_p, market_p)
    if abs(edge) < threshold:
        return "NO_TRADE"
    if edge > 0:
        return "BUY_YES"
    return "BUY_NO"


def paper_pnl(side: str, entry_price: float, yes_won: bool, stake: float = STAKE_USD) -> float:
    p = float(entry_price)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    won = yes_won if side == "BUY_YES" else (not yes_won)
    if won:
        return float(stake) * (1.0 - p) / p
    return -float(stake)


_FAMILY_LABEL = {
    "passing_yards": "passing yards",
    "rushing_yards": "rushing yards",
    "receiving_yards": "receiving yards",
    "receptions": "receptions",
    "passing_tds": "passing TDs",
    "rushing_tds": "rushing TDs",
    "receiving_tds": "receiving TDs",
    "field_goals": "field goals",
    "completions": "completions",
    "attempts": "pass attempts",
}


def _fmt_num(value: object, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(value: object, digits: int = 0) -> str:
    try:
        return f"{100.0 * float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _audit_block(row: pd.Series | dict[str, Any]) -> str:
    """Compact prior totals + context for GUI audit (D-040)."""
    bits: list[str] = []
    prior = row.get("prior_season_total")
    if prior is not None and not (isinstance(prior, float) and pd.isna(prior)):
        bits.append(f"prior total {_fmt_num(prior, 0)}")
    career_list = str(row.get("career_seasons_list") or "")
    if career_list:
        bits.append(f"career seasons {career_list}")
    age = row.get("player_age")
    if age is not None and not (isinstance(age, float) and pd.isna(age)):
        bits.append(f"age {_fmt_num(age, 1)}")
    ts = row.get("target_share")
    if ts is not None and not (isinstance(ts, float) and pd.isna(ts)) and float(ts) > 0:
        bits.append(f"tgt share {_fmt_pct(ts, 0)}")
    dome = row.get("dome_frac")
    if dome is not None and not (isinstance(dome, float) and pd.isna(dome)):
        bits.append(f"dome {_fmt_pct(dome, 0)}")
    arch = row.get("archetype")
    if arch:
        bits.append(f"archetype {arch}")
    if not bits:
        return ""
    return "Audit: " + "; ".join(bits) + "."


def explain_paper_bet(row: pd.Series | dict[str, Any]) -> str:
    """Plain-English why this paper fill cleared the desk filters.

    Not a guarantee of profit — explains model vs market disagreement + gates.
    """
    side = str(row.get("paper_side") or "")
    if side not in {"BUY_YES", "BUY_NO"}:
        return "Not a paper fill."

    family = str(row.get("prop_family") or "prop")
    fam_label = _FAMILY_LABEL.get(family, family.replace("_", " "))
    scope = str(row.get("market_scope") or "")
    line = row.get("market_line")
    mean = row.get("model_mean")
    model_p = row.get("model_p_yes")
    market_p = row.get("paper_market_p_yes")
    edge = row.get("paper_edge_yes")
    venue = str(row.get("paper_venue") or "market")
    basis = str(row.get("prediction_basis") or "")
    expected_games = row.get("expected_games")
    role_ok = row.get("role_ok")
    season_fill_ok = row.get("season_fill_ok")
    trust = row.get("trust_score")
    opp = str(row.get("opp_flags") or "")
    rec = str(row.get("rec_flags") or "")

    direction = "over" if side == "BUY_YES" else "under"
    parts: list[str] = []

    # Core edge story
    if mean is not None and line is not None and not (isinstance(mean, float) and pd.isna(mean)):
        gap = float(mean) - float(line)
        if side == "BUY_YES":
            parts.append(
                f"Model mean {_fmt_num(mean)} {fam_label} is {_fmt_num(abs(gap))} "
                f"{'above' if gap >= 0 else 'below'} the {venue} {direction} line {_fmt_num(line)}."
            )
        else:
            parts.append(
                f"Model mean {_fmt_num(mean)} {fam_label} is {_fmt_num(abs(gap))} "
                f"{'below' if gap <= 0 else 'above'} the {venue} line {_fmt_num(line)}, so the under is preferred."
            )
    else:
        parts.append(f"Buy {direction} on {fam_label} line {_fmt_num(line)}.")

    if model_p is not None and market_p is not None and edge is not None:
        parts.append(
            f"Model P(over) {_fmt_pct(model_p)} vs market {_fmt_pct(market_p)} "
            f"(edge {_fmt_pct(edge, 1)}, threshold {_fmt_pct(PAPER_EDGE_THRESHOLD, 0)})."
        )

    # Method / role gates
    if scope == "season":
        career_seasons = row.get("career_seasons")
        career_list = str(row.get("career_seasons_list") or "")
        career_games = row.get("career_games")
        if "career" in basis:
            n_s = int(career_seasons) if career_seasons is not None and not (
                isinstance(career_seasons, float) and pd.isna(career_seasons)
            ) else None
            if n_s and career_list:
                parts.append(
                    f"Season projection uses recency-weighted career rates across {n_s} seasons "
                    f"({career_list}; newer years count more)."
                )
            else:
                parts.append(
                    "Season projection uses recency-weighted career rates (newer years count more)."
                )
        elif "v2_pass_yards" in basis or "pass_yards" in basis:
            parts.append(
                "Season projection v2: attempts x YPA with injury-rebound / career-volume gates."
            )
        elif "v2_rec" in basis or "v2_rush" in basis:
            parts.append("Season projection v2: rush share / rec YPR sticky volume model.")
        elif basis.startswith("season_proj"):
            parts.append("Season projection: prior per-game rate x expected games (shrunk).")
        if career_games is not None and not (
            isinstance(career_games, float) and pd.isna(career_games)
        ):
            parts.append(f"Career PLAYED sample in this family: {_fmt_num(career_games, 0)} games.")
        if expected_games is not None and not (isinstance(expected_games, float) and pd.isna(expected_games)):
            parts.append(f"Expected games used: {_fmt_num(expected_games, 1)}.")
        if role_ok is True:
            parts.append("Listed rank-1 role gate passed.")
        if family == "passing_yards" and season_fill_ok is True:
            parts.append("Passing-yards fill-eligible sample passed.")
        if season_fill_ok is False:
            parts.append("Note: season fill sample gate failed (rookie/thin/sophomore path).")
        if "opp_qb_change" in opp:
            parts.append("Context: team QB1 changed vs prior season.")
        if "opp_committee" in opp or "committee_backfield" in str(row.get("role_flags") or ""):
            parts.append("Context: committee / shared backfield risk.")
        if "opp_team_change" in opp:
            parts.append("Context: player changed teams.")
        if "bias_corrected" in opp:
            parts.append("Mean adjusted by historical projection bias.")
        if "team_context_d039" in opp or "sos_" in opp or "qb_eff_" in opp or "ol_proxy_" in opp:
            bits: list[str] = []
            sos_p = row.get("context_sos_pass")
            qb_r = row.get("context_qb_rank")
            ol_r = row.get("context_ol_rank")
            mult = row.get("context_mult")
            if sos_p is not None and not (isinstance(sos_p, float) and pd.isna(sos_p)):
                bits.append(f"pass-SoS soft-score {float(sos_p):+.2f}")
            if qb_r is not None and not (isinstance(qb_r, float) and pd.isna(qb_r)):
                bits.append(f"team QB eff rank {int(float(qb_r))}/32")
            if ol_r is not None and not (isinstance(ol_r, float) and pd.isna(ol_r)):
                bits.append(f"OL sack-rate rank {int(float(ol_r))}/32")
            if mult is not None and not (isinstance(mult, float) and pd.isna(mult)):
                bits.append(f"context mult {float(mult):.3f}")
            if bits:
                parts.append(
                    "Team context (free nflverse proxies, not PFF): " + "; ".join(bits) + "."
                )
            else:
                parts.append("Team context adjustment applied (defense SoS / QB / OL proxies).")
        if "quote_stale" in rec:
            parts.append("Warning: market quote is stale.")
        if trust is not None and not (isinstance(trust, float) and pd.isna(trust)):
            parts.append(f"Trust score {int(trust)}/100 (research, not ROI).")
        dollar_ev = row.get("paper_dollar_ev")
        if dollar_ev is not None and not (isinstance(dollar_ev, float) and pd.isna(dollar_ev)):
            parts.append(f"Unit $EV at entry {_fmt_num(dollar_ev, 3)}.")
        if "season_long_d040" in opp or "season_long_d040" in str(row.get("role_flags") or ""):
            parts.append(
                "D-040 levers applied (age/injury/HC/share/dome/depth/archetype as flagged)."
            )
        if "vacated_alpha_heir" in opp or "vacated_alpha_heir" in str(row.get("role_flags") or ""):
            vac = row.get("vacated_target_share")
            absorb = row.get("absorbed_target_share")
            bits = []
            if vac is not None and not (isinstance(vac, float) and pd.isna(vac)):
                bits.append(f"vacated tgt share {_fmt_pct(vac, 0)}")
            if absorb is not None and not (isinstance(absorb, float) and pd.isna(absorb)):
                bits.append(f"absorbed {_fmt_pct(absorb, 0)}")
            parts.append(
                "Vacated teammate volume (co-WR/TE left the team): mean boosted"
                + (f" ({'; '.join(bits)})" if bits else "")
                + ". Unders on alpha heirs are voided."
            )
        elif "vacated_teammate_share" in opp or "vacated_teammate_share" in str(
            row.get("role_flags") or ""
        ):
            parts.append("Receiving mean boosted for vacated teammate target share.")
        if "arrival_competition" in opp or "arrival_competition" in str(row.get("role_flags") or ""):
            parts.append(
                "Incoming high-volume pass catcher on this team compresses target share."
            )
        audit = _audit_block(row)
        if audit:
            parts.append(audit)
    else:
        if basis:
            parts.append(f"Game guess basis: {basis}.")
        role_flags = str(row.get("role_flags") or "")
        if "qb_down_haircut" in role_flags or bool(row.get("pass_catcher_qb_risk")):
            qb_st = row.get("team_qb_status") or "UNKNOWN"
            parts.append(
                f"QB-down availability: team likely QB status {qb_st}; "
                "pass-catcher mean haircut applied; BUY_YES overs blocked."
            )
        if "opp_pass_def_injury_boost" in role_flags:
            parts.append(
                "Opp pass defense thinned (key CB/S OUT): receiving/passing mean boosted."
            )
        if "opp_rush_def_injury_boost" in role_flags:
            parts.append(
                "Opp run defense thinned (key DL/LB OUT): rushing mean boosted."
            )
        if "injury_scratch" in role_flags or "listed_inactive" in role_flags:
            parts.append("Availability: player marked inactive/out — fills voided.")

    parts.append("Paper only - not a live order; prices are not model features.")
    return " ".join(parts)


def diagnose_row(
    *,
    model_mean: float | None,
    model_sigma: float | None,
    market_line: float | None,
    market_p_yes: float | None,
    venue: str,
    threshold: float = PAPER_EDGE_THRESHOLD,
    market_row: pd.Series | dict[str, Any] | None = None,
    probability_mean: bool = False,
) -> dict[str, Any]:
    """Return paper diagnostic fields for one O/U (YES = at-least line) market.

    D-043: fill decision uses executable ask edge when market_row is provided.
    Midpoint edge is retained as `paper_mid_edge_yes` (diagnostic only).

    When ``probability_mean`` is True, ``model_mean`` is already P(event) in [0,1]
    (anytime / first TD) — do not push it through the Normal CDF.
    """
    out: dict[str, Any] = {
        "model_mean": model_mean,
        "model_sigma": model_sigma,
        "market_line": market_line,
        "paper_market_p_yes": market_p_yes,
        "paper_venue": venue,
        "model_p_yes": None,
        "paper_edge_yes": None,
        "paper_mid_edge_yes": None,
        "paper_ev_yes": None,
        "paper_dollar_ev": None,
        "paper_side": "NO_MODEL",
        "paper_entry_price": None,
        "live_order": False,
        "edge_claim_allowed": False,
        "training_feature": False,
    }
    if model_mean is None or market_line is None:
        return out
    if pd.isna(model_mean) or pd.isna(market_line):
        return out
    if not probability_mean and (model_sigma is None or pd.isna(model_sigma)):
        return out

    if probability_mean:
        model_p = float(min(1.0, max(0.0, float(model_mean))))
    else:
        model_p = model_p_at_least(float(model_mean), float(model_sigma), float(market_line))
    out["model_p_yes"] = model_p
    out["line_edge"] = float(model_mean) - float(market_line)

    if market_p_yes is None or pd.isna(market_p_yes):
        out["paper_side"] = "NO_MARKET"
        return out

    mid_edge = paper_ev_buy_yes(model_p, float(market_p_yes))
    out["paper_mid_edge_yes"] = mid_edge

    side = "NO_TRADE"
    entry = None
    exec_edge = mid_edge

    if market_row is not None:
        yes_ask = executable_yes_ask(market_row)
        no_ask = executable_no_ask(market_row)
        cand: list[tuple[str, float, float]] = []
        if yes_ask is not None:
            e_yes = float(model_p - yes_ask)
            if e_yes >= threshold:
                cand.append(("BUY_YES", e_yes, yes_ask))
        if no_ask is not None:
            e_no = float((1.0 - model_p) - no_ask)
            if e_no >= threshold:
                cand.append(("BUY_NO", e_no, no_ask))
        if cand:
            side, exec_edge, entry = max(cand, key=lambda t: t[1])
        else:
            # Largest signed mid edge for transparency when neither ask clears hurdle.
            side = paper_side(model_p, float(market_p_yes), threshold=threshold)
            exec_edge = mid_edge
            entry = None
            if side in {"BUY_YES", "BUY_NO"}:
                # Mid said trade but executable did not clear — demote.
                side = "NO_TRADE"
        out["spread_cost"] = bid_ask_spread(market_row)
    else:
        side = paper_side(model_p, float(market_p_yes), threshold=threshold)
        exec_edge = mid_edge
        entry = paper_entry_price(side, float(market_p_yes)) if side in {"BUY_YES", "BUY_NO"} else None

    out["paper_edge_yes"] = exec_edge if side in {"BUY_YES", "BUY_NO"} else mid_edge
    out["paper_ev_yes"] = out["paper_edge_yes"]
    out["paper_side"] = side
    out["paper_entry_price"] = entry
    if entry is not None and side in {"BUY_YES", "BUY_NO"}:
        out["paper_dollar_ev"] = paper_dollar_ev(side, model_p, entry)
    return out


def select_one_rung_per_player_family(desk: pd.DataFrame) -> pd.DataFrame:
    """Keep at most one season ladder rung per player/family (largest |edge| among trades)."""
    if desk.empty:
        return desk
    work = desk.copy()
    season = work.loc[work["market_scope"].astype(str) == "season"].copy()
    other = work.loc[work["market_scope"].astype(str) != "season"].copy()
    if season.empty:
        return work

    trades = season.loc[season["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
    non_trades = season.loc[~season["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
    if not trades.empty:
        trades = trades.assign(_abs=trades["paper_edge_yes"].abs())
        best = trades.sort_values("_abs", ascending=False).drop_duplicates(
            subset=["player_id", "prop_family"], keep="first"
        )
        # Mark non-selected season trade rungs as NO_TRADE_LADDER for desk transparency.
        selected_keys = set(zip(best["player_id"].astype(str), best["prop_family"].astype(str), best["market_line"]))
        for idx, row in trades.iterrows():
            key = (str(row["player_id"]), str(row["prop_family"]), row["market_line"])
            if key not in selected_keys:
                season.at[idx, "paper_side"] = "NO_TRADE_LADDER"
        # Restore winners
        for idx in best.index:
            season.at[idx, "paper_side"] = trades.at[idx, "paper_side"]
            if "_abs" in season.columns:
                pass
        season = season.drop(columns=["_abs"], errors="ignore")
        # Rebuild: keep all season rows but only one BUY_* per player/family
        keep_idx = set(best.index) | set(non_trades.index)
        # Also keep NO_TRADE / NO_MARKET rows for desk; drop duplicate losing ladders from fills only later
        season.loc[~season.index.isin(keep_idx) & season["paper_side"].isin(["BUY_YES", "BUY_NO"]), "paper_side"] = (
            "NO_TRADE_LADDER"
        )

    return pd.concat([season, other], ignore_index=True)
