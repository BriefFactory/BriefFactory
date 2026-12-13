"""Method / bet-key hashes for evidence sync (D-043 / D-047)."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable


METHOD_SPEC_D043 = (
    "D-043|"
    "exec_ask_edge|"
    "no_mid_fill|"
    "no_dollar_ev_gate|"
    "no_team_qb_games_haircut|"
    "rush_fill_blocked|"
    "structural_role_hurdle|"
    "unary_trust_rung_portfolio_backfill|"
    "model_trust_no_edge|"
    "side_balance_diag_only|"
    "hc_dome_archetype_mean_off|"
    "slot_depth|"
    "vacancy_conservation|"
    "share_denom_weighted|"
    "carry_ypc_partial|"
    "rec_opportunity_partial|"
    "D-045|"
    "pbp_goal_line_shares|"
    "team_nonqb_carry_volume|"
    "rush_prior_anchor|"
    "rush_fill_still_blocked|"
    "D-046|"
    "rush_injury_role_fail_closed|"
    "qb_stable_avail_softer|"
    "pass_yards_avail_age_fill_blocks"
)

METHOD_SPEC_D047 = (
    METHOD_SPEC_D043
    + "|"
    "D-047|"
    "forward_game_chrono|"
    "game_calibrated_sigma|"
    "game_holdout_grade|"
    "game_fill_policy|"
    "roster_inactive_kickoff_gates|"
    "game_ladder_per_kickoff|"
    "game_team_week_portfolio|"
    "game_rush_attempts_completions_blocked|"
    "game_opening_archive_grade|"
    "D-048|"
    "game_rich_z_ge_1|"
    "game_quote_stale_not_season_stale|"
    "D-049|"
    "game_rush_yards_tds_allowlisted|"
    "season_rush_still_blocked|"
    "D-050|"
    "kalshi_covers_player_family|"
    "poly_coinflip_mid_rejected|"
    "D-051|"
    "us_venues_only|"
    "polymarket_us_not_global_gamma|"
    "D-052|"
    "backup_attempts_shrink|"
    "pass_qb1_role_clear_mean|"
    "game_family_bias_half_step|"
    "season_rush_still_blocked|"
    "D-053|"
    "kalshi_event_ticker_matchup_kickoff|"
    "void_kalshi_ticker_kickoff_mismatch|"
    "D-054|"
    "binary_career_rate_shrink|"
    "window_n_shrink_weight|"
    "D-055|"
    "pass_volume_prior_games_10|"
    "ypa_window_n_shrink|"
    "week_aware_next_opponent"
)


def method_hash_d043() -> str:
    return hashlib.sha256(METHOD_SPEC_D043.encode("utf-8")).hexdigest()[:16]


def method_hash_d047() -> str:
    return hashlib.sha256(METHOD_SPEC_D047.encode("utf-8")).hexdigest()[:16]


def _fill_key_rows(rows: Iterable[dict[str, Any]] | Any, *, scope: str) -> list[str]:
    keys: list[str] = []
    try:
        records = rows.to_dict(orient="records") if hasattr(rows, "to_dict") else list(rows)
    except Exception:
        records = []
    for r in records:
        if str(r.get("market_scope") or "").lower() != scope:
            continue
        if str(r.get("paper_side") or "") not in {"BUY_YES", "BUY_NO"}:
            continue
        parts = [
            str(r.get("player_id") or ""),
            str(r.get("prop_family") or ""),
            str(r.get("market_line") or ""),
            str(r.get("paper_side") or ""),
            str(r.get("paper_venue") or ""),
        ]
        if scope == "game":
            parts.append(str(r.get("kickoff_utc") or ""))
            parts.append(str(r.get("market_ticker") or r.get("market_id") or ""))
        keys.append("|".join(parts))
    keys.sort()
    return keys


def bet_key_hash(rows: Iterable[dict[str, Any]] | Any) -> str:
    """Stable hash of season fill identity keys (player, family, line, side)."""
    keys = _fill_key_rows(rows, scope="season")
    blob = "\n".join(keys).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def game_bet_key_hash(rows: Iterable[dict[str, Any]] | Any) -> str:
    """Stable hash of game fill identity keys (includes kickoff + ticker)."""
    keys = _fill_key_rows(rows, scope="game")
    blob = "\n".join(keys).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
