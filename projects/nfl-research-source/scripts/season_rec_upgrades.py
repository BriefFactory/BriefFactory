"""Season + game recommendation quality upgrades (D-033–D-047).

Bias correction, ladder scoring, portfolio caps, freshness, trust.
D-034: preferred edge band 0.08–0.25, under-skew trim, protect pass yards.
D-035: max fills per family + diversify under-trim (keep last fill per family).
D-036: min trust_score floor on season fills (drop Taylor-class weak fills).
D-037: rich consensus entry void.
D-038: career recency blend + rookie/thin fail-closed (projection-side); weak z-gap void.
D-040: correlated team stacks, min $EV, settlement-aware ladder scoring.
D-047 Phase 3: game fill policy — roster/inactive gates, kickoff-relative freshness,
one rung per kickoff, per-team/week portfolio caps, game MAE family blocks.
Prices remain non-features. No live orders.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

# Hard cap = preferred band ceiling (D-034). Edges beyond this are usually artifacts.
MAX_ABS_EDGE = 0.25
PREFERRED_EDGE_MIN = 0.08
PREFERRED_EDGE_MAX = 0.25
# Quotes older than this (hours) get a freshness flag; older than hard → no trade.
QUOTE_STALE_HOURS = 48.0
QUOTE_DEAD_HOURS = 168.0  # 7 days
# Portfolio: max season fills per team; max same-side per team.
MAX_FILLS_PER_TEAM = 3
MAX_SAME_SIDE_PER_TEAM = 2
# D-035: one family must not dominate the season book.
MAX_FILLS_PER_FAMILY = 3
# Side balance: max BUY_NO / BUY_YES (D-034 tightened from 3.0).
MAX_UNDER_OVER_RATIO = 1.5
# Families that side-balance must not wipe to zero when other unders exist.
PROTECTED_FAMILIES = frozenset({"passing_yards", "passing_tds"})
# D-036: season fills below this research trust are voided.
# D-043: model_trust floor raised slightly after removing edge from the score.
MIN_TRUST_SCORE = 75
# D-037/D-038: don't buy expensive consensus sides without a large edge.
RICH_ENTRY_PRICE = 0.65
RICH_ENTRY_MIN_ABS_EDGE = 0.15
# D-048: game-only rich survivors when |mean−line|/σ is strong enough.
GAME_RICH_Z_EXCEPTION = 1.0
# D-038: require model mean to clear the line by a meaningful z-gap.
MIN_MEAN_LINE_Z = 0.40
# D-043: $EV gate removed (redundant with executable edge ≥ 0.08).
MIN_DOLLAR_EV = 0.0  # retained for tests; apply_min_dollar_ev is a no-op
# D-043 C9: structural role-change hurdle (replaces vacated under ban).
STRUCTURAL_EDGE_MIN = 0.12
STRUCTURAL_EDGE_MIN_HIGH = 0.15
STRUCTURAL_Z_MIN = 0.55
# Correlated stacks: QB pass + same-team skill pass-catcher; same player rush+rec.
STACK_QB_FAMILIES = frozenset({"passing_yards", "passing_tds"})
STACK_SKILL_PASS = frozenset({"receiving_yards", "receptions", "receiving_tds"})
STACK_RB_FAMILIES = frozenset({"rushing_yards", "rushing_tds", "receiving_yards", "receptions", "receiving_tds"})
# D-045: season rush holdout MAE not cleared — keep season blocked.
BLOCKED_SEASON_FILL_FAMILIES = frozenset({"rushing_yards", "rushing_tds"})
# D-047/D-049: game fills — attempts/completions failed holdout MAE.
# most_* relative markets have no model yet.
# New weekly/PBP families cleared 2025 game fill-eligible MAE (2026-09-10 grade).
BLOCKED_GAME_FILL_FAMILIES = frozenset(
    {
        "anytime_td",
        "first_td",
        "team_first_td",
        "attempts",
        "completions",
        "most_receiving_yards",
        "most_rushing_yards",
        "most_passing_yards",
    }
)
# Game quote freshness vs kickoff (hours before kickoff when quote must be retrieved).
# Week-1 ladders often open 1–2 weeks out; void only when extremely early or post-kickoff.
GAME_QUOTE_MAX_AGE_BEFORE_KICKOFF_HOURS = 336.0  # 14 days
GAME_QUOTE_STALE_BEFORE_KICKOFF_HOURS = 168.0  # 7 days (flag only)
# Portfolio: max game fills per team per kickoff week; max same-side.
MAX_GAME_FILLS_PER_TEAM_WEEK = 3
MAX_GAME_SAME_SIDE_PER_TEAM_WEEK = 2
MAX_GAME_FILLS_PER_FAMILY = 4
MIN_GAME_TRUST_SCORE = 70


def apply_family_bias_correction(
    mean: float,
    family: str,
    calibration: dict[str, Any] | None,
    *,
    strength: float = 0.50,
) -> tuple[float, str | None]:
    """Shift projection by historical (actual-projected) bias so we don't systematically miss.

    bias>0 historically ⇒ we under-projected ⇒ lift mean.
    """
    bias_map = (calibration or {}).get("family_bias") or {}
    if family not in bias_map:
        return float(mean), None
    bias = float(bias_map[family])
    adjusted = float(mean) + strength * bias
    adjusted = max(adjusted, 0.0)
    return adjusted, f"bias_corr_{bias:+.1f}x{strength:.2f}"


def mean_side_agrees(side: str, model_mean: float, market_line: float) -> bool:
    """BUY_YES needs mean at/above line; BUY_NO needs mean at/below line."""
    if side == "BUY_YES":
        return float(model_mean) >= float(market_line) - 1e-9
    if side == "BUY_NO":
        return float(model_mean) <= float(market_line) + 1e-9
    return False


def enforce_edge_and_agreement(desk: pd.DataFrame, *, scope: str = "season") -> pd.DataFrame:
    """Downgrade fills outside preferred |edge| band or mean/side disagreement."""
    if desk.empty:
        return desk
    work = desk.copy()
    for idx, row in work.iterrows():
        if str(row.get("market_scope") or "") != scope:
            continue
        side = str(row.get("paper_side") or "")
        if side not in {"BUY_YES", "BUY_NO"}:
            continue
        edge = row.get("paper_edge_yes")
        mean = row.get("model_mean")
        line = row.get("market_line")
        if edge is not None and not pd.isna(edge):
            abs_edge = abs(float(edge))
            if abs_edge > MAX_ABS_EDGE:
                work.at[idx, "paper_side"] = "NO_TRADE_EDGE_CAP"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "edge_band")
                continue
        if (
            str(row.get('prop_family')) not in {'anytime_td','first_td','team_first_td'}
            and mean is not None
            and line is not None
            and not pd.isna(mean)
            and not pd.isna(line)
            and not mean_side_agrees(side, float(mean), float(line))
        ):
            work.at[idx, "paper_side"] = "NO_TRADE_MEAN_SIDE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "mean_side_disagree")
            continue
        # Stricter unders: receiving BUY_NO needs mean clearly under the line.
        if (
            side == "BUY_NO"
            and mean is not None
            and line is not None
            and not pd.isna(mean)
            and not pd.isna(line)
            and float(line) > 0
        ):
            family = str(row.get("prop_family") or "")
            if family.startswith("receiving") and float(mean) > float(line) * 0.98:
                work.at[idx, "paper_side"] = "NO_TRADE_UNDER_WEAK"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "under_weak")
    return work


def _append_flag(existing: object, flag: str) -> str:
    parts = [p for p in str(existing or "").split(",") if p]
    if flag not in parts:
        parts.append(flag)
    return ",".join(parts)


def rung_score(row: pd.Series | dict[str, Any]) -> float:
    """Prefer liquid edges inside the preferred band near the model mean (settlement-aware)."""
    try:
        edge = abs(float(row.get("paper_edge_yes") or 0.0))
    except (TypeError, ValueError):
        return 0.0
    try:
        sigma = float(row.get("model_sigma") or 1.0)
    except (TypeError, ValueError):
        sigma = 1.0
    sigma = max(sigma, 1.0)
    try:
        mean = float(row.get("model_mean") or 0.0)
        line = float(row.get("market_line") or 0.0)
    except (TypeError, ValueError):
        return edge
    z = abs(mean - line) / sigma
    if PREFERRED_EDGE_MIN <= edge <= PREFERRED_EDGE_MAX:
        band = 1.0 + (PREFERRED_EDGE_MAX - edge)
    elif edge < PREFERRED_EDGE_MIN:
        band = 0.35
    else:
        band = 0.15
    family = str(row.get("prop_family") or "")
    family_boost = 1.15 if family in PROTECTED_FAMILIES else 1.0
    # D-040: prefer rungs near the model mean (settlement-facing) and liquid mids.
    near_mean = 1.0 / (0.35 + z)
    try:
        mid = float(row.get("paper_market_p_yes") or 0.5)
        liquid = 1.0 - abs(mid - 0.5)  # prefer mid-ish markets over 5/95
        liquid = max(0.35, liquid)
    except (TypeError, ValueError):
        liquid = 0.7
    try:
        dollar_ev = float(row.get("paper_dollar_ev") or 0.0)
        ev_boost = 1.0 + max(0.0, min(dollar_ev, 0.25))
    except (TypeError, ValueError):
        ev_boost = 1.0
    return float(family_boost * band * edge * near_mean * liquid * ev_boost)

def apply_smart_rung_rule(desk: pd.DataFrame) -> pd.DataFrame:
    """At most one BUY_* season rung per player/family — best rung_score, not max |edge|."""
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[trade_mask].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    winners = trades.sort_values("_score", ascending=False).drop_duplicates(
        subset=["player_id", "prop_family"], keep="first"
    )
    winner_idx = set(winners.index)
    for idx in trades.index:
        if idx not in winner_idx:
            work.at[idx, "paper_side"] = "NO_TRADE_LADDER"
    return work


def apply_team_portfolio_caps(desk: pd.DataFrame) -> pd.DataFrame:
    """Limit correlated same-team season fills."""
    if desk.empty or "team" not in desk.columns:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[trade_mask].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    trades = trades.sort_values("_score", ascending=False)
    team_n: dict[str, int] = {}
    team_side: dict[tuple[str, str], int] = {}
    for idx, row in trades.iterrows():
        team = str(row.get("team") or "").upper() or "_NONE_"
        side = str(row.get("paper_side"))
        n = team_n.get(team, 0)
        s = team_side.get((team, side), 0)
        if n >= MAX_FILLS_PER_TEAM or s >= MAX_SAME_SIDE_PER_TEAM:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "team_portfolio_cap")
            continue
        team_n[team] = n + 1
        team_side[(team, side)] = s + 1
    return work


def apply_correlated_stack_caps(desk: pd.DataFrame) -> pd.DataFrame:
    """D-040: void lower-score same-team QB+WR stacks and same-player rush+rec doubles."""
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[trade_mask].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    trades = trades.sort_values("_score", ascending=False)

    team_qb_side: set[tuple[str, str]] = set()
    team_skill_side: set[tuple[str, str]] = set()
    player_rb_side: set[tuple[str, str]] = set()

    for idx, row in trades.iterrows():
        team = str(row.get("team") or "").upper() or "_NONE_"
        side = str(row.get("paper_side"))
        family = str(row.get("prop_family") or "")
        pid = str(row.get("player_id") or "")
        pos = str(row.get("pos_abb") or "").upper()

        if family in STACK_QB_FAMILIES:
            if (team, side) in team_skill_side:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_qb_skill_stack")
                continue
            team_qb_side.add((team, side))
        elif family in STACK_SKILL_PASS:
            if (team, side) in team_qb_side:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_qb_skill_stack")
                continue
            team_skill_side.add((team, side))

        if pos in {"RB", "FB", "HB"} and family in STACK_RB_FAMILIES:
            key = (pid, side)
            if key in player_rb_side:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_rb_multi_family")
                continue
            player_rb_side.add(key)
    return work


def apply_min_dollar_ev(
    desk: pd.DataFrame,
    *,
    min_ev: float = MIN_DOLLAR_EV,
) -> pd.DataFrame:
    """D-043: no-op — executable edge already gates P(win)-entry ≥ 0.08."""
    del min_ev  # kept for call-site compatibility
    return desk


def apply_vacated_heir_under_void(desk: pd.DataFrame) -> pd.DataFrame:
    """Compat alias → structural role hurdle (D-043 C9)."""
    return apply_structural_role_hurdle(desk)


def apply_structural_role_hurdle(desk: pd.DataFrame) -> pd.DataFrame:
    """Require higher executable edge + z-gap when role/vacancy/QB structure changed.

    Replaces the D-041 directional vacated-heir under ban. Either side may trade
    if the structural hurdle clears.
    """
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    for idx in work.loc[trade_mask].index:
        row = work.loc[idx]
        flags = f"{row.get('opp_flags') or ''},{row.get('role_flags') or ''},{row.get('rec_flags') or ''}"
        structural = any(
            token in flags
            for token in (
                "vacated_alpha_heir",
                "vacated_teammate_share",
                "arrival_competition",
                "arrival_compression",
                "opp_qb_change",
                "qb_change_on_team",
                "opp_team_change",
                "team_change",
            )
        )
        if not structural:
            continue
        family = str(row.get("prop_family") or "")
        if not (family.startswith("receiving") or family.startswith("rushing")):
            continue
        edge_need = STRUCTURAL_EDGE_MIN_HIGH if (
            ("vacated" in flags or "arrival" in flags) and ("qb_change" in flags or "opp_qb" in flags)
        ) else STRUCTURAL_EDGE_MIN
        try:
            edge = abs(float(row.get("paper_edge_yes") or 0.0))
        except (TypeError, ValueError):
            edge = 0.0
        try:
            mean = float(row.get("model_mean"))
            line = float(row.get("market_line"))
            sigma = float(row.get("model_sigma") or 0.0)
            z = abs(mean - line) / sigma if sigma > 1e-9 else 0.0
        except (TypeError, ValueError):
            z = 0.0
        if edge < edge_need or z < STRUCTURAL_Z_MIN:
            work.at[idx, "paper_side"] = "NO_TRADE_STRUCTURAL"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "structural_role_hurdle")
    return work


def apply_blocked_family_fills(desk: pd.DataFrame) -> pd.DataFrame:
    """Void season fills in families blocked pending model rebuild."""
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    for idx in work.loc[trade_mask].index:
        fam = str(work.at[idx, "prop_family"] or "")
        if fam in BLOCKED_SEASON_FILL_FAMILIES:
            work.at[idx, "paper_side"] = "NO_TRADE_FAMILY_BLOCK"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(work.at[idx, "rec_flags"], "rush_fill_blocked_d043")
    return work


def apply_family_fill_caps(
    desk: pd.DataFrame,
    *,
    max_per_family: int = MAX_FILLS_PER_FAMILY,
) -> pd.DataFrame:
    """Keep at most N season fills per prop family (best rung_score first)."""
    if desk.empty or max_per_family <= 0:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[trade_mask].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    trades = trades.sort_values("_score", ascending=False)
    family_n: dict[str, int] = {}
    for idx, row in trades.iterrows():
        family = str(row.get("prop_family") or "") or "_NONE_"
        n = family_n.get(family, 0)
        if n >= max_per_family:
            work.at[idx, "paper_side"] = "NO_TRADE_FAMILY_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "family_fill_cap")
            continue
        family_n[family] = n + 1
    return work


def quote_age_hours(retrieved_at_utc: object, now: datetime | None = None) -> float | None:
    if retrieved_at_utc is None or (isinstance(retrieved_at_utc, float) and pd.isna(retrieved_at_utc)):
        return None
    text = str(retrieved_at_utc).replace("Z", "+00:00")
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (now - ts.astimezone(timezone.utc)).total_seconds() / 3600.0)


def apply_quote_freshness(desk: pd.DataFrame, *, scope: str = "season") -> pd.DataFrame:
    if desk.empty:
        return desk
    work = desk.copy()
    now = datetime.now(timezone.utc)
    ages: list[float | None] = []
    for idx, row in work.iterrows():
        age = quote_age_hours(row.get("retrieved_at_utc"), now=now)
        ages.append(age)
        if str(row.get("market_scope") or "") != scope:
            continue
        if age is None:
            continue
        work.at[idx, "quote_age_hours"] = age
        if age >= QUOTE_DEAD_HOURS and str(row.get("paper_side")) in {"BUY_YES", "BUY_NO"}:
            work.at[idx, "paper_side"] = "NO_TRADE_STALE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "quote_stale_dead")
        elif age >= QUOTE_STALE_HOURS:
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "quote_stale")
    if "quote_age_hours" not in work.columns:
        work["quote_age_hours"] = ages
    return work


def detect_role_flips(
    current: pd.DataFrame,
    previous: pd.DataFrame | None,
) -> set[str]:
    """Return player_ids whose listed rank-1 status flipped vs previous OurLads snapshot."""
    if previous is None or previous.empty or current is None or current.empty:
        return set()

    def rank1_ids(frame: pd.DataFrame) -> set[str]:
        if "listed_rank" not in frame.columns or "player_id" not in frame.columns:
            return set()
        hit = frame.loc[pd.to_numeric(frame["listed_rank"], errors="coerce").fillna(99) <= 1.0]
        return set(hit["player_id"].astype(str))

    cur = rank1_ids(current)
    prev = rank1_ids(previous)
    return cur.symmetric_difference(prev)


def apply_role_flip_void(desk: pd.DataFrame, flipped_ids: set[str]) -> pd.DataFrame:
    if desk.empty or not flipped_ids:
        return desk
    work = desk.copy()
    for idx, row in work.iterrows():
        if str(row.get("player_id")) not in flipped_ids:
            continue
        if str(row.get("market_scope")) != "season":
            continue
        if str(row.get("paper_side")) in {"BUY_YES", "BUY_NO"}:
            work.at[idx, "paper_side"] = "NO_TRADE_ROLE_FLIP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "role_uncertain"] = True
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "listed_rank_flip")
    return work


def trust_score(row: pd.Series | dict[str, Any], family_mae: dict[str, float], family_limits: dict[str, float]) -> int:
    """Compat: model trust only (D-043). Prefer model_trust_score."""
    return model_trust_score(row, family_mae, family_limits)


def model_trust_score(
    row: pd.Series | dict[str, Any],
    family_mae: dict[str, float],
    family_limits: dict[str, float],
) -> int:
    """0-100 model trust — no prices, no edge (D-043 C11).

    Four ~25-point components: identity/role, coverage, provenance, OOS/structure.
    """
    # Identity / role evidence (0-25)
    id_score = 10
    if bool(row.get("role_ok")) is True:
        id_score += 10
    if bool(row.get("role_uncertain")) is True:
        id_score -= 8
    if bool(row.get("season_fill_ok")) is True:
        id_score += 5
    id_score = int(max(0, min(25, id_score)))

    # Historical coverage / availability (0-25)
    cov = 12
    flag_blob = (
        str(row.get("rec_flags") or "")
        + ","
        + str(row.get("opp_flags") or "")
        + ","
        + str(row.get("role_flags") or "")
    )
    flag_tokens = {t.strip() for t in flag_blob.split(",") if t.strip()}
    basis = str(row.get("prediction_basis") or "")
    if "career_recency" in flag_tokens or "career" in basis:
        cov += 8
    if "volume_v2" in basis or "bias_corr" in flag_tokens:
        cov += 3
    if flag_tokens & {"single_season_sample", "sophomore", "rookie"}:
        cov -= 10
    if flag_tokens & {"thin_prior", "injury", "chronic"}:
        cov -= 5
    cov = int(max(0, min(25, cov)))

    # Feature provenance / freshness (0-25)
    # Token match — do not treat game_quote_stale (soft 7d flag) as season quote_stale.
    prov = 18
    if "quote_stale" in flag_tokens:
        prov -= 10
    if "quote_stale_dead" in flag_tokens or "quote_dead" in flag_tokens:
        prov -= 18
    if "d040_bundle_missing" in flag_tokens:
        prov -= 15
    if "season_long_d040" in flag_tokens:
        prov += 4
    prov = int(max(0, min(25, prov)))

    # OOS calibration + structural uncertainty (0-25)
    cal = 12
    family = str(row.get("prop_family") or "")
    mae = family_mae.get(family)
    limit = family_limits.get(family)
    if mae is not None and limit is not None and limit > 0:
        ratio = mae / limit
        if ratio <= 0.7:
            cal += 10
        elif ratio <= 1.0:
            cal += 5
        else:
            cal -= 8
    if flag_tokens & {"vacated", "arrival", "committee", "qb_change", "hc_scheme", "depth_behind"}:
        cal -= 4
    cal = int(max(0, min(25, cal)))

    return int(max(0, min(100, id_score + cov + prov + cal)))


def market_opportunity_score(row: pd.Series | dict[str, Any]) -> int:
    """0-100 diagnostic market opportunity — edge/liquidity only; never gates trust."""
    score = 40
    try:
        edge = abs(float(row.get("paper_edge_yes") or 0))
        if PREFERRED_EDGE_MIN <= edge <= PREFERRED_EDGE_MAX:
            score += 30
        elif edge > MAX_ABS_EDGE:
            score -= 20
        elif edge > 0.22:
            score += 10
        else:
            score += 5
    except (TypeError, ValueError):
        pass
    try:
        spread = row.get("spread_cost")
        if spread is not None and not pd.isna(spread):
            if float(spread) <= 0.05:
                score += 15
            elif float(spread) <= 0.10:
                score += 8
            elif float(spread) > 0.12:
                score -= 10
    except (TypeError, ValueError):
        pass
    return int(max(0, min(100, score)))


def apply_trust_floor(
    desk: pd.DataFrame,
    family_mae: dict[str, float],
    family_limits: dict[str, float],
    *,
    min_trust: int = MIN_TRUST_SCORE,
) -> pd.DataFrame:
    """Void season BUY_* fills whose model_trust_score is below the floor."""
    if desk.empty or min_trust <= 0:
        return desk
    work = desk.copy()
    if "trust_score" not in work.columns:
        work["trust_score"] = pd.NA
    if "model_trust_score" not in work.columns:
        work["model_trust_score"] = pd.NA
    if "market_opportunity_score" not in work.columns:
        work["market_opportunity_score"] = pd.NA
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    for idx in work.loc[trade_mask].index:
        row = work.loc[idx]
        score = model_trust_score(row, family_mae, family_limits)
        work.at[idx, "model_trust_score"] = score
        work.at[idx, "trust_score"] = score  # ledger/GUI compat
        work.at[idx, "market_opportunity_score"] = market_opportunity_score(row)
        if int(score) < int(min_trust):
            work.at[idx, "paper_side"] = "NO_TRADE_TRUST"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "trust_floor")
    return work


def apply_rich_entry_void(
    desk: pd.DataFrame,
    *,
    rich_price: float = RICH_ENTRY_PRICE,
    min_abs_edge: float = RICH_ENTRY_MIN_ABS_EDGE,
    scope: str = "season",
    game_rich_z: float = GAME_RICH_Z_EXCEPTION,
) -> pd.DataFrame:
    """Void fills that buy an already-expensive consensus side without a large edge.

    Example: market YES=23% ⇒ BUY_NO entry≈0.77. Paying 77c for the favorite needs
    stronger model disagreement than the usual 8% band.

    D-048: for game scope only, allow rich entries when |mean−line|/σ ≥ game_rich_z
    even if |edge| < min_abs_edge (still requires prior |edge|≥0.08 band).
    """
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == scope) & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    for idx in work.loc[trade_mask].index:
        row = work.loc[idx]
        try:
            entry = float(row.get("paper_entry_price"))
        except (TypeError, ValueError):
            continue
        if pd.isna(entry) or entry < rich_price:
            continue
        try:
            abs_edge = abs(float(row.get("paper_edge_yes") or 0.0))
        except (TypeError, ValueError):
            abs_edge = 0.0
        if abs_edge >= min_abs_edge:
            continue
        if scope == "game":
            try:
                mean = float(row.get("model_mean"))
                line = float(row.get("market_line"))
                sigma = float(row.get("model_sigma") or 0.0)
            except (TypeError, ValueError):
                mean = line = sigma = float("nan")
            if (
                sigma > 0
                and not pd.isna(mean)
                and not pd.isna(line)
                and abs(mean - line) / sigma >= game_rich_z
            ):
                work.at[idx, "rec_flags"] = _append_flag(
                    row.get("rec_flags"), "rich_z_exception"
                )
                continue
        work.at[idx, "paper_side"] = "NO_TRADE_RICH"
        work.at[idx, "paper_entry_price"] = None
        work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "rich_entry")
    return work


def apply_weak_mean_gap_void(
    desk: pd.DataFrame,
    *,
    min_z: float = MIN_MEAN_LINE_Z,
    scope: str = "season",
) -> pd.DataFrame:
    """Void fills where |mean - line| / sigma is too small (weak conviction)."""
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == scope) & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    for idx in work.loc[trade_mask].index:
        row = work.loc[idx]
        try:
            mean = float(row.get("model_mean"))
            line = float(row.get("market_line"))
            sigma = float(row.get("model_sigma") or 0.0)
        except (TypeError, ValueError):
            continue
        if pd.isna(mean) or pd.isna(line):
            continue
        sigma = max(sigma, 1.0)
        z = abs(mean - line) / sigma
        if z >= min_z:
            continue
        work.at[idx, "paper_side"] = "NO_TRADE_WEAK_GAP"
        work.at[idx, "paper_entry_price"] = None
        work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "weak_mean_gap")
    return work


def _under_drop_priority(row: pd.Series, family_counts: dict[str, int] | None = None) -> float:
    """Higher = drop first. Prefer cutting crowded / receiving unders; protect sparse pass."""
    try:
        edge = abs(float(row.get("paper_edge_yes") or 0.0))
    except (TypeError, ValueError):
        edge = 0.0
    family = str(row.get("prop_family") or "")
    band_penalty = abs(edge - 0.15)
    family_penalty = 0.0
    if family.startswith("receiving"):
        family_penalty = 0.35
    elif family in PROTECTED_FAMILIES:
        family_penalty = -1.0
    crowd = 0.0
    if family_counts is not None:
        # Over-weight families already above the per-family cap intent.
        crowd = 0.25 * max(0, int(family_counts.get(family, 0)) - 1)
    return float(band_penalty + family_penalty + crowd + max(0.0, edge - PREFERRED_EDGE_MAX))


def apply_side_balance(
    desk: pd.DataFrame,
    *,
    max_under_over_ratio: float = MAX_UNDER_OVER_RATIO,
) -> pd.DataFrame:
    """D-043: diagnostic only — flag under skew; do not void fills."""
    if desk.empty:
        return desk
    work = desk.copy()
    mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[mask]
    if trades.empty:
        return work
    n_yes = int((trades["paper_side"] == "BUY_YES").sum())
    n_no = int((trades["paper_side"] == "BUY_NO").sum())
    skewed = (n_yes == 0 and n_no > 0) or (n_no > max_under_over_ratio * max(n_yes, 1))
    if skewed:
        for idx in trades.index:
            work.at[idx, "rec_flags"] = _append_flag(work.at[idx, "rec_flags"], "side_balance_diag")
    return work


def apply_portfolio_caps_with_backfill(
    desk: pd.DataFrame,
    *,
    max_per_team: int = MAX_FILLS_PER_TEAM,
    max_same_side: int = MAX_SAME_SIDE_PER_TEAM,
    max_per_family: int = MAX_FILLS_PER_FAMILY,
) -> pd.DataFrame:
    """Greedy portfolio selector with backfill (D-043 C10).

    Unary-eligible trades are scored once; caps applied in score order so a later
    failure cannot strand unused capacity behind an earlier void.
    """
    if desk.empty:
        return desk
    work = desk.copy()
    trade_mask = (work["market_scope"].astype(str) == "season") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )
    trades = work.loc[trade_mask].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    trades = trades.sort_values("_score", ascending=False)

    team_n: dict[str, int] = {}
    team_side_n: dict[tuple[str, str], int] = {}
    family_n: dict[str, int] = {}
    team_qb_skill: set[str] = set()
    player_rb_side: set[tuple[str, str]] = set()
    accepted: set = set()

    for idx, row in trades.iterrows():
        team = str(row.get("team") or "") or "_NONE_"
        side = str(row.get("paper_side") or "")
        family = str(row.get("prop_family") or "") or "_NONE_"
        pid = str(row.get("player_id") or "")

        if team_n.get(team, 0) >= max_per_team:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "team_fill_cap")
            continue
        if team_side_n.get((team, side), 0) >= max_same_side:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_SIDE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "team_side_cap")
            continue
        if family_n.get(family, 0) >= max_per_family:
            work.at[idx, "paper_side"] = "NO_TRADE_FAMILY_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "family_fill_cap")
            continue

        # Correlated QB + skill pass on same team
        if family in STACK_QB_FAMILIES and team in team_qb_skill:
            work.at[idx, "paper_side"] = "NO_TRADE_CORR"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_qb_skill")
            continue
        if family in STACK_SKILL_PASS:
            # if any accepted QB fill on team
            qb_taken = any(
                str(work.at[i, "prop_family"]) in STACK_QB_FAMILIES
                and str(work.at[i, "team"] or "") == team
                and str(work.at[i, "paper_side"]) in {"BUY_YES", "BUY_NO"}
                for i in accepted
            )
            if qb_taken or team in team_qb_skill:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_qb_skill")
                continue

        if family in STACK_RB_FAMILIES:
            key = (pid, side)
            if key in player_rb_side:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "corr_rb_multi_family")
                continue

        # Accept
        accepted.add(idx)
        team_n[team] = team_n.get(team, 0) + 1
        team_side_n[(team, side)] = team_side_n.get((team, side), 0) + 1
        family_n[family] = family_n.get(family, 0) + 1
        if family in STACK_QB_FAMILIES:
            team_qb_skill.add(team)
        if family in STACK_SKILL_PASS:
            team_qb_skill.add(team)  # blocks later QB on same team too
        if family in STACK_RB_FAMILIES:
            player_rb_side.add((pid, side))

    return work


def apply_season_policy(
    desk: pd.DataFrame,
    flipped_ids: set[str],
    family_mae: dict[str, float],
    family_limits: dict[str, float],
) -> pd.DataFrame:
    """D-043 fill stack: unary → trust → rung → portfolio backfill → side diag."""
    if desk.empty:
        return desk
    work = desk.copy()
    if "rec_flags" not in work.columns:
        work["rec_flags"] = ""
    # Phase 1: unary validity
    work = apply_blocked_family_fills(work)
    work = enforce_edge_and_agreement(work)
    work = apply_structural_role_hurdle(work)
    work = apply_quote_freshness(work)
    work = apply_role_flip_void(work, flipped_ids)
    work = apply_rich_entry_void(work)
    work = apply_weak_mean_gap_void(work)
    work = apply_trust_floor(work, family_mae, family_limits)
    # Phase 2: one rung per player/family
    work = apply_smart_rung_rule(work)
    # Phase 3: portfolio with backfill (replaces sequential team→corr→family voids)
    work = apply_portfolio_caps_with_backfill(work)
    # Diagnostic only
    work = apply_side_balance(work)
    return work


def _parse_utc(value: object) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _game_trade_mask(work: pd.DataFrame) -> pd.Series:
    return (work["market_scope"].astype(str) == "game") & work["paper_side"].isin(
        ["BUY_YES", "BUY_NO"]
    )


def apply_game_blocked_family_fills(desk: pd.DataFrame) -> pd.DataFrame:
    """Void game fills in families blocked pending MAE / calibration."""
    if desk.empty:
        return desk
    work = desk.copy()
    for idx in work.loc[_game_trade_mask(work)].index:
        fam = str(work.at[idx, "prop_family"] or "")
        if fam in BLOCKED_GAME_FILL_FAMILIES:
            work.at[idx, "paper_side"] = "NO_TRADE_FAMILY_BLOCK"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(
                work.at[idx, "rec_flags"], "game_family_blocked_d047"
            )
    return work


def apply_game_role_roster_gates(desk: pd.DataFrame) -> pd.DataFrame:
    """Fail-closed: require role_ok; block not_on_53 / listed_inactive / no model."""
    if desk.empty:
        return desk
    work = desk.copy()
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        flags = f"{row.get('role_flags') or ''},{row.get('rec_flags') or ''}"
        mean = row.get("model_mean")
        if mean is None or (isinstance(mean, float) and pd.isna(mean)):
            work.at[idx, "paper_side"] = "NO_MODEL"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_no_model")
            continue
        if "listed_inactive" in flags or "injury_scratch" in flags:
            work.at[idx, "paper_side"] = "NO_TRADE_INACTIVE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "listed_inactive")
            continue
        if (
            "qb_down_haircut" in flags
            or bool(row.get("pass_catcher_qb_risk")) is True
        ) and str(row.get("paper_side") or "") == "BUY_YES":
            work.at[idx, "paper_side"] = "NO_TRADE_QB_DOWN"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "qb_down_block_over")
            continue
        if "not_on_53" in flags or row.get("on_53") is False:
            work.at[idx, "paper_side"] = "NO_TRADE_ROSTER"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "not_on_53")
            continue
        if bool(row.get("role_ok")) is not True:
            work.at[idx, "paper_side"] = "NO_TRADE_ROLE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_role_gate")
    return work


def prior_team_by_player(outcomes: pd.DataFrame) -> dict[str, str]:
    """Most recent non-null team per player_id from outcomes (prior-season club)."""
    if outcomes is None or outcomes.empty:
        return {}
    if "player_id" not in outcomes.columns or "team" not in outcomes.columns:
        return {}
    work = outcomes.loc[
        outcomes["player_id"].notna() & outcomes["team"].notna(),
        [c for c in ("player_id", "team", "season", "week", "kickoff_utc") if c in outcomes.columns],
    ].copy()
    if work.empty:
        return {}
    sort_cols = [c for c in ("season", "week", "kickoff_utc") if c in work.columns]
    if sort_cols:
        work = work.sort_values(sort_cols)
    latest = work.groupby(work["player_id"].astype(str), sort=False).tail(1)
    out: dict[str, str] = {}
    for _, row in latest.iterrows():
        team = str(row["team"]).strip().upper()
        if team and team not in {"NAN", "NONE", "<NA>"}:
            out[str(row["player_id"])] = team
    return out


def current_team_by_player(active_roster: pd.DataFrame) -> dict[str, str]:
    """Current club per player_id from active-roster index (post-cut 53)."""
    if active_roster is None or active_roster.empty:
        return {}
    if "player_id" not in active_roster.columns or "team" not in active_roster.columns:
        return {}
    work = active_roster.loc[
        active_roster["player_id"].notna() & active_roster["team"].notna(),
        ["player_id", "team"],
    ].copy()
    if work.empty:
        return {}
    out: dict[str, str] = {}
    for _, row in work.drop_duplicates(subset=["player_id"], keep="last").iterrows():
        team = str(row["team"]).strip().upper()
        if team and team not in {"NAN", "NONE", "<NA>"}:
            out[str(row["player_id"])] = team
    return out


def apply_game_prior_team_gate(
    desk: pd.DataFrame,
    prior_teams: dict[str, str] | None = None,
    *,
    current_teams: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Void game fills when desk team != current active-roster team.

    Uses ``current_teams`` when provided. ``prior_teams`` is a deprecated alias
    kept for call-site compatibility — do not pass prior-season outcomes here;
    that incorrectly voids offseason movers (Doubs→NE, etc.).
    """
    teams = current_teams if current_teams is not None else prior_teams
    if desk.empty or not teams:
        return desk
    work = desk.copy()
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        pid = str(row.get("player_id") or "")
        expected = teams.get(pid)
        team = str(row.get("team") or "").strip().upper()
        if not expected or not team:
            continue
        if expected != team:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_MISMATCH"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(
                row.get("rec_flags"), f"roster_team_{expected}_desk_{team}"
            )
    return work

def apply_game_kickoff_window(
    desk: pd.DataFrame,
    *,
    schedule_season: int | None = None,
    week: int | None = None,
) -> pd.DataFrame:
    """Keep game fills only for the target week slate when week is provided.

    When week is None, void fills whose kickoff has already passed (vs now UTC).
    """
    if desk.empty:
        return desk
    work = desk.copy()
    now = datetime.now(timezone.utc)
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        kick = _parse_utc(row.get("kickoff_utc"))
        if kick is None:
            # Fail closed without a kickoff for governed game fills.
            work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "missing_kickoff")
            continue
        if kick <= now:
            work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "kickoff_passed")
            continue
        if week is not None:
            row_week = row.get("week")
            if row_week is not None and not pd.isna(row_week) and int(row_week) != int(week):
                work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "wrong_week")
                continue
        if schedule_season is not None:
            row_season = row.get("schedule_season")
            if (
                row_season is not None
                and not pd.isna(row_season)
                and int(row_season) != int(schedule_season)
            ):
                work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "wrong_season")
    return work


def apply_game_quote_freshness(desk: pd.DataFrame) -> pd.DataFrame:
    """Void game fills when quote retrieval is too old relative to kickoff."""
    if desk.empty:
        return desk
    work = desk.copy()
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        kick = _parse_utc(row.get("kickoff_utc"))
        retrieved = _parse_utc(row.get("retrieved_at_utc"))
        if kick is None or retrieved is None:
            continue
        hours_before = (kick - retrieved).total_seconds() / 3600.0
        # Negative ⇒ quote after kickoff (leakage / stale) — void.
        if hours_before < 0:
            work.at[idx, "paper_side"] = "NO_TRADE_STALE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "quote_after_kickoff")
            continue
        work.at[idx, "quote_hours_before_kickoff"] = hours_before
        if hours_before > GAME_QUOTE_MAX_AGE_BEFORE_KICKOFF_HOURS:
            work.at[idx, "paper_side"] = "NO_TRADE_STALE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_quote_dead")
        elif hours_before > GAME_QUOTE_STALE_BEFORE_KICKOFF_HOURS:
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_quote_stale")
    return work


def apply_game_smart_rung_rule(desk: pd.DataFrame) -> pd.DataFrame:
    """At most one BUY_* game rung per player/family/kickoff."""
    if desk.empty:
        return desk
    work = desk.copy()
    trades = work.loc[_game_trade_mask(work)].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    if "kickoff_utc" not in trades.columns:
        trades["kickoff_utc"] = ""
    winners = trades.sort_values("_score", ascending=False).drop_duplicates(
        subset=["player_id", "prop_family", "kickoff_utc"], keep="first"
    )
    winner_idx = set(winners.index)
    for idx in trades.index:
        if idx not in winner_idx:
            work.at[idx, "paper_side"] = "NO_TRADE_LADDER"
            work.at[idx, "paper_entry_price"] = None
    return work


def apply_game_portfolio_caps(
    desk: pd.DataFrame,
    *,
    max_per_team: int = MAX_GAME_FILLS_PER_TEAM_WEEK,
    max_same_side: int = MAX_GAME_SAME_SIDE_PER_TEAM_WEEK,
    max_per_family: int = MAX_GAME_FILLS_PER_FAMILY,
) -> pd.DataFrame:
    """Greedy game portfolio: caps per team×week and family."""
    if desk.empty:
        return desk
    work = desk.copy()
    trades = work.loc[_game_trade_mask(work)].copy()
    if trades.empty:
        return work
    trades = trades.assign(_score=trades.apply(rung_score, axis=1))
    trades = trades.sort_values("_score", ascending=False)

    team_week_n: dict[tuple[str, str], int] = {}
    team_week_side: dict[tuple[str, str, str], int] = {}
    family_n: dict[str, int] = {}
    team_has_qb: set[tuple[str, str]] = set()
    team_has_skill: set[tuple[str, str]] = set()
    player_rb_side: set[tuple[str, str, str]] = set()

    for idx, row in trades.iterrows():
        team = str(row.get("team") or "") or "_NONE_"
        side = str(row.get("paper_side") or "")
        family = str(row.get("prop_family") or "") or "_NONE_"
        pid = str(row.get("player_id") or "")
        week_key = str(row.get("kickoff_utc") or row.get("week") or "_")
        tw = (team, week_key)

        if team_week_n.get(tw, 0) >= max_per_team:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_team_week_cap")
            continue
        if team_week_side.get((team, week_key, side), 0) >= max_same_side:
            work.at[idx, "paper_side"] = "NO_TRADE_TEAM_SIDE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_team_side_cap")
            continue
        if family_n.get(family, 0) >= max_per_family:
            work.at[idx, "paper_side"] = "NO_TRADE_FAMILY_CAP"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_family_cap")
            continue

        # Block QB↔skill stacks on the same team/week; allow multiple skill players.
        if family in STACK_QB_FAMILIES and tw in team_has_skill:
            work.at[idx, "paper_side"] = "NO_TRADE_CORR"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_corr_qb_skill")
            continue
        if family in STACK_SKILL_PASS and tw in team_has_qb:
            work.at[idx, "paper_side"] = "NO_TRADE_CORR"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_corr_qb_skill")
            continue
        if family in STACK_RB_FAMILIES:
            rb_key = (pid, side, week_key)
            if rb_key in player_rb_side:
                work.at[idx, "paper_side"] = "NO_TRADE_CORR"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_corr_rb")
                continue

        team_week_n[tw] = team_week_n.get(tw, 0) + 1
        team_week_side[(team, week_key, side)] = team_week_side.get((team, week_key, side), 0) + 1
        family_n[family] = family_n.get(family, 0) + 1
        if family in STACK_QB_FAMILIES:
            team_has_qb.add(tw)
        if family in STACK_SKILL_PASS:
            team_has_skill.add(tw)
        if family in STACK_RB_FAMILIES:
            player_rb_side.add((pid, side, week_key))

    return work


def apply_game_trust_floor(
    desk: pd.DataFrame,
    family_mae: dict[str, float],
    family_limits: dict[str, float],
    *,
    min_trust: int = MIN_GAME_TRUST_SCORE,
) -> pd.DataFrame:
    """Void game BUY_* fills below game trust floor."""
    if desk.empty or min_trust <= 0:
        return desk
    work = desk.copy()
    if "trust_score" not in work.columns:
        work["trust_score"] = pd.NA
    if "model_trust_score" not in work.columns:
        work["model_trust_score"] = pd.NA
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        score = model_trust_score(row, family_mae, family_limits)
        work.at[idx, "model_trust_score"] = score
        work.at[idx, "trust_score"] = score
        if int(score) < int(min_trust):
            work.at[idx, "paper_side"] = "NO_TRADE_TRUST"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_trust_floor")
    return work


def apply_game_edge_and_agreement(desk: pd.DataFrame) -> pd.DataFrame:
    """Same edge band / mean-side rules, scoped to game fills only."""
    if desk.empty:
        return desk
    work = desk.copy()
    for idx in work.loc[_game_trade_mask(work)].index:
        row = work.loc[idx]
        side = str(row.get("paper_side") or "")
        edge = row.get("paper_edge_yes")
        mean = row.get("model_mean")
        line = row.get("market_line")
        if edge is not None and not pd.isna(edge):
            abs_edge = abs(float(edge))
            if abs_edge > MAX_ABS_EDGE:
                work.at[idx, "paper_side"] = "NO_TRADE_EDGE_CAP"
                work.at[idx, "paper_entry_price"] = None
                work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_edge_band")
                continue
        if (
            str(row.get('prop_family')) not in {'anytime_td','first_td','team_first_td'}
            and mean is not None
            and line is not None
            and not pd.isna(mean)
            and not pd.isna(line)
            and not mean_side_agrees(side, float(mean), float(line))
        ):
            work.at[idx, "paper_side"] = "NO_TRADE_MEAN_SIDE"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = _append_flag(row.get("rec_flags"), "game_mean_side")
    return work


def apply_game_policy(
    desk: pd.DataFrame,
    family_mae: dict[str, float],
    family_limits: dict[str, float],
    *,
    schedule_season: int | None = None,
    week: int | None = 1,
    prior_teams: dict[str, str] | None = None,
    current_teams: dict[str, str] | None = None,
) -> pd.DataFrame:
    """D-047 game fill stack: gates → freshness → trust → rung → portfolio."""
    if desk.empty:
        return desk
    work = desk.copy()
    if "rec_flags" not in work.columns:
        work["rec_flags"] = ""
    work = apply_game_blocked_family_fills(work)
    work = apply_game_role_roster_gates(work)
    work = apply_game_prior_team_gate(
        work, prior_teams=prior_teams, current_teams=current_teams
    )
    work = apply_game_kickoff_window(work, schedule_season=schedule_season, week=week)
    work = apply_game_edge_and_agreement(work)
    work = apply_game_quote_freshness(work)
    work = apply_rich_entry_void(work, scope="game")
    work = apply_weak_mean_gap_void(work, scope="game")
    work = apply_game_trust_floor(work, family_mae, family_limits)
    work = apply_game_smart_rung_rule(work)
    work = apply_game_portfolio_caps(work)
    return work


def apply_scope_policy(
    desk: pd.DataFrame,
    flipped_ids: set[str],
    family_mae: dict[str, float],
    family_limits: dict[str, float],
    *,
    scope: str = "both",
    game_family_mae: dict[str, float] | None = None,
    game_family_limits: dict[str, float] | None = None,
    schedule_season: int | None = None,
    week: int | None = 1,
    prior_teams: dict[str, str] | None = None,
    current_teams: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Apply season and/or game fill policy (D-043 + D-047)."""
    if desk.empty:
        return desk
    work = desk.copy()
    if scope in {"season", "both"}:
        work = apply_season_policy(work, flipped_ids, family_mae, family_limits)
    if scope in {"game", "both"}:
        work = apply_game_policy(
            work,
            game_family_mae or family_mae,
            game_family_limits or family_limits,
            schedule_season=schedule_season,
            week=week,
            prior_teams=prior_teams,
            current_teams=current_teams,
        )
    return work
