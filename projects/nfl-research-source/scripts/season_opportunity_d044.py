"""D-044/D-045: opportunity rebuild + availability mixture (free/public only).

- Rushing: team non-QB carries × carry share × YPC; rush TDs via PBP goal-line share.
- Receiving: team targets × target share × catch rate / YPT / TD rate.
- Availability: explicit healthy / mild-miss / severe-miss mixture on expected games.

Prices never features. No live orders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

# League proxies (REG).
LEAGUE_TEAM_NONQB_CARRIES_PG = 22.0
LEAGUE_TEAM_TARGETS_PG = 32.0
LEAGUE_TEAM_RUSH_TD_PG = 0.85
LEAGUE_TEAM_PASS_TD_PG = 1.55
LEAGUE_YPC = 4.25
LEAGUE_CATCH = 0.62
LEAGUE_YPT = 11.5
LEAGUE_TD_PER_TARGET = 0.055

# Committee gate (review C3).
COMMITTEE_SHARE_MAX = 0.40
COMMITTEE_PEER_MIN = 0.30

REC_FAMILIES = frozenset({"receiving_yards", "receptions", "receiving_tds"})
RUSH_FAMILIES = frozenset({"rushing_yards", "rushing_tds"})
RB_POS = frozenset({"RB", "FB", "HB"})


def _shrink(rate: float, n: float, league: float, k: float = 8.0) -> float:
    w = float(n) / (float(n) + k)
    return w * float(rate) + (1.0 - w) * float(league)


def _norm_team(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    aliases = {"LAR": "LA", "RAM": "LA", "ARZ": "ARI", "JAC": "JAX", "WSH": "WAS"}
    return aliases.get(text, text)


def build_team_nonqb_carry_pg(week_stats: pd.DataFrame, *, season: int) -> dict[str, float]:
    """team -> REG non-QB carries per team-game."""
    if week_stats.empty:
        return {}
    work = week_stats.copy()
    if "season" in work.columns:
        work = work.loc[pd.to_numeric(work["season"], errors="coerce") == int(season)]
    st = work.get("season_type", work.get("game_type"))
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    if work.empty or "carries" not in work.columns or "team" not in work.columns:
        return {}
    work["carries"] = pd.to_numeric(work["carries"], errors="coerce").fillna(0.0)
    work["team"] = work["team"].map(_norm_team)
    if "position" in work.columns:
        pos = work["position"].astype(str).str.upper()
        work = work.loc[~pos.isin({"QB"})].copy()
    # Team-game proxy: unique weeks with any non-QB carry, else player-week count / roster size.
    out: dict[str, float] = {}
    for team, chunk in work.groupby("team"):
        if team is None:
            continue
        carries = float(chunk["carries"].sum())
        if "week" in chunk.columns:
            n_games = float(chunk.loc[chunk["carries"] > 0, "week"].nunique())
            if n_games <= 0:
                n_games = float(chunk["week"].nunique())
        else:
            n_games = 17.0
        if n_games > 0:
            out[str(team)] = float(carries / n_games)
    return out


def load_pbp_for_season(root: Path, season: int) -> pd.DataFrame:
    pointer = root / "data" / "raw" / "nflverse" / "latest.json"
    if not pointer.is_file():
        return pd.DataFrame()
    capture = root / json.loads(pointer.read_text(encoding="utf-8"))["capture_dir"]
    path = capture / "pbp" / f"play_by_play_{season}.parquet"
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def build_goal_line_index(pbp: pd.DataFrame, *, season: int) -> dict[str, dict[str, float]]:
    """player_id -> goal-line carry shares inside opponent 10 / 5.

    Uses free nflverse PBP: rush attempts with yardline_100 <= 10 / <= 5.
    """
    if pbp is None or pbp.empty:
        return {}
    work = pbp.copy()
    if "season" in work.columns:
        work = work.loc[pd.to_numeric(work["season"], errors="coerce") == int(season)]
    st = work.get("season_type")
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    # rusher id
    rusher_col = None
    for cand in ("rusher_player_id", "rusher_id", "ball_carrier_player_id"):
        if cand in work.columns:
            rusher_col = cand
            break
    if rusher_col is None or "yardline_100" not in work.columns:
        return {}
    if "rush_attempt" in work.columns:
        work = work.loc[pd.to_numeric(work["rush_attempt"], errors="coerce").fillna(0) == 1]
    elif "play_type" in work.columns:
        work = work.loc[work["play_type"].astype(str).str.lower().eq("run")]
    else:
        return {}
    work["yardline_100"] = pd.to_numeric(work["yardline_100"], errors="coerce")
    work = work.loc[work["yardline_100"].notna() & work[rusher_col].notna()].copy()
    work["player_id"] = work[rusher_col].astype(str)
    work["posteam"] = work["posteam"].map(_norm_team) if "posteam" in work.columns else None

    inside10 = work.loc[work["yardline_100"] <= 10.0]
    inside5 = work.loc[work["yardline_100"] <= 5.0]
    if inside10.empty:
        return {}

    team_i10 = inside10.groupby("posteam").size() if "posteam" in inside10.columns else pd.Series(dtype=float)
    team_i5 = inside5.groupby("posteam").size() if not inside5.empty and "posteam" in inside5.columns else pd.Series(dtype=float)

    out: dict[str, dict[str, float]] = {}
    for pid, chunk in inside10.groupby("player_id"):
        team = _norm_team(chunk["posteam"].dropna().iloc[-1]) if chunk["posteam"].notna().any() else None
        n10 = float(len(chunk))
        n5 = float(len(inside5.loc[inside5["player_id"] == pid])) if not inside5.empty else 0.0
        t10 = float(team_i10.get(team, 0.0)) if team is not None else 0.0
        t5 = float(team_i5.get(team, 0.0)) if team is not None else 0.0
        out[str(pid)] = {
            "goal_line_carries_10": n10,
            "goal_line_carries_5": n5,
            "goal_line_share_10": float(n10 / t10) if t10 > 0 else 0.0,
            "goal_line_share_5": float(n5 / t5) if t5 > 0 else 0.0,
            "team": team or "",
        }
    return out


def build_team_rush_td_pg(week_stats: pd.DataFrame, *, season: int) -> dict[str, float]:
    """team -> REG rush TDs per team-game (non-QB rush TDs summed)."""
    if week_stats.empty:
        return {}
    work = week_stats.copy()
    if "season" in work.columns:
        work = work.loc[pd.to_numeric(work["season"], errors="coerce") == int(season)]
    st = work.get("season_type", work.get("game_type"))
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    if work.empty or "rushing_tds" not in work.columns or "team" not in work.columns:
        return {}
    work["rushing_tds"] = pd.to_numeric(work["rushing_tds"], errors="coerce").fillna(0.0)
    work["team"] = work["team"].map(_norm_team)
    if "position" in work.columns:
        pos = work["position"].astype(str).str.upper()
        work = work.loc[~pos.isin({"QB"})].copy()
    out: dict[str, float] = {}
    for team, chunk in work.groupby("team"):
        if team is None:
            continue
        tds = float(chunk["rushing_tds"].sum())
        if "week" in chunk.columns:
            n_games = float(chunk.loc[chunk["rushing_tds"] > 0, "week"].nunique())
            if n_games <= 0:
                n_games = float(chunk["week"].nunique())
        else:
            n_games = 17.0
        if n_games > 0:
            out[str(team)] = float(tds / n_games)
    return out


def attach_team_and_goal_line(
    share_index: dict[str, dict[str, float]],
    *,
    team_carry_pg: dict[str, float],
    goal_line: dict[str, dict[str, float]],
    player_team: dict[str, str] | None = None,
    team_rush_td_pg: dict[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Merge team carry rate + goal-line shares onto share_index rows."""
    out = {k: dict(v) for k, v in share_index.items()}
    team_rush_td_pg = team_rush_td_pg or {}
    for pid, row in out.items():
        team = None
        if player_team and pid in player_team:
            team = player_team[pid]
        gl = goal_line.get(pid) or {}
        if not team and gl.get("team"):
            team = str(gl["team"])
        if team:
            row["team_nonqb_carries_pg"] = float(
                team_carry_pg.get(team) or LEAGUE_TEAM_NONQB_CARRIES_PG
            )
            row["team_rush_td_pg"] = float(
                team_rush_td_pg.get(team) or LEAGUE_TEAM_RUSH_TD_PG
            )
        else:
            row["team_nonqb_carries_pg"] = LEAGUE_TEAM_NONQB_CARRIES_PG
            row["team_rush_td_pg"] = LEAGUE_TEAM_RUSH_TD_PG
        if gl:
            row["goal_line_share_10"] = float(gl.get("goal_line_share_10") or 0.0)
            row["goal_line_share_5"] = float(gl.get("goal_line_share_5") or 0.0)
            row["goal_line_carries_10"] = float(gl.get("goal_line_carries_10") or 0.0)
            row["goal_line_carries_5"] = float(gl.get("goal_line_carries_5") or 0.0)
    return out


def enrich_share_index_with_tds(week_stats: pd.DataFrame, share_index: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """Add rushing/receiving TD totals and team TD shares into share_index."""
    if week_stats.empty or not share_index:
        return share_index
    work = week_stats.copy()
    st = work.get("season_type", work.get("game_type"))
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    for col in ("rushing_tds", "receiving_tds", "rushing_yards", "player_id", "team"):
        if col in work.columns and col != "player_id" and col != "team":
            work[col] = pd.to_numeric(work[col], errors="coerce")
    if "player_id" not in work.columns:
        return share_index
    work["player_id"] = work["player_id"].astype(str)

    team_rush_td = (
        work.groupby("team")["rushing_tds"].sum()
        if "rushing_tds" in work.columns and "team" in work.columns
        else pd.Series(dtype=float)
    )
    team_rec_td = (
        work.groupby("team")["receiving_tds"].sum()
        if "receiving_tds" in work.columns and "team" in work.columns
        else pd.Series(dtype=float)
    )
    # Peer carry shares by team for committee detection.
    team_players: dict[str, list[tuple[str, float]]] = {}
    out = {k: dict(v) for k, v in share_index.items()}
    for pid, chunk in work.groupby("player_id"):
        pid_s = str(pid)
        row = out.setdefault(pid_s, {})
        rush_td = float(chunk["rushing_tds"].sum()) if "rushing_tds" in chunk.columns else 0.0
        rec_td = float(chunk["receiving_tds"].sum()) if "receiving_tds" in chunk.columns else 0.0
        rush_yds = float(chunk["rushing_yards"].sum()) if "rushing_yards" in chunk.columns else float(row.get("rushing_yards") or 0.0)
        team = None
        if "team" in chunk.columns and chunk["team"].notna().any():
            team = str(chunk["team"].dropna().iloc[-1]).strip().upper()
        row["rushing_tds"] = rush_td
        row["receiving_tds"] = rec_td
        row["rushing_yards"] = rush_yds
        t_rush = float(team_rush_td.get(team, 0.0)) if team else 0.0
        t_rec = float(team_rec_td.get(team, 0.0)) if team else 0.0
        row["rush_td_share"] = float(rush_td / t_rush) if t_rush > 0 else 0.0
        row["rec_td_share"] = float(rec_td / t_rec) if t_rec > 0 else 0.0
        if team:
            team_players.setdefault(team, []).append((pid_s, float(row.get("carry_share") or 0.0)))

    for team, members in team_players.items():
        members_sorted = sorted(members, key=lambda x: x[1], reverse=True)
        for i, (pid_s, cs) in enumerate(members_sorted):
            peers = [c for j, (p, c) in enumerate(members_sorted) if j != i]
            largest_peer = max(peers) if peers else 0.0
            out[pid_s]["largest_teammate_carry_share"] = float(largest_peer)
            out[pid_s]["team_rb_count"] = float(len(members_sorted))
    return out


def availability_mixture(
    sticky_games: float,
    *,
    prior_games: float,
    prior2_games: float,
    career_games: float,
    career_seasons: int,
    family: str,
) -> tuple[float, float, list[str]]:
    """Explicit healthy / mild-miss / severe-miss mixture on expected games.

    Returns (mean_games, sigma_inflate, flags).
    """
    flags: list[str] = ["availability_mixture_d044"]
    g_full = float(max(1.0, min(sticky_games, 17.0)))
    g_mild = float(max(1.0, g_full * 0.58))
    g_sev = float(max(1.0, min(6.0, g_full * 0.32)))

    if family.startswith("passing"):
        # D-046: stable prior-year QBs were over-haired (ge10 MAE). Milder baseline.
        p_mild, p_sev = 0.10, 0.05
    elif family.startswith("rush"):
        # Milder than first cut — RB slate misses are common but mixture was over-shrinking means.
        p_mild, p_sev = 0.12, 0.07
    else:
        p_mild, p_sev = 0.14, 0.07

    career_avg = (
        float(career_games) / max(float(career_seasons), 1.0)
        if career_seasons > 0
        else float(prior_games)
    )
    if float(prior_games) < 12:
        p_mild += 0.05
        p_sev += 0.04
        flags.append("avail_prior_thin")
    if career_avg < 12 and career_seasons >= 2:
        p_mild += 0.04
        p_sev += 0.05
        flags.append("avail_career_thin")
    if float(prior2_games) < 10 and float(prior_games) >= 12:
        # rebound year: keep mild risk elevated
        p_mild += 0.03
        flags.append("avail_rebound_year")

    # D-046: durable QB with thick prior — trust closer to sticky games; sigma still inflated.
    if (
        family.startswith("passing")
        and float(prior_games) >= 15
        and career_avg >= 14
        and "avail_rebound_year" not in flags
        and "avail_prior_thin" not in flags
        and "avail_career_thin" not in flags
    ):
        p_mild = min(p_mild, 0.06)
        p_sev = min(p_sev, 0.03)
        flags.append("avail_stable_qb_d046")

    p_sev = min(0.28, p_sev)
    p_mild = min(0.32, p_mild)
    p_full = max(0.40, 1.0 - p_mild - p_sev)
    total = p_full + p_mild + p_sev
    p_full, p_mild, p_sev = p_full / total, p_mild / total, p_sev / total

    mean_g = p_full * g_full + p_mild * g_mild + p_sev * g_sev
    var = (
        p_full * (g_full - mean_g) ** 2
        + p_mild * (g_mild - mean_g) ** 2
        + p_sev * (g_sev - mean_g) ** 2
    )
    # Inflate sigma with mixture CV (capped).
    cv = (var**0.5) / max(mean_g, 1.0)
    sigma_inflate = float(1.0 + min(0.22, 0.55 * cv))
    mean_g = float(max(1.0, min(17.0, mean_g)))
    return mean_g, sigma_inflate, flags


# Flags / conditions that void rush season fills (D-046 injury/role fail-closed).
RUSH_FILL_BLOCK_FLAGS = frozenset(
    {
        "committee_hard_fill_block_d044",
        "committee_soft_fill_block_d045",
        "committee_backfield",
        "opp_committee",
        "age_rb_decline",
        "age_rb_steep_decline",
        "hc_scheme_change",
        "scheme_change_uncertain",
        "injury_durability_haircut",
        "injury_rebound_sigma",
        "chronic_miss_games_dist",
        "chronic_injury_fill_block",
        "avail_prior_thin",
        "avail_career_thin",
        "avail_rebound_year",
        "team_change",
        "rush_role_thin_prior_games",
        "rush_role_low_carry_share",
        "rush_role_peer_threat",
        "rush_role_low_prior_volume",
    }
)


def rush_injury_role_fill_gate(
    *,
    family: str,
    prior_games: float,
    prior_total: float,
    share_row: dict[str, float] | None,
    flags_so_far: list[str],
) -> tuple[bool, list[str]]:
    """Fail-closed rush season fills on injury / committee / role-risk signals."""
    extra: list[str] = []
    fill_ok = True
    if family not in RUSH_FAMILIES:
        return True, extra

    cs = float((share_row or {}).get("carry_share") or 0.0)
    peer = float((share_row or {}).get("largest_teammate_carry_share") or 0.0)

    if float(prior_games) < 14:
        fill_ok = False
        extra.append("rush_role_thin_prior_games")
    if cs > 0 and cs < 0.48:
        fill_ok = False
        extra.append("rush_role_low_carry_share")
    if peer >= 0.28:
        fill_ok = False
        extra.append("rush_role_peer_threat")
    if family == "rushing_yards" and float(prior_total or 0.0) < 1000:
        fill_ok = False
        extra.append("rush_role_low_prior_volume")
    if family == "rushing_tds" and float((share_row or {}).get("rushing_tds") or 0.0) < 6:
        # Need a clear goal-line / TD history to fill rush TD season markets.
        gl_n = float((share_row or {}).get("goal_line_carries_10") or 0.0)
        if gl_n < 12:
            fill_ok = False
            extra.append("rush_role_low_prior_volume")

    blocked = set(flags_so_far) & RUSH_FILL_BLOCK_FLAGS
    if blocked:
        fill_ok = False
    return fill_ok, extra


def project_rush_opportunity(
    *,
    family: str,
    base_projected: float,
    expected_games: float,
    share_row: dict[str, float] | None,
    prior_total: float,
) -> tuple[float, list[str], dict[str, Any], bool]:
    """Carry×YPC (yards) or rush-TD share (TDs). Returns mean, flags, detail, fill_ok."""
    flags: list[str] = []
    detail: dict[str, Any] = {}
    fill_ok = True
    if not share_row or family not in RUSH_FAMILIES:
        return float(base_projected), flags, detail, fill_ok

    cs = float(share_row.get("carry_share") or 0.0)
    carries = float(share_row.get("carries") or 0.0)
    n_g = max(float(share_row.get("n_games") or 0.0), 1.0)
    peer = float(share_row.get("largest_teammate_carry_share") or 0.0)
    detail["carry_share"] = cs
    detail["largest_teammate_carry_share"] = peer

    if cs < COMMITTEE_SHARE_MAX and peer >= COMMITTEE_PEER_MIN:
        fill_ok = False
        flags.append("committee_hard_fill_block_d044")
    # Also fail-closed on soft committee flags already in the row (depth chart / share < 0.40).
    if cs > 0 and cs < 0.42 and peer >= 0.22:
        fill_ok = False
        if "committee_hard_fill_block_d044" not in flags:
            flags.append("committee_soft_fill_block_d045")

    team_carries_pg = float(
        share_row.get("team_nonqb_carries_pg") or LEAGUE_TEAM_NONQB_CARRIES_PG
    )
    team_carries_pg = max(14.0, min(32.0, team_carries_pg))
    detail["team_nonqb_carries_pg"] = team_carries_pg
    team_rush_td_pg = float(share_row.get("team_rush_td_pg") or LEAGUE_TEAM_RUSH_TD_PG)
    team_rush_td_pg = max(0.35, min(1.60, team_rush_td_pg))
    detail["team_rush_td_pg"] = team_rush_td_pg

    if family == "rushing_yards":
        if carries < 30 or cs < 0.08:
            return float(base_projected), flags, detail, fill_ok
        rush_yds = float(share_row.get("rushing_yards") or prior_total or 0.0)
        ypc_raw = rush_yds / carries if carries > 0 else LEAGUE_YPC
        ypc = _shrink(ypc_raw, carries / 4.0, LEAGUE_YPC)
        ypc = max(3.0, min(5.8, ypc))
        # Team-specific volume × share, blended with own carry rate (D-045).
        carries_pg = carries / n_g
        from_rate = carries_pg * ypc * float(expected_games)
        from_share = cs * team_carries_pg * ypc * float(expected_games)
        from_carry = 0.50 * from_rate + 0.50 * from_share
        # Prior-anchor heavily — opportunity alone loses to RB role/injury lottery.
        prior_anchor = float(prior_total) if prior_total and prior_total > 0 else from_carry
        # Scale prior to expected games vs prior n_games.
        prior_pg = prior_anchor / n_g
        prior_scaled = prior_pg * float(expected_games)
        w_opp = 0.30 if carries >= 150 else 0.22
        mean = w_opp * from_carry + (1.0 - w_opp) * (
            0.55 * prior_scaled + 0.45 * float(base_projected)
        )
        flags.append("rush_carry_ypc_d045")
        detail["ypc"] = ypc
        detail["from_carry"] = from_carry
        detail["carries_pg"] = carries_pg
        detail["prior_scaled"] = prior_scaled
        return float(max(0.0, mean)), flags, detail, fill_ok

    # rushing_tds: prefer PBP goal-line share (inside-10 / inside-5), else TD share.
    gl10 = float(share_row.get("goal_line_share_10") or 0.0)
    gl5 = float(share_row.get("goal_line_share_5") or 0.0)
    gl_n = float(share_row.get("goal_line_carries_10") or 0.0)
    td_share = float(share_row.get("rush_td_share") or 0.0)
    if gl10 > 0.02 and gl_n >= 4:
        td_share = 0.50 * gl5 + 0.30 * gl10 + 0.20 * max(td_share, 0.55 * cs)
        flags.append("rush_td_goal_line_pbp_d045")
        detail["goal_line_share_10"] = gl10
        detail["goal_line_share_5"] = gl5
    elif td_share <= 0.02 and cs > 0:
        td_share = 0.55 * cs + 0.45 * 0.20
        flags.append("rush_td_share_from_carry")
    td_share = _shrink(td_share, max(carries / 5.0, max(gl_n, 4.0)), 0.22)
    td_share = max(0.05, min(0.70, td_share))
    prior_td = float(share_row.get("rushing_tds") or 0.0)
    td_pg = (prior_td / n_g) if n_g > 0 else team_rush_td_pg * 0.35
    td_pg = _shrink(td_pg, max(n_g, 4.0), team_rush_td_pg * max(cs, 0.15))
    from_gl = team_rush_td_pg * td_share * float(expected_games)
    from_prior = td_pg * float(expected_games)
    from_td = 0.45 * from_gl + 0.55 * from_prior
    w = 0.35 if prior_td >= 4 or gl_n >= 8 else 0.25
    mean = w * from_td + (1.0 - w) * float(base_projected)
    if "rush_td_goal_line_pbp_d045" not in flags:
        flags.append("rush_td_share_d044")
    detail["rush_td_share"] = td_share
    detail["from_td"] = from_td
    return float(max(0.0, mean)), flags, detail, fill_ok

def project_receiving_opportunity(
    *,
    family: str,
    base_projected: float,
    expected_games: float,
    share_row: dict[str, float] | None,
    prior_total: float,
    share_mult: float = 1.0,
) -> tuple[float, list[str], dict[str, Any]]:
    """Targets × efficiency. Vacancy/arrival applied to target share via share_mult."""
    flags: list[str] = []
    detail: dict[str, Any] = {}
    if not share_row or family not in REC_FAMILIES:
        return float(base_projected), flags, detail

    ts = float(share_row.get("target_share") or 0.0) * float(share_mult)
    ts = max(0.0, min(0.45, ts))
    detail["target_share_adj"] = ts
    if ts < 0.06:
        return float(base_projected), flags, detail

    targets = ts * LEAGUE_TEAM_TARGETS_PG * float(expected_games)
    tgt_prior = float(share_row.get("targets") or 0.0)
    rec_prior = float(share_row.get("receptions") or 0.0)  # may be absent
    n_g = max(float(share_row.get("n_games") or 0.0), 1.0)

    if family == "receptions":
        if tgt_prior >= 25 and rec_prior > 0:
            catch = _shrink(rec_prior / tgt_prior, tgt_prior / 5.0, LEAGUE_CATCH)
        else:
            catch = LEAGUE_CATCH
        catch = max(0.45, min(0.78, catch))
        opp = targets * catch
        w = 0.75 if tgt_prior >= 50 else 0.60
        mean = w * opp + (1.0 - w) * float(base_projected)
        flags.append("rec_opportunity_d044")
        detail["catch_rate"] = catch
        detail["targets"] = targets
        return float(max(0.0, mean)), flags, detail

    if family == "receiving_yards":
        if tgt_prior >= 30 and prior_total > 0:
            ypt = _shrink(float(prior_total) / tgt_prior, tgt_prior / 5.0, LEAGUE_YPT)
        else:
            ypt = LEAGUE_YPT
        ypt = max(6.5, min(16.5, ypt))
        opp = targets * ypt
        w = 0.75 if tgt_prior >= 50 else 0.60
        mean = w * opp + (1.0 - w) * float(base_projected)
        flags.append("rec_opportunity_d044")
        detail["yards_per_target"] = ypt
        detail["targets"] = targets
        return float(max(0.0, mean)), flags, detail

    # receiving_tds
    td_share = float(share_row.get("rec_td_share") or 0.0)
    if td_share <= 0.02:
        td_share = max(0.05, min(0.35, ts * 0.9))
        flags.append("rec_td_share_from_targets")
    td_share = _shrink(td_share, max(n_g, 4.0), 0.12)
    from_td = LEAGUE_TEAM_PASS_TD_PG * td_share * float(expected_games)
    # Also targets × TD rate
    td_rate = LEAGUE_TD_PER_TARGET
    if tgt_prior >= 40 and float(share_row.get("receiving_tds") or 0) > 0:
        td_rate = _shrink(
            float(share_row.get("receiving_tds") or 0) / tgt_prior,
            tgt_prior / 8.0,
            LEAGUE_TD_PER_TARGET,
        )
    from_tgt = targets * td_rate
    opp = 0.55 * from_td + 0.45 * from_tgt
    w = 0.65
    mean = w * opp + (1.0 - w) * float(base_projected)
    flags.append("rec_opportunity_d044")
    detail["rec_td_share"] = td_share
    detail["td_per_target"] = td_rate
    return float(max(0.0, mean)), flags, detail
