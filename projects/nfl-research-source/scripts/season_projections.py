"""Season-long player-prop projections (research). No market prices as features."""

from __future__ import annotations

from typing import Any

import pandas as pd

COUNT_FAMILIES = frozenset(
    {
        "passing_yards",
        "rushing_yards",
        "receiving_yards",
        "receptions",
        "passing_tds",
        "rushing_tds",
        "receiving_tds",
        "field_goals",
        "completions",
        "attempts",
        "fantasy_points_ppr",
        "rushing_attempts",
        "scrimmage_yards",
        "interceptions",
        "longest_reception",
        "longest_rush",
    }
)

# Game-only binary probabilities (model_mean = P(event)); not season totals.
BINARY_GAME_FAMILIES = frozenset({"anytime_td", "first_td", "team_first_td"})

FAMILY_POS = {
    "passing_yards": frozenset({"QB"}),
    "passing_tds": frozenset({"QB"}),
    "completions": frozenset({"QB"}),
    "attempts": frozenset({"QB"}),
    "interceptions": frozenset({"QB"}),
    "rushing_yards": frozenset({"RB", "FB", "HB"}),
    "rushing_tds": frozenset({"RB", "FB", "HB"}),
    "rushing_attempts": frozenset({"RB", "FB", "HB", "QB"}),
    "receiving_yards": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receptions": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receiving_tds": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "field_goals": frozenset({"K", "PK"}),
    "fantasy_points_ppr": frozenset({"QB", "RB", "WR", "TE", "FB", "HB"}),
    "scrimmage_yards": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
    "longest_reception": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "longest_rush": frozenset({"RB", "FB", "HB", "QB", "WR"}),
    "anytime_td": frozenset({"RB", "WR", "TE", "FB", "HB"}),
    "first_td": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
    "team_first_td": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
}

SEASON_GAMES_CAP = 17
TARGET_STARTS = 15.0
TARGET_STARTS_QB = 14.5
SHRINK_K = 5.0
MIN_GAMES_STABLE = 8
# D-043: team/QB change is uncertainty (sigma), not fewer expected games.
TEAM_CHANGE_SIGMA_INFLATE = 1.08
QB_CHANGE_SIGMA_INFLATE = 1.08
BACKUP_GAMES_MULT = 0.45
# D-045: PBP goal-line + team carry; fill-eligible MAE still >> limits
# (yards ~330 vs 110; TDs ~3.3 vs 1.5). Desk voids via BLOCKED until holdout clears.
BLOCKED_SEASON_FILL_FAMILIES = frozenset({"rushing_yards", "rushing_tds"})
# Passing-yards season fills: workhorse sample (D-034 slightly broader than D-032).
PASS_YARDS_MIN_CAREER_GAMES = 20
PASS_YARDS_MIN_ATTEMPTS_STABLE = 300
PASS_YARDS_MIN_PRIOR_GAMES_STABLE = 14
PASS_YARDS_REBOUND_PRIOR_GAMES = 12
PASS_YARDS_REBOUND_PRIOR2_GAMES = 12
PASS_YARDS_REBOUND_PRIOR2_ATTEMPTS = 350
# D-043/D-046: availability flags that void season fills (display projections still ok).
PASS_YARDS_FILL_BLOCK_FLAGS = frozenset(
    {
        "injury_rebound_prior2",
        "injury_durability_haircut",
        "chronic_miss_games_dist",
        "chronic_injury_fill_block",
        "injury_rebound_sigma",
        "pass_yards_injury_rebound_no_fill",
        "avail_prior_thin",
        "avail_career_thin",
        "avail_rebound_year",
        "age_qb_decline",
        "new_team_post_injury_year",
        "pass_yards_team_change_thin_career",
    }
)
# D-038: career lookback + rookie / thin-sample fill gates.
CAREER_MAX_LOOKBACK = 5
CAREER_RECENCY_DECAY = 0.55
THIN_CAREER_GAMES = 8
MIN_CAREER_GAMES_FILL = 16


def _norm_team(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    aliases = {"LAR": "LA", "RAM": "LA", "ARZ": "ARI", "JAC": "JAX", "WSH": "WAS"}
    return aliases.get(text, text)


def _norm_pos(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    aliases = {"PK": "K", "HB": "RB"}
    return aliases.get(text, text)


def season_played_rows(outcomes: pd.DataFrame, season: int) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame()
    return outcomes.loc[
        (outcomes["season"] == season)
        & (outcomes["season_type"].astype(str).str.upper() == "REG")
        & (outcomes["participation_flag"].astype(str).str.upper() == "PLAYED")
        & (outcomes["prop_family"].isin(COUNT_FAMILIES))
        & outcomes["player_id"].notna()
        & outcomes["official_outcome"].notna()
    ].copy()


def player_season_stats(outcomes: pd.DataFrame, season: int) -> pd.DataFrame:
    """Per player/family totals and rates for one REG season."""
    work = season_played_rows(outcomes, season)
    if work.empty:
        return pd.DataFrame(
            columns=[
                "player_id",
                "prop_family",
                "season_total",
                "n_games",
                "per_game_rate",
                "last_team",
                "display_name",
                "position",
            ]
        )
    work = work.sort_values(["player_id", "prop_family", "kickoff_utc", "game_id"])
    grouped = work.groupby(["player_id", "prop_family"], as_index=False).agg(
        season_total=("official_outcome", "sum"),
        n_games=("game_id", "nunique"),
        per_game_rate=("official_outcome", "mean"),
        last_team=("team", "last"),
        display_name=("display_name", "last"),
        position=("position", "last"),
    )
    grouped["season_total"] = grouped["season_total"].astype(float)
    grouped["per_game_rate"] = grouped["per_game_rate"].astype(float)
    grouped["last_team"] = grouped["last_team"].map(_norm_team)
    grouped["position"] = grouped["position"].map(_norm_pos)
    return grouped


def league_rates(stats: pd.DataFrame) -> dict[str, float]:
    if stats.empty:
        return {}
    out: dict[str, float] = {}
    for family, chunk in stats.groupby("prop_family"):
        # weight by games so backups don't dominate
        weights = chunk["n_games"].astype(float).clip(lower=1.0)
        out[str(family)] = float((chunk["per_game_rate"] * weights).sum() / weights.sum())
    return out


# Minimum prior-season totals for volume-peer shrink (D-037).
# All-comer league means are too low for established pass-catchers / rushers.
VOLUME_PEER_MIN_TOTAL: dict[str, float] = {
    "receptions": 40.0,
    "receiving_yards": 500.0,
    "receiving_tds": 4.0,
    "rushing_yards": 600.0,
    "rushing_tds": 4.0,
}


def volume_peer_league_rates(stats: pd.DataFrame) -> dict[str, float]:
    """League rates among players who already produced real volume last season."""
    if stats.empty:
        return {}
    out: dict[str, float] = {}
    for family, chunk in stats.groupby("prop_family"):
        fam = str(family)
        floor = VOLUME_PEER_MIN_TOTAL.get(fam)
        peer = chunk
        if floor is not None and "season_total" in chunk.columns:
            peer = chunk.loc[pd.to_numeric(chunk["season_total"], errors="coerce").fillna(0) >= floor]
        if peer.empty:
            peer = chunk
        weights = peer["n_games"].astype(float).clip(lower=1.0)
        out[fam] = float((peer["per_game_rate"] * weights).sum() / max(weights.sum(), 1.0))
    return out


def build_career_rate_index(
    outcomes: pd.DataFrame,
    *,
    prior_season: int,
    max_lookback: int = CAREER_MAX_LOOKBACK,
    decay: float = CAREER_RECENCY_DECAY,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Recency-weighted career per-game rates through prior_season (D-038).

    Returns (player_id, prop_family) -> {rate, career_games, n_seasons, seasons, ...}.
    Rookies with no PLAYED REG rows are absent (caller treats as no NFL history).
    """
    if outcomes.empty:
        return {}
    lo = int(prior_season) - int(max_lookback) + 1
    work = outcomes.loc[
        (outcomes["season"] >= lo)
        & (outcomes["season"] <= int(prior_season))
        & (outcomes["season_type"].astype(str).str.upper() == "REG")
        & (outcomes["participation_flag"].astype(str).str.upper() == "PLAYED")
        & (outcomes["prop_family"].isin(COUNT_FAMILIES))
        & outcomes["player_id"].notna()
        & outcomes["official_outcome"].notna()
    ].copy()
    if work.empty:
        return {}
    season_rows = (
        work.groupby(["player_id", "prop_family", "season"], as_index=False)
        .agg(
            season_total=("official_outcome", "sum"),
            n_games=("game_id", "nunique"),
            per_game_rate=("official_outcome", "mean"),
        )
    )
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for (pid, family), chunk in season_rows.groupby(["player_id", "prop_family"]):
        weighted_rate = 0.0
        weight_sum = 0.0
        career_games = 0.0
        seasons: list[int] = []
        for row in chunk.to_dict(orient="records"):
            season = int(row["season"])
            n_games = float(row["n_games"] or 0.0)
            if n_games <= 0:
                continue
            age = max(0, int(prior_season) - season)
            w = n_games * (float(decay) ** age)
            weighted_rate += w * float(row["per_game_rate"])
            weight_sum += w
            career_games += n_games
            seasons.append(season)
        if weight_sum <= 0:
            continue
        seasons_sorted = sorted(set(seasons), reverse=True)
        out[(str(pid), str(family))] = {
            "rate": float(weighted_rate / weight_sum),
            "career_games": float(career_games),
            "n_seasons": int(len(seasons_sorted)),
            "seasons": seasons_sorted,
            "latest_season": int(seasons_sorted[0]) if seasons_sorted else None,
        }
    return out


def listed_role_index(watch: pd.DataFrame, ourlads: pd.DataFrame | None = None) -> pd.DataFrame:
    """JOINED listed names with team/pos/rank for role gates."""
    frames: list[pd.DataFrame] = []
    if watch is not None and not watch.empty:
        w = watch.loc[watch["player_id"].notna()].copy()
        if "identity_status" in w.columns:
            w = w.loc[w["identity_status"].astype(str) == "JOINED"].copy()
        if not w.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "player_id": w["player_id"].astype(str),
                        "team": w["team"].map(_norm_team),
                        "pos_abb": w["pos_abb"].map(_norm_pos),
                        "listed_rank": pd.to_numeric(w.get("listed_rank"), errors="coerce").fillna(1),
                        "player_name": w.get("player_name", w.get("display_name_raw")),
                        "source": "named_watch",
                    }
                )
            )
    if ourlads is not None and not ourlads.empty:
        o = ourlads.loc[ourlads["player_id"].notna()].copy()
        if "identity_status" in o.columns:
            o = o.loc[o["identity_status"].astype(str) == "JOINED"].copy()
        if not o.empty:
            frames.append(
                pd.DataFrame(
                    {
                        "player_id": o["player_id"].astype(str),
                        "team": o["team"].map(_norm_team),
                        "pos_abb": o["pos_abb"].map(_norm_pos),
                        "listed_rank": pd.to_numeric(o.get("listed_rank"), errors="coerce"),
                        "player_name": o.get("player_name", o.get("display_name_raw")),
                        "source": "ourlads",
                    }
                )
            )
    if not frames:
        return pd.DataFrame(
            columns=["player_id", "team", "pos_abb", "listed_rank", "player_name", "source"]
        )
    roles = pd.concat(frames, ignore_index=True)
    roles = roles.sort_values(["player_id", "listed_rank"], na_position="last")
    return roles.drop_duplicates(subset=["player_id"], keep="first")


def _family_allows_pos(family: str, pos: str | None) -> bool:
    allowed = FAMILY_POS.get(family)
    if allowed is None:
        return True
    if pos is None:
        return False
    return pos in allowed


def expected_games(
    *,
    prior_games: float,
    listed_rank: float | None,
    team_changed: bool,
    role_ok: bool,
) -> tuple[float, list[str]]:
    flags: list[str] = []
    n = float(prior_games) if prior_games is not None else 0.0
    n = max(0.0, min(n, float(SEASON_GAMES_CAP)))
    # Regress starts toward a full-ish season for listed rank-1; backups get cut.
    if role_ok and listed_rank is not None and float(listed_rank) <= 1.0:
        games = 0.55 * n + 0.45 * TARGET_STARTS
    elif role_ok and listed_rank is not None and float(listed_rank) <= 2.0:
        games = 0.70 * n * BACKUP_GAMES_MULT + 0.30 * 6.0
        flags.append("listed_rank_gt_1")
    else:
        games = max(n * BACKUP_GAMES_MULT, 1.0)
        flags.append("not_listed_primary")
    if team_changed:
        # Availability unchanged; flag for sigma / fill gates (D-043 C2).
        flags.append("team_change")
    if n < MIN_GAMES_STABLE:
        flags.append("thin_prior_games")
        games = min(games, 12.0)
    games = float(max(1.0, min(games, float(SEASON_GAMES_CAP))))
    return games, flags


def qb_volume_by_player(outcomes: pd.DataFrame, season: int) -> dict[str, dict[str, Any]]:
    """Passing yards + attempts (+ YPA) keyed by player_id for one season."""
    yards = player_season_stats(outcomes, season)
    if yards.empty:
        return {}
    yards = yards.loc[yards["prop_family"] == "passing_yards"].copy()
    att = player_season_stats(outcomes, season)
    att = att.loc[att["prop_family"] == "attempts"].copy()
    att_map = {
        str(r["player_id"]): r
        for r in att.to_dict(orient="records")
    }
    out: dict[str, dict[str, Any]] = {}
    for row in yards.to_dict(orient="records"):
        pid = str(row["player_id"])
        a = att_map.get(pid)
        attempts_total = float(a["season_total"]) if a is not None else 0.0
        attempts_pg = float(a["per_game_rate"]) if a is not None else 0.0
        ypa = float(row["season_total"]) / attempts_total if attempts_total > 0 else None
        out[pid] = {
            "season_total": float(row["season_total"]),
            "n_games": float(row["n_games"]),
            "per_game_rate": float(row["per_game_rate"]),
            "attempts_total": attempts_total,
            "attempts_pg": attempts_pg,
            "ypa": ypa,
            "last_team": row.get("last_team"),
            "display_name": row.get("display_name"),
            "position": row.get("position"),
        }
    return out


def _shrink(rate: float, n: float, league: float) -> float:
    w = float(n) / (float(n) + SHRINK_K)
    return w * float(rate) + (1.0 - w) * float(league)


def project_passing_yards_v2(
    *,
    prior: dict[str, Any],
    prior2: dict[str, Any] | None,
    career_games: float,
    league_att_pg: float,
    league_ypa: float,
    league_yards_pg: float,
    role_ok: bool,
    listed_rank: float | None,
    team_changed: bool,
) -> tuple[float, float, list[str], str, bool]:
    """Attempts×YPA with injury rebound + career sample gate.

    Returns: projected, expected_games, flags, basis, season_fill_ok
    """
    flags: list[str] = []
    n1 = float(prior.get("n_games") or 0.0)
    n2 = float(prior2.get("n_games") or 0.0) if prior2 else 0.0
    att1 = float(prior.get("attempts_total") or 0.0)
    att2 = float(prior2.get("attempts_total") or 0.0) if prior2 else 0.0

    rebound = bool(
        n1 < PASS_YARDS_REBOUND_PRIOR_GAMES
        and prior2 is not None
        and n2 >= PASS_YARDS_REBOUND_PRIOR2_GAMES
        and att2 >= PASS_YARDS_REBOUND_PRIOR2_ATTEMPTS
    )
    if rebound:
        flags.append("injury_rebound_prior2")

    # First healthy-ish year on a new team after an injury-short prior-2 is unstable
    # (e.g. Cousins ATL 2024 → 2025 job loss). Do not allow season fills.
    new_team_post_injury = False
    if prior2 is not None and n2 < PASS_YARDS_REBOUND_PRIOR_GAMES and n1 >= 10:
        t1 = prior.get("last_team")
        t2 = prior2.get("last_team")
        if t1 and t2 and str(t1) != str(t2):
            new_team_post_injury = True
            flags.append("new_team_post_injury_year")

    # Expected games (QB-specific stickiness; never assume a full 17).
    if rebound:
        games = 0.25 * n1 + 0.75 * TARGET_STARTS_QB
        games = min(games, 15.5)
    elif role_ok and listed_rank is not None and float(listed_rank) <= 1.0:
        if n1 >= 15:
            # D-046: durable listed QB — stay closer to a full starter slate.
            games = min(0.90 * n1 + 0.10 * TARGET_STARTS_QB, 16.0)
        elif n1 >= 14:
            games = min(0.85 * n1 + 0.15 * TARGET_STARTS_QB, 15.25)
        elif n1 >= 8:
            games = min(0.70 * n1 + 0.30 * TARGET_STARTS_QB, 14.5)
        else:
            games = min(0.50 * n1 + 0.50 * 10.0, 12.0)
            flags.append("thin_prior_games")
    elif role_ok and listed_rank is not None and float(listed_rank) <= 2.0:
        games = max(n1 * BACKUP_GAMES_MULT, 1.0)
        flags.append("listed_rank_gt_1")
    else:
        games = max(n1 * BACKUP_GAMES_MULT, 1.0)
        flags.append("not_listed_primary")

    if team_changed:
        flags.append("team_change")
    games = float(max(1.0, min(games, float(SEASON_GAMES_CAP))))

    # Volume profile: rebound uses prior2; else blend prior/prior2 when both thick.
    if rebound and prior2 is not None:
        base = prior2
        n_rate = n2
    else:
        base = prior
        n_rate = n1

    att_pg = _shrink(float(base.get("attempts_pg") or league_att_pg), n_rate, league_att_pg)
    ypa_raw = base.get("ypa")
    if ypa_raw is None or float(base.get("attempts_total") or 0) < 80:
        ypa_raw = league_ypa
    ypa = _shrink(float(ypa_raw), n_rate, league_ypa)
    yards_pg = _shrink(float(base.get("per_game_rate") or league_yards_pg), n_rate, league_yards_pg)

    if (
        not rebound
        and prior2 is not None
        and n1 >= 8
        and n2 >= 8
        and att1 >= 200
        and att2 >= 200
    ):
        att_pg2 = _shrink(float(prior2.get("attempts_pg") or league_att_pg), n2, league_att_pg)
        ypa2_raw = prior2.get("ypa") if prior2.get("ypa") is not None else league_ypa
        ypa2 = _shrink(float(ypa2_raw), n2, league_ypa)
        yards_pg2 = _shrink(
            float(prior2.get("per_game_rate") or league_yards_pg), n2, league_yards_pg
        )
        att_pg = 0.7 * att_pg + 0.3 * att_pg2
        ypa = 0.7 * ypa + 0.3 * ypa2
        yards_pg = 0.7 * yards_pg + 0.3 * yards_pg2
        flags.append("two_year_volume_blend")

    projected = 0.75 * (att_pg * games * ypa) + 0.25 * (yards_pg * games)

    # D-043: injury rebound may still project for display, but never season-fill.
    # Require a stable prior volume sample (not the rebound shortcut).
    season_fill_ok = bool(
        career_games >= PASS_YARDS_MIN_CAREER_GAMES
        and not new_team_post_injury
        and not rebound
        and n1 >= PASS_YARDS_MIN_PRIOR_GAMES_STABLE
        and att1 >= PASS_YARDS_MIN_ATTEMPTS_STABLE
    )
    if rebound:
        flags.append("pass_yards_injury_rebound_no_fill")
    if not season_fill_ok:
        flags.append("pass_yards_thin_career_or_volume")

    basis = f"season_proj_v2_pass_yards_from_{int(prior.get('season', 0) or 0)}"
    return float(projected), games, flags, basis, season_fill_ok


def _sticky_games(
    n1: float,
    *,
    role_ok: bool,
    listed_rank: float | None,
    team_changed: bool,
    prior2_games: float = 0.0,
) -> tuple[float, list[str], bool]:
    """Shared expected-games helper with injury rebound for skill players."""
    flags: list[str] = []
    rebound = bool(n1 < 12 and prior2_games >= 12)
    if rebound:
        flags.append("injury_rebound_prior2")
        games = 0.30 * n1 + 0.70 * 14.0
        games = min(games, 15.5)
    elif role_ok and listed_rank is not None and float(listed_rank) <= 1.0:
        if n1 >= 14:
            games = min(0.85 * n1 + 0.15 * 14.5, 15.25)
        elif n1 >= 8:
            games = min(0.70 * n1 + 0.30 * 14.0, 14.5)
        else:
            games = min(0.50 * n1 + 0.50 * 10.0, 12.0)
            flags.append("thin_prior_games")
    elif role_ok and listed_rank is not None and float(listed_rank) <= 2.0:
        games = max(n1 * BACKUP_GAMES_MULT, 1.0)
        flags.append("listed_rank_gt_1")
    else:
        games = max(n1 * BACKUP_GAMES_MULT, 1.0)
        flags.append("not_listed_primary")
    if team_changed:
        flags.append("team_change")
    games = float(max(1.0, min(games, float(SEASON_GAMES_CAP))))
    return games, flags, rebound


def project_rush_rec_v2(
    *,
    family: str,
    prior_row: dict[str, Any],
    prior2_row: dict[str, Any] | None,
    rec_prior: dict[str, Any] | None,
    rec_prior2: dict[str, Any] | None,
    team_share: float | None,
    league_rate: float,
    league_ypr: float,
    role_ok: bool,
    listed_rank: float | None,
    team_changed: bool,
    qb_changed_on_team: bool,
    career_meta: dict[str, Any] | None = None,
) -> tuple[float, float, list[str], str]:
    """Rushing/receiving season v2: share + YPR where available, sticky games.

    D-038: when career_meta has multi-season history, use recency-weighted career rate
    instead of last-year-only (± one blend).
    """
    n1 = float(prior_row.get("n_games") or 0.0)
    n2 = float(prior2_row.get("n_games") or 0.0) if prior2_row else 0.0
    games, flags, rebound = _sticky_games(
        n1,
        role_ok=role_ok,
        listed_rank=listed_rank,
        team_changed=team_changed,
        prior2_games=n2,
    )
    if qb_changed_on_team and family.startswith("receiving"):
        # Opportunity/efficiency uncertainty — do not cut WR games (D-043 C2/C7).
        flags.append("qb_change_on_team")

    base = prior2_row if rebound and prior2_row is not None else prior_row
    n_rate = float(base.get("n_games") or n1)
    raw_rate = float(base.get("per_game_rate") or league_rate)
    used_career = False
    if (
        career_meta is not None
        and float(career_meta.get("career_games") or 0.0) >= THIN_CAREER_GAMES
        and not rebound
    ):
        raw_rate = float(career_meta["rate"])
        n_rate = float(career_meta.get("career_games") or n_rate)
        used_career = True
        n_seasons = int(career_meta.get("n_seasons") or 0)
        flags.append(f"career_recency_{n_seasons}y")
    rate = _shrink(raw_rate, n_rate, league_rate)

    if family == "receiving_yards" and rec_prior is not None:
        if used_career:
            # Career rate is already receiving yards / game.
            projected = rate * games
            flags.append("volume_v2_career_rec_yards")
            basis = "season_proj_v2_rec_yards_career"
        else:
            rec_base = rec_prior2 if rebound and rec_prior2 is not None else rec_prior
            rec_n = float(rec_base.get("n_games") or n_rate)
            rec_pg = _shrink(float(rec_base.get("per_game_rate") or 4.0), rec_n, 4.5)
            yards_total = float(base.get("season_total") or 0.0)
            rec_total = float(rec_base.get("season_total") or 0.0)
            ypr_raw = (yards_total / rec_total) if rec_total >= 20 else league_ypr
            ypr = _shrink(ypr_raw, rec_n, league_ypr)
            projected = rec_pg * games * ypr
            flags.append("volume_v2_rec_ypr")
            projected = 0.70 * projected + 0.30 * (rate * games)
            basis = f"season_proj_v2_rec_yards_from_{int(prior_row.get('season', 0) or 0)}"
    elif family in {"rushing_yards", "rushing_tds"} and team_share is not None:
        # team_share may be yard-share or carry-share; avoid canceling algebra (D-043 C3).
        share = float(max(0.05, min(team_share, 0.85)))
        if share < 0.50 and role_ok:
            flags.append("committee_backfield")
        # Mean uses lower share; do not invent a 14-game availability cut.
        share_adj = share if family == "rushing_yards" else max(share, 0.25)
        team_rate_proxy = rate / max(share, 0.15)
        from_share = team_rate_proxy * share_adj * games
        projected = 0.55 * from_share + 0.45 * (rate * games)
        flags.append("volume_v2_rush_share")
        basis = (
            f"season_proj_v2_rush_career"
            if used_career
            else f"season_proj_v2_rush_from_{int(prior_row.get('season', 0) or 0)}"
        )
    elif family in {"receptions", "receiving_tds"}:
        if (not used_career) and prior2_row is not None and n1 >= 8 and n2 >= 8 and not rebound:
            rate2 = _shrink(float(prior2_row.get("per_game_rate") or league_rate), n2, league_rate)
            raw1 = float(prior_row.get("per_game_rate") or rate)
            raw2 = float(prior2_row.get("per_game_rate") or rate2)
            if raw2 > 0 and raw1 >= 1.25 * raw2 and n1 >= 12:
                rate = 0.85 * rate + 0.15 * rate2
                flags.append("breakout_year_weight")
            else:
                rate = 0.7 * rate + 0.3 * rate2
                flags.append("two_year_rate_blend")
        projected = rate * games
        flags.append("volume_v2_sticky_rate")
        basis = (
            f"season_proj_v2_rec_rate_career"
            if used_career
            else f"season_proj_v2_rec_rate_from_{int(prior_row.get('season', 0) or 0)}"
        )
    else:
        projected = rate * games
        basis = (
            f"season_proj_v1_career"
            if used_career
            else f"season_proj_v1_from_{int(prior_row.get('season', 0) or 0)}"
        )

    return float(max(0.0, projected)), float(games), flags, basis


def _team_rush_shares(rush_stats: pd.DataFrame) -> dict[str, float]:
    """Player share of team REG rushing yards among RB/FB/HB (and QB scramblers excluded via pos)."""
    if rush_stats.empty:
        return {}
    work = rush_stats.copy()
    work["position"] = work["position"].map(_norm_pos)
    work = work.loc[work["position"].isin({"RB", "FB"})].copy()
    if work.empty:
        return {}
    team_tot = work.groupby("last_team")["season_total"].transform("sum")
    work = work.assign(share=work["season_total"] / team_tot.clip(lower=1.0))
    return {str(r["player_id"]): float(r["share"]) for r in work.to_dict(orient="records")}


def _qb1_by_team(qb_vol: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Map team -> player_id of attempt leader."""
    best: dict[str, tuple[str, float]] = {}
    for pid, v in qb_vol.items():
        team = v.get("last_team")
        if not team:
            continue
        att = float(v.get("attempts_total") or 0.0)
        prev = best.get(str(team))
        if prev is None or att > prev[1]:
            best[str(team)] = (pid, att)
    return {t: pid for t, (pid, _) in best.items()}


def project_season_from_prior(
    outcomes: pd.DataFrame,
    *,
    prior_season: int,
    roles: pd.DataFrame,
    calibration: dict[str, Any] | None = None,
    context_bundle: dict[str, Any] | None = None,
    d040_bundle: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Project next season totals.

    passing_yards: attempts×YPA + rebound (v2).
    rush/rec families: share / YPR sticky v2.
    Others: shrunk rate × expected games (v1) + optional bias correction.
    D-039: optional team context bundle (SoS / QB / OL) adjusts means slightly.
    D-040: age / injury GP / HC scheme / share / dome / depth / archetype.
    """
    stats = player_season_stats(outcomes, prior_season)
    if stats.empty:
        return pd.DataFrame()
    stats_prior2 = player_season_stats(outcomes, prior_season - 1)
    rates = league_rates(stats)
    peer_rates = volume_peer_league_rates(stats)
    career_index = build_career_rate_index(outcomes, prior_season=prior_season)
    role_map = {}
    if not roles.empty:
        for row in roles.to_dict(orient="records"):
            role_map[str(row["player_id"])] = row

    qb_prior = qb_volume_by_player(outcomes, prior_season)
    qb_prior2 = qb_volume_by_player(outcomes, prior_season - 1)
    qb1_now = _qb1_by_team(qb_prior)
    qb1_prev = _qb1_by_team(qb_prior2)

    if qb_prior:
        thick = [v for v in qb_prior.values() if v.get("attempts_total", 0) >= 150]
        if thick:
            league_att_pg = float(
                sum(v["attempts_pg"] * v["n_games"] for v in thick)
                / max(sum(v["n_games"] for v in thick), 1.0)
            )
            league_ypa = float(
                sum(v["season_total"] for v in thick)
                / max(sum(v["attempts_total"] for v in thick), 1.0)
            )
            league_yards_pg = float(
                sum(v["per_game_rate"] * v["n_games"] for v in thick)
                / max(sum(v["n_games"] for v in thick), 1.0)
            )
        else:
            league_att_pg, league_ypa, league_yards_pg = 32.0, 7.0, 220.0
    else:
        league_att_pg, league_ypa, league_yards_pg = 32.0, 7.0, 220.0

    rush_stats = stats.loc[stats["prop_family"] == "rushing_yards"].copy()
    rush_shares = _team_rush_shares(rush_stats)
    if d040_bundle is not None:
        # Ensure depth-behind can see rush shares even if builder lacked them.
        d040_bundle = {**d040_bundle, "rush_shares": {**(d040_bundle.get("rush_shares") or {}), **rush_shares}}
    rec_map = {
        str(r["player_id"]): dict(r, season=prior_season)
        for r in stats.loc[stats["prop_family"] == "receptions"].to_dict(orient="records")
    }
    rec_map2 = {
        str(r["player_id"]): dict(r, season=prior_season - 1)
        for r in stats_prior2.loc[stats_prior2["prop_family"] == "receptions"].to_dict(orient="records")
    } if not stats_prior2.empty else {}
    # League YPR
    ry = stats.loc[stats["prop_family"] == "receiving_yards"]
    if not ry.empty and rec_map:
        paired = []
        for r in ry.to_dict(orient="records"):
            pid = str(r["player_id"])
            if pid in rec_map and float(rec_map[pid].get("season_total") or 0) >= 20:
                paired.append(float(r["season_total"]) / float(rec_map[pid]["season_total"]))
        league_ypr = float(sum(paired) / len(paired)) if paired else 11.5
    else:
        league_ypr = 11.5

    prior2_by_key = {
        (str(r["player_id"]), str(r["prop_family"])): dict(r, season=prior_season - 1)
        for r in stats_prior2.to_dict(orient="records")
    } if not stats_prior2.empty else {}

    career_games_map: dict[str, float] = {}
    py = outcomes.loc[
        (outcomes["season"] <= prior_season)
        & (outcomes["season_type"].astype(str).str.upper() == "REG")
        & (outcomes["participation_flag"].astype(str).str.upper() == "PLAYED")
        & (outcomes["prop_family"] == "passing_yards")
        & outcomes["player_id"].notna()
        & outcomes["official_outcome"].notna()
    ]
    if not py.empty:
        career_games_map = (
            py.groupby(py["player_id"].astype(str))["game_id"].nunique().astype(float).to_dict()
        )

    rush_rec_families = {
        "rushing_yards",
        "rushing_tds",
        "receiving_yards",
        "receptions",
        "receiving_tds",
    }

    rows: list[dict[str, Any]] = []
    for row in stats.to_dict(orient="records"):
        player_id = str(row["player_id"])
        family = str(row["prop_family"])
        n_games = float(row["n_games"])
        raw_rate = float(row["per_game_rate"])
        # D-037: established volume players shrink toward volume peers, not all-comers.
        prior_total = float(row.get("season_total") or 0.0)
        peer_floor = VOLUME_PEER_MIN_TOTAL.get(family)
        if (
            peer_floor is not None
            and prior_total >= peer_floor
            and family in peer_rates
        ):
            league = float(peer_rates[family])
        else:
            league = float(rates.get(family, raw_rate))
        shrink = n_games / (n_games + SHRINK_K)
        rate = shrink * raw_rate + (1.0 - shrink) * league

        role = role_map.get(player_id) or {}
        pos_stat = _norm_pos(row.get("position"))
        pos_role = _norm_pos(role.get("pos_abb"))
        pos = pos_stat or pos_role
        team_now = _norm_team(role.get("team"))
        team_prior = _norm_team(row.get("last_team"))
        listed_rank = role.get("listed_rank")
        listed_rank_f = None if listed_rank is None or pd.isna(listed_rank) else float(listed_rank)
        family_pos_ok = _family_allows_pos(family, pos_stat) or _family_allows_pos(family, pos_role)
        role_ok = bool(role) and family_pos_ok and listed_rank_f is not None and listed_rank_f <= 1.0
        team_changed = bool(team_now and team_prior and team_now != team_prior)
        team_key = team_now or team_prior
        qb_changed = bool(
            team_key
            and qb1_now.get(str(team_key))
            and qb1_prev.get(str(team_key))
            and qb1_now.get(str(team_key)) != qb1_prev.get(str(team_key))
        )

        season_fill_ok = True
        opp_flags: list[str] = []
        if team_changed:
            opp_flags.append("opp_team_change")
        if qb_changed:
            opp_flags.append("opp_qb_change")
        if listed_rank_f is not None and listed_rank_f <= 1.0:
            opp_flags.append("opp_listed_primary")

        prior_v = dict(row, season=prior_season)
        prior2_v = prior2_by_key.get((player_id, family))

        if family == "passing_yards" and player_id in qb_prior:
            p1 = dict(qb_prior[player_id])
            p1["season"] = prior_season
            projected, games, flags, basis, season_fill_ok = project_passing_yards_v2(
                prior=p1,
                prior2=qb_prior2.get(player_id),
                career_games=float(career_games_map.get(player_id, n_games)),
                league_att_pg=league_att_pg,
                league_ypa=league_ypa,
                league_yards_pg=league_yards_pg,
                role_ok=role_ok,
                listed_rank=listed_rank_f,
                team_changed=team_changed,
            )
            # D-038: blend attempts×YPA with recency-weighted career yards/game.
            career_meta = career_index.get((player_id, family))
            if (
                career_meta is not None
                and float(career_meta.get("career_games") or 0.0) >= MIN_CAREER_GAMES_FILL
                and int(career_meta.get("n_seasons") or 0) >= 2
                and games > 0
            ):
                career_proj = float(career_meta["rate"]) * float(games)
                projected = 0.70 * float(projected) + 0.30 * career_proj
                flags.append(f"career_recency_{int(career_meta.get('n_seasons') or 0)}y")
                basis = "season_proj_v2_pass_yards_career"
            rate = projected / games if games else rate
            if not role_ok:
                flags.append("missing_listed_role")
        elif family in rush_rec_families:
            # Prefer carry share from d040 share_index when available (D-043 C3).
            share = rush_shares.get(player_id)
            if d040_bundle:
                sh = (d040_bundle.get("share_index") or {}).get(player_id) or {}
                cs = sh.get("carry_share")
                if family in {"rushing_yards", "rushing_tds"} and cs is not None and float(cs) > 0.05:
                    share = float(cs)
                    opp_flags.append("opp_carry_share")
            if share is not None and share < 0.40:
                opp_flags.append("opp_committee")
            career_meta = career_index.get((player_id, family))
            projected, games, flags, basis = project_rush_rec_v2(
                family=family,
                prior_row=prior_v,
                prior2_row=prior2_v,
                rec_prior=rec_map.get(player_id),
                rec_prior2=rec_map2.get(player_id),
                team_share=share,
                league_rate=league,
                league_ypr=league_ypr,
                role_ok=role_ok,
                listed_rank=listed_rank_f,
                team_changed=team_changed,
                qb_changed_on_team=qb_changed,
                career_meta=career_meta,
            )
            rate = projected / games if games else rate
            if not role_ok:
                flags.append("missing_listed_role")
            season_fill_ok = bool(role_ok)
            # D-043/D-045: rush policy block is enforced on the desk (BLOCKED_SEASON_FILL_FAMILIES),
            # not by zeroing season_fill_ok — otherwise fill-eligible MAE cannot be measured.
            if family in BLOCKED_SEASON_FILL_FAMILIES:
                flags.append("rush_fill_policy_blocked_pending_mae")
            # D-038: rookies / thin career cannot be season fills.
            cg = float((career_meta or {}).get("career_games") or n_games)
            n_seas = int((career_meta or {}).get("n_seasons") or (1 if n_games > 0 else 0))
            if cg < THIN_CAREER_GAMES:
                season_fill_ok = False
                flags.append("rookie_or_thin_career_fail_closed")
                basis = "season_proj_blocked_rookie_thin"
            elif n_seas < 2 and cg < MIN_CAREER_GAMES_FILL:
                # One partial season only — fail closed.
                season_fill_ok = False
                flags.append("sophomore_or_thin_career_no_fill")
                flags.append("single_season_sample")
            elif n_seas < 2:
                # Full-ish single NFL season (sophomore path): allow fill, flag uncertainty.
                flags.append("single_season_sample")
        else:
            games, flags = expected_games(
                prior_games=n_games,
                listed_rank=listed_rank_f,
                team_changed=team_changed,
                role_ok=role_ok,
            )
            if not role_ok:
                flags.append("missing_listed_role")
            career_meta = career_index.get((player_id, family))
            if (
                career_meta is not None
                and float(career_meta.get("career_games") or 0.0) >= THIN_CAREER_GAMES
            ):
                raw_rate = float(career_meta["rate"])
                shrink_n = float(career_meta.get("career_games") or n_games)
                rate = _shrink(raw_rate, shrink_n, league)
                flags.append(f"career_recency_{int(career_meta.get('n_seasons') or 0)}y")
                basis = "season_proj_v1_career"
            else:
                basis = f"season_proj_v1_from_{prior_season}"
            projected = rate * games
            season_fill_ok = bool(role_ok)
            cg = float((career_meta or {}).get("career_games") or n_games)
            n_seas = int((career_meta or {}).get("n_seasons") or (1 if n_games > 0 else 0))
            if cg < THIN_CAREER_GAMES:
                season_fill_ok = False
                flags.append("rookie_or_thin_career_fail_closed")
            elif n_seas < 2 and cg < MIN_CAREER_GAMES_FILL:
                season_fill_ok = False
                flags.append("sophomore_or_thin_career_no_fill")
                flags.append("single_season_sample")
            elif n_seas < 2:
                flags.append("single_season_sample")

        # Historical bias correction (D-033 / D-037).
        # Do not apply *negative* bias that pulls below recent full-season production.
        from season_rec_upgrades import apply_family_bias_correction  # local import avoid cycle

        projected_before_bias = float(projected)
        projected, bias_flag = apply_family_bias_correction(projected, family, calibration)
        if bias_flag:
            prior_total_bias = float(row.get("season_total") or 0.0)
            if (
                float(projected) < projected_before_bias
                and prior_total_bias > 0
                and projected_before_bias <= prior_total_bias * 1.05
            ):
                # Recent production already near/above pre-bias mean — keep pre-bias.
                projected = projected_before_bias
                flags.append("bias_skipped_near_prior_total")
            else:
                flags.append(bias_flag)
                opp_flags.append("bias_corrected")

        context_detail: dict[str, Any] = {}
        if context_bundle:
            from team_context_features import apply_bundle_to_projection

            projected, ctx_flags, context_detail = apply_bundle_to_projection(
                float(projected),
                family=family,
                team=team_now or team_prior,
                bundle=context_bundle,
                scope="season",
            )
            flags.extend(ctx_flags)
            for f in ctx_flags:
                if f not in opp_flags:
                    opp_flags.append(f)

        d040_detail: dict[str, Any] = {}
        sigma_inflate = 1.0
        if team_changed:
            sigma_inflate *= TEAM_CHANGE_SIGMA_INFLATE
        if qb_changed and family.startswith("receiving"):
            sigma_inflate *= QB_CHANGE_SIGMA_INFLATE
        if "committee_backfield" in flags or "opp_committee" in opp_flags:
            sigma_inflate *= 1.10
        if d040_bundle:
            from season_long_features_d040 import apply_d040_to_projection

            prior2_games_n = float((prior2_v or {}).get("n_games") or 0.0)
            career_meta_tmp = career_index.get((player_id, family)) or {}
            projected, games, d040_flags, d040_detail, fill_extra = apply_d040_to_projection(
                float(projected),
                expected_games=float(games),
                family=family,
                player_id=player_id,
                team=team_now or team_prior,
                pos=pos,
                prior_games=float(n_games),
                prior2_games=prior2_games_n,
                career_games=float(career_meta_tmp.get("career_games") or n_games),
                career_seasons=int(career_meta_tmp.get("n_seasons") or (1 if n_games > 0 else 0)),
                prior_total=float(row.get("season_total") or 0.0),
                bundle=d040_bundle,
                calibration=calibration,
            )
            flags.extend(d040_flags)
            for f in d040_flags:
                if f not in opp_flags:
                    opp_flags.append(f)
            sigma_inflate *= float(d040_detail.get("sigma_inflate") or 1.0)
            if games > 0:
                rate = float(projected) / float(games)
            if not fill_extra:
                season_fill_ok = False
        elif family.startswith("receiving") or family.startswith("rushing"):
            # D-043 R-07: required structural bundle missing → display ok, fills fail-closed.
            season_fill_ok = False
            flags.append("d040_bundle_missing_fail_closed")
            opp_flags.append("d040_bundle_missing_fail_closed")

        role_uncertain = any(
            f in flags or f in opp_flags
            for f in (
                "team_change",
                "thin_prior_games",
                "not_listed_primary",
                "missing_listed_role",
                "listed_rank_gt_1",
                "pass_yards_thin_career_or_volume",
                "committee_backfield",
                "qb_change_on_team",
                "opp_committee",
                "opp_qb_change",
                "rookie_or_thin_career_fail_closed",
                "sophomore_or_thin_career_no_fill",
                "single_season_sample",
                "injury_durability_haircut",
                "chronic_miss_games_dist",
                "chronic_injury_fill_block",
                "hc_scheme_change",
                "age_rb_steep_decline",
                "age_wr_steep_decline",
                "depth_behind_threat",
                "vacated_teammate_share",
                "vacated_alpha_heir",
            )
        )
        career_meta_out = career_index.get((player_id, family)) or {}
        # D-046: rush injury/role fail-closed (committee / age / scheme / thin role).
        if family in {"rushing_yards", "rushing_tds"}:
            all_flags = set(flags) | set(opp_flags)
            from season_opportunity_d044 import RUSH_FILL_BLOCK_FLAGS

            if all_flags & RUSH_FILL_BLOCK_FLAGS:
                season_fill_ok = False
                if "rush_injury_role_fill_block_d046" not in flags:
                    flags.append("rush_injury_role_fill_block_d046")
        if family == "passing_yards":
            # D-034: allow established QBs who changed teams (career sample already gated).
            career_games = float(career_games_map.get(player_id, n_games))
            season_fill_ok = bool(season_fill_ok and role_ok)
            if team_changed and career_games < 32:
                season_fill_ok = False
                flags.append("pass_yards_team_change_thin_career")
            # D-043/D-046: void fills when durability / rebound / age flags remain.
            all_flags = set(flags) | set(opp_flags)
            if all_flags & PASS_YARDS_FILL_BLOCK_FLAGS:
                season_fill_ok = False
                if "pass_yards_avail_fill_block" not in flags:
                    flags.append("pass_yards_avail_fill_block")

        rows.append(
            {
                "player_id": player_id,
                "prop_family": family,
                "market_scope": "season",
                "model_mean": float(projected),
                "per_game_rate": float(rate),
                "raw_per_game_rate": float(raw_rate),
                "league_per_game_rate": float(league),
                "expected_games": float(games),
                "prior_games": float(n_games),
                "prior_season_total": float(row["season_total"]),
                "prior_season": int(prior_season),
                "career_games": float(career_meta_out.get("career_games") or n_games),
                "career_seasons": int(career_meta_out.get("n_seasons") or (1 if n_games > 0 else 0)),
                "career_seasons_list": ",".join(
                    str(s) for s in (career_meta_out.get("seasons") or [])
                ),
                "team": team_now or team_prior,
                "prior_team": team_prior,
                "pos_abb": pos,
                "listed_rank": listed_rank_f,
                "player_name": role.get("player_name") or row.get("display_name"),
                "role_ok": bool(role_ok),
                "role_uncertain": bool(role_uncertain),
                "season_fill_ok": bool(season_fill_ok),
                "role_flags": ",".join(flags) if flags else "",
                "opp_flags": ",".join(opp_flags) if opp_flags else "",
                "prediction_basis": basis,
                "context_mult": float(context_detail.get("context_mult") or 1.0),
                "context_sos_pass": context_detail.get("sos_pass_soft"),
                "context_sos_rush": context_detail.get("sos_rush_soft"),
                "context_qb_rank": context_detail.get("qb_eff_rank"),
                "context_ol_rank": context_detail.get("ol_rank"),
                "sigma_inflate": float(sigma_inflate),
                "player_age": d040_detail.get("age"),
                "draft_round": d040_detail.get("draft_round"),
                "target_share": d040_detail.get("target_share"),
                "air_yards_share": d040_detail.get("air_yards_share"),
                "dome_frac": d040_detail.get("dome_frac"),
                "archetype": d040_detail.get("archetype"),
                "vacated_target_share": d040_detail.get("vacated_target_share"),
                "absorbed_target_share": d040_detail.get("absorbed_target_share"),
                "vacated_share_mult": d040_detail.get("vacated_share_mult"),
                "training_feature": False,
            }
        )
    return pd.DataFrame(rows)


def _grade_roles_from_prior(
    stats_prior: pd.DataFrame,
    outcomes: pd.DataFrame,
    prior_season: int,
) -> pd.DataFrame:
    """Historical role proxy for grading (no look-ahead depth charts).

    Non-QB: assume primary (legacy grade).
    QB: team attempt leader is rank-1; others rank-2.
    """
    if stats_prior.empty:
        return pd.DataFrame(
            columns=["player_id", "team", "pos_abb", "listed_rank", "player_name", "source"]
        )
    roles = pd.DataFrame(
        {
            "player_id": stats_prior["player_id"].astype(str),
            "team": stats_prior["last_team"],
            "pos_abb": stats_prior["position"],
            "listed_rank": 1.0,
            "player_name": stats_prior["display_name"],
            "source": "grade_assumed_primary",
        }
    ).drop_duplicates(subset=["player_id"], keep="first")

    qb = qb_volume_by_player(outcomes, prior_season)
    if not qb:
        return roles
    qb_df = pd.DataFrame(
        [
            {
                "player_id": pid,
                "team": v.get("last_team"),
                "attempts_total": v.get("attempts_total", 0.0),
            }
            for pid, v in qb.items()
        ]
    )
    qb_df = qb_df.dropna(subset=["team"])
    if qb_df.empty:
        return roles
    qb_df = qb_df.sort_values(["team", "attempts_total"], ascending=[True, False])
    leaders = set(qb_df.groupby("team", as_index=False).first()["player_id"].astype(str))
    roles = roles.copy()
    is_qb = roles["pos_abb"].map(_norm_pos).isin({"QB"})
    roles.loc[is_qb & ~roles["player_id"].isin(leaders), "listed_rank"] = 2.0
    roles.loc[is_qb & roles["player_id"].isin(leaders), "listed_rank"] = 1.0
    roles.loc[is_qb, "source"] = "grade_prior_attempt_leader"
    return roles


def fit_season_calibration(
    outcomes: pd.DataFrame,
    *,
    train_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Fit residual scales: project year Y from Y-1, score vs actual Y totals.

    Roles are unknown historically in this fit, so role gates are off and
    expected games use prior starts only (research residual width).
    """
    pairs = train_pairs or [(2022, 2023), (2023, 2024), (2024, 2025)]
    residuals: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    mae: dict[str, float] = {}
    detail_rows: list[dict[str, Any]] = []

    for prior, actual_season in pairs:
        stats_prior = player_season_stats(outcomes, prior)
        stats_actual = player_season_stats(outcomes, actual_season)
        if stats_prior.empty or stats_actual.empty:
            continue
        # Historical roles: treat prior-season attempt leaders as listed QB1 proxies.
        roles = _grade_roles_from_prior(stats_prior, outcomes, prior)
        preds = project_season_from_prior(outcomes, prior_season=prior, roles=roles)
        actual_map = {
            (str(r["player_id"]), str(r["prop_family"])): float(r["season_total"])
            for r in stats_actual.to_dict(orient="records")
        }
        for pred in preds.to_dict(orient="records"):
            key = (str(pred["player_id"]), str(pred["prop_family"]))
            if key not in actual_map:
                continue
            family = str(pred["prop_family"])
            projected = float(pred["model_mean"])
            actual = actual_map[key]
            err = actual - projected
            residuals.setdefault(family, []).append(float(err))
            detail_rows.append(
                {
                    "prior_season": prior,
                    "actual_season": actual_season,
                    "player_id": key[0],
                    "prop_family": family,
                    "projected": projected,
                    "actual": actual,
                    "error": err,
                    "pos_abb": pred.get("pos_abb"),
                    "prior_season_total": pred.get("prior_season_total"),
                    "archetype": pred.get("archetype"),
                }
            )

    family_sigma: dict[str, float] = {}
    family_mae: dict[str, float] = {}
    family_bias: dict[str, float] = {}
    family_n: dict[str, int] = {}
    for family, errs in residuals.items():
        if not errs:
            continue
        series = pd.Series(errs, dtype=float)
        family_n[family] = int(len(series))
        family_mae[family] = float(series.abs().mean())
        family_bias[family] = float(series.mean())
        # robust-ish scale: max(RMSE, MAE*1.25, floor)
        rmse = float((series.pow(2).mean()) ** 0.5)
        family_sigma[family] = float(max(rmse, family_mae[family] * 1.25, 1.0))
        mae[family] = family_mae[family]
        counts[family] = family_n[family]

    # D-040: archetype bias (pos × family × volume tier).
    from season_long_features_d040 import archetype_key, volume_tier  # noqa: F401

    archetype_errs: dict[str, list[float]] = {}
    for row in detail_rows:
        arch = row.get("archetype")
        if not arch:
            arch = archetype_key(
                row.get("pos_abb"),
                str(row["prop_family"]),
                float(row.get("prior_season_total") or 0.0),
            )
        archetype_errs.setdefault(str(arch), []).append(float(row["error"]))
    archetype_bias: dict[str, float] = {}
    archetype_n: dict[str, int] = {}
    for key, errs in archetype_errs.items():
        if len(errs) < 8:
            continue
        archetype_n[key] = int(len(errs))
        archetype_bias[key] = float(pd.Series(errs, dtype=float).mean())

    return {
        "method": "season_proj_v2_residual_fit_d040",
        "train_pairs": [{"prior": a, "actual": b} for a, b in pairs],
        "family_sigma": family_sigma,
        "family_mae": family_mae,
        "family_bias": family_bias,
        "family_n": family_n,
        "archetype_bias": archetype_bias,
        "archetype_n": archetype_n,
        "n_scored_rows": int(sum(family_n.values())),
        "note": (
            "Residuals from season projections (passing_yards / rush-rec v2 + bias) "
            "vs next-season actuals. Archetype bias = pos|family|volume_tier. "
            "No market prices. QB roles proxied by prior-season attempt leaders."
        ),
        "detail_preview": detail_rows[:20],
    }


def calibrated_season_sigma(
    family: str,
    mean: float,
    calibration: dict[str, Any] | None,
    *,
    role_uncertain: bool = False,
    sigma_inflate: float = 1.0,
) -> float:
    sigmas = (calibration or {}).get("family_sigma") or {}
    base = float(sigmas.get(family) or max(abs(float(mean)) * 0.20, 50.0))
    # Inflate uncertainty when role/team/sample is shaky.
    if role_uncertain:
        base *= 1.25
    try:
        inflate = float(sigma_inflate or 1.0)
    except (TypeError, ValueError):
        inflate = 1.0
    base *= max(1.0, inflate)
    floor = abs(float(mean)) * 0.08
    return float(max(base, floor, 1.0))
