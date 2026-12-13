"""Free/public team context for season/game props (D-039).

Prior-season defense ranks, QB efficiency, OL sack-rate proxy, schedule SoS.
Built only from in-lane nflverse week stats + schedules. Prices never features.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from build_passing_yards_outcomes import latest_capture, load_games, load_week_stats

# Cap total multiplicative context adjustment.
MAX_CONTEXT_MULT = 0.08

PASS_OFFENSE_FAMILIES = frozenset(
    {
        "passing_yards",
        "passing_tds",
        "completions",
        "attempts",
        "receiving_yards",
        "receptions",
        "receiving_tds",
    }
)
RUSH_OFFENSE_FAMILIES = frozenset({"rushing_yards", "rushing_tds"})
SKILL_FAMILIES = frozenset({"receiving_yards", "receptions", "receiving_tds"})


def _norm_team(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    aliases = {"LAR": "LA", "RAM": "LA", "ARZ": "ARI", "JAC": "JAX", "WSH": "WAS"}
    return aliases.get(text, text)


def _rank_desc(series: pd.Series) -> pd.Series:
    """Rank 1 = best (highest value)."""
    return series.rank(ascending=False, method="min")


def _rank_asc(series: pd.Series) -> pd.Series:
    """Rank 1 = best (lowest value) — yards allowed / sack rate."""
    return series.rank(ascending=True, method="min")


def build_prior_team_context(stats: pd.DataFrame, *, season: int) -> pd.DataFrame:
    """One row per team from a completed prior REG season."""
    if stats.empty:
        return pd.DataFrame()
    work = stats.copy()
    if "season" in work.columns:
        work = work.loc[pd.to_numeric(work["season"], errors="coerce") == int(season)]
    st = work.get("season_type", work.get("game_type"))
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    if work.empty:
        return pd.DataFrame()

    work["team"] = work["team"].map(_norm_team)
    opp_col = "opponent_team" if "opponent_team" in work.columns else "opponent"
    work["opponent_team"] = work[opp_col].map(_norm_team)
    work = work.loc[work["team"].notna() & work["opponent_team"].notna()].copy()

    for col in (
        "passing_yards",
        "rushing_yards",
        "attempts",
        "sacks_suffered",
        "passing_epa",
        "passing_cpoe",
        "completions",
    ):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")

    pass_allowed = (
        work.groupby("opponent_team", as_index=False)["passing_yards"]
        .sum()
        .rename(columns={"opponent_team": "team", "passing_yards": "pass_yds_allowed"})
    )
    rush_allowed = (
        work.groupby("opponent_team", as_index=False)["rushing_yards"]
        .sum()
        .rename(columns={"opponent_team": "team", "rushing_yards": "rush_yds_allowed"})
    )

    pos = work.get("position", pd.Series(index=work.index, dtype=str))
    qb = work.loc[pos.astype(str).str.upper().eq("QB")].copy()
    if qb.empty and "attempts" in work.columns:
        qb = work.loc[pd.to_numeric(work["attempts"], errors="coerce").fillna(0) > 0].copy()

    if not qb.empty:
        ol = qb.groupby("team", as_index=False).agg(
            pass_attempts=("attempts", "sum"),
            sacks_suffered=("sacks_suffered", "sum"),
            passing_epa=("passing_epa", "sum"),
            completions=("completions", "sum"),
        )
        ol["sack_rate_allowed"] = ol["sacks_suffered"] / ol["pass_attempts"].clip(lower=1.0)
        ol["pass_epa_per_att"] = ol["passing_epa"] / ol["pass_attempts"].clip(lower=1.0)
    else:
        ol = pd.DataFrame(
            columns=[
                "team",
                "pass_attempts",
                "sacks_suffered",
                "sack_rate_allowed",
                "pass_epa_per_att",
            ]
        )

    qb_eff_rows: list[dict[str, Any]] = []
    if not qb.empty and "player_id" in qb.columns:
        by_qb = qb.groupby(["team", "player_id"], as_index=False).agg(
            attempts=("attempts", "sum"),
            passing_epa=("passing_epa", "sum"),
            passing_cpoe=("passing_cpoe", "mean"),
        )
        for team, chunk in by_qb.groupby("team"):
            thick = chunk.loc[chunk["attempts"] >= 50].copy()
            if thick.empty:
                thick = chunk
            leader = thick.sort_values("attempts", ascending=False).iloc[0]
            att = float(leader["attempts"] or 0.0)
            cpoe = leader["passing_cpoe"]
            qb_eff_rows.append(
                {
                    "team": team,
                    "qb_player_id": str(leader["player_id"]),
                    "qb_attempts": att,
                    "qb_epa_per_att": float(leader["passing_epa"] or 0.0) / max(att, 1.0),
                    "qb_cpoe": float(cpoe) if pd.notna(cpoe) else None,
                }
            )
    qb_eff = pd.DataFrame(qb_eff_rows)

    team_ids = set(pass_allowed["team"]) | set(rush_allowed["team"]) | set(ol["team"])
    out = pd.DataFrame({"team": sorted(team_ids)})
    out = out.merge(pass_allowed, on="team", how="left")
    out = out.merge(rush_allowed, on="team", how="left")
    if not ol.empty:
        out = out.merge(
            ol[["team", "pass_attempts", "sacks_suffered", "sack_rate_allowed", "pass_epa_per_att"]],
            on="team",
            how="left",
        )
    if not qb_eff.empty:
        out = out.merge(qb_eff, on="team", how="left")

    out["pass_def_rank"] = _rank_asc(out["pass_yds_allowed"].fillna(out["pass_yds_allowed"].median()))
    out["rush_def_rank"] = _rank_asc(out["rush_yds_allowed"].fillna(out["rush_yds_allowed"].median()))
    out["ol_rank"] = _rank_asc(out["sack_rate_allowed"].fillna(out["sack_rate_allowed"].median()))
    out["qb_eff_rank"] = _rank_desc(out["qb_epa_per_att"].fillna(out["qb_epa_per_att"].median()))
    out["context_season"] = int(season)
    n = max(float(len(out)), 1.0)
    mid = (n + 1) / 2.0
    scale = max((n - 1) / 2.0, 1.0)
    # positive = friendlier for offense
    out["pass_def_soft"] = (out["pass_def_rank"] - mid) / scale
    out["rush_def_soft"] = (out["rush_def_rank"] - mid) / scale
    out["ol_good"] = (mid - out["ol_rank"]) / scale
    out["qb_good"] = (mid - out["qb_eff_rank"]) / scale
    return out


def build_season_sos(
    games: pd.DataFrame,
    team_context: pd.DataFrame,
    *,
    schedule_season: int,
) -> pd.DataFrame:
    """Average opponent prior-season defense softness for each team schedule.

    `games` may be raw (home_team/away_team) or load_games long form (team/opponent).
    """
    if games.empty or team_context.empty:
        return pd.DataFrame()
    g = games.copy()
    g = g.loc[pd.to_numeric(g["season"], errors="coerce") == int(schedule_season)]
    if "season_type" in g.columns:
        g = g.loc[g["season_type"].astype(str).str.upper().eq("REG")]
    elif "game_type" in g.columns:
        g = g.loc[g["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})]

    if "team" in g.columns and "opponent" in g.columns:
        long = g[["team", "opponent"]].copy()
    elif "home_team" in g.columns and "away_team" in g.columns:
        home = g.rename(columns={"home_team": "team", "away_team": "opponent"})
        away = g.rename(columns={"away_team": "team", "home_team": "opponent"})
        long = pd.concat([home[["team", "opponent"]], away[["team", "opponent"]]], ignore_index=True)
    else:
        return pd.DataFrame()
    if long.empty:
        return pd.DataFrame()

    ctx = team_context.set_index("team")
    long["team"] = long["team"].map(_norm_team)
    long["opponent"] = long["opponent"].map(_norm_team)
    long = long.loc[long["team"].notna() & long["opponent"].notna()]

    rows: list[dict[str, Any]] = []
    for team, chunk in long.groupby("team"):
        soft_pass: list[float] = []
        soft_rush: list[float] = []
        for opp in chunk["opponent"]:
            if opp not in ctx.index:
                continue
            soft_pass.append(float(ctx.at[opp, "pass_def_soft"]))
            soft_rush.append(float(ctx.at[opp, "rush_def_soft"]))
        if not soft_pass:
            continue
        rows.append(
            {
                "team": team,
                "schedule_season": int(schedule_season),
                "n_opponents": int(len(soft_pass)),
                "sos_pass_soft": float(sum(soft_pass) / len(soft_pass)),
                "sos_rush_soft": float(sum(soft_rush) / len(soft_rush)),
            }
        )
    return pd.DataFrame(rows)


def next_opponent_map(
    games: pd.DataFrame,
    *,
    schedule_season: int,
    week: int | None = None,
    as_of: pd.Timestamp | None = None,
) -> dict[str, str]:
    """Map team -> upcoming REG opponent for the active slate.

    Prefers ``week`` when set; else the earliest kickoff still ahead of ``as_of``
    (default: now UTC). Falls back to season-earliest only if nothing remains.
    """
    if games.empty:
        return {}
    g = games.copy()
    g = g.loc[pd.to_numeric(g["season"], errors="coerce") == int(schedule_season)]
    if "season_type" in g.columns:
        g = g.loc[g["season_type"].astype(str).str.upper().eq("REG")]
    elif "game_type" in g.columns:
        g = g.loc[g["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})]
    if g.empty:
        return {}

    if week is not None and "week" in g.columns:
        hit = g.loc[pd.to_numeric(g["week"], errors="coerce") == int(week)].copy()
        if not hit.empty:
            g = hit

    now = as_of if as_of is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")

    kick_col = None
    for cand in ("kickoff_utc", "gameday"):
        if cand in g.columns:
            kick_col = cand
            break
    if kick_col == "kickoff_utc":
        kicks = pd.to_datetime(g["kickoff_utc"], utc=True, errors="coerce")
        future = g.loc[kicks.isna() | (kicks >= now - pd.Timedelta(hours=6))].copy()
        if not future.empty:
            g = future
    elif kick_col == "gameday" and week is None:
        days = pd.to_datetime(g["gameday"], errors="coerce")
        today = now.tz_convert("America/New_York").normalize().tz_localize(None)
        future = g.loc[days.isna() | (days >= today - pd.Timedelta(days=1))].copy()
        if not future.empty:
            g = future

    def _emit_long(frame: pd.DataFrame) -> dict[str, str]:
        sort_cols = [c for c in ("week", "kickoff_utc", "gameday") if c in frame.columns]
        work = frame.sort_values(sort_cols) if sort_cols else frame
        out: dict[str, str] = {}
        for _, row in work.iterrows():
            team = _norm_team(row.get("team"))
            opp = _norm_team(row.get("opponent"))
            if team and team not in out and opp:
                out[team] = str(opp)
        return out

    if "team" in g.columns and "opponent" in g.columns:
        return _emit_long(g)

    sort_cols = [c for c in ("week", "kickoff_utc", "gameday") if c in g.columns]
    if sort_cols:
        g = g.sort_values(sort_cols)
    out: dict[str, str] = {}
    for _, row in g.iterrows():
        home = _norm_team(row.get("home_team"))
        away = _norm_team(row.get("away_team"))
        if home and home not in out and away:
            out[home] = str(away)
        if away and away not in out and home:
            out[away] = str(home)
    return out


def context_adjustment(
    *,
    family: str,
    team: str | None,
    team_ctx: dict[str, Any] | None,
    sos: dict[str, Any] | None,
    opp_ctx: dict[str, Any] | None = None,
    scope: str = "season",
) -> tuple[float, list[str], dict[str, Any]]:
    """Return (multiplier, flags, detail) clipped to ±MAX_CONTEXT_MULT."""
    flags: list[str] = []
    detail: dict[str, Any] = {"scope": scope}
    adj = 0.0

    if scope == "season" and sos:
        if family in PASS_OFFENSE_FAMILIES:
            soft = float(sos.get("sos_pass_soft") or 0.0)
            adj += 0.05 * soft
            detail["sos_pass_soft"] = soft
            if soft >= 0.25:
                flags.append("sos_pass_soft")
            elif soft <= -0.25:
                flags.append("sos_pass_tough")
        if family in RUSH_OFFENSE_FAMILIES:
            soft = float(sos.get("sos_rush_soft") or 0.0)
            adj += 0.05 * soft
            detail["sos_rush_soft"] = soft
            if soft >= 0.25:
                flags.append("sos_rush_soft")
            elif soft <= -0.25:
                flags.append("sos_rush_tough")

    if scope == "game" and opp_ctx:
        if family in PASS_OFFENSE_FAMILIES:
            soft = float(opp_ctx.get("pass_def_soft") or 0.0)
            adj += 0.06 * soft
            detail["opp_pass_def_soft"] = soft
            detail["opp_pass_def_rank"] = opp_ctx.get("pass_def_rank")
            if soft >= 0.2:
                flags.append("opp_pass_def_soft")
            elif soft <= -0.2:
                flags.append("opp_pass_def_tough")
        if family in RUSH_OFFENSE_FAMILIES:
            soft = float(opp_ctx.get("rush_def_soft") or 0.0)
            adj += 0.06 * soft
            detail["opp_rush_def_soft"] = soft
            detail["opp_rush_def_rank"] = opp_ctx.get("rush_def_rank")
            if soft >= 0.2:
                flags.append("opp_rush_def_soft")
            elif soft <= -0.2:
                flags.append("opp_rush_def_tough")

    if team_ctx:
        if family in SKILL_FAMILIES or family in {
            "passing_yards",
            "passing_tds",
            "attempts",
            "completions",
        }:
            qb = float(team_ctx.get("qb_good") or 0.0)
            weight = 0.04 if family in SKILL_FAMILIES else 0.03
            adj += weight * qb
            detail["qb_good"] = qb
            detail["qb_eff_rank"] = team_ctx.get("qb_eff_rank")
            detail["qb_epa_per_att"] = team_ctx.get("qb_epa_per_att")
            if qb >= 0.25:
                flags.append("qb_eff_strong")
            elif qb <= -0.25:
                flags.append("qb_eff_weak")
        if family in {"passing_yards", "passing_tds", "attempts", "completions"}:
            ol = float(team_ctx.get("ol_good") or 0.0)
            adj += 0.04 * ol
            detail["ol_good"] = ol
            detail["ol_rank"] = team_ctx.get("ol_rank")
            detail["sack_rate_allowed"] = team_ctx.get("sack_rate_allowed")
            if ol >= 0.25:
                flags.append("ol_proxy_strong")
            elif ol <= -0.25:
                flags.append("ol_proxy_weak")

    adj = max(-MAX_CONTEXT_MULT, min(MAX_CONTEXT_MULT, adj))
    mult = 1.0 + adj
    detail["context_mult"] = mult
    detail["team"] = team
    if abs(adj) >= 0.01:
        flags.append("team_context_d039")
    return float(mult), flags, detail


def load_nflverse_week_stats(root: Path, seasons: list[int]) -> pd.DataFrame:
    capture = latest_capture(root)
    paths = [
        capture / "stats_player" / f"stats_player_week_{season}.parquet"
        for season in seasons
        if (capture / "stats_player" / f"stats_player_week_{season}.parquet").is_file()
    ]
    if not paths:
        return pd.DataFrame()
    return load_week_stats(paths)


def load_nflverse_games(root: Path) -> pd.DataFrame:
    capture = latest_capture(root)
    path = capture / "schedules" / "games.csv"
    if not path.is_file():
        return pd.DataFrame()
    return load_games(path, season_types=("REG",))


def build_context_bundle(
    root: Path,
    *,
    prior_season: int,
    schedule_season: int | None = None,
    week: int | None = None,
    as_of: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Build team context + SoS maps for projection wiring."""
    schedule_season = int(schedule_season or (prior_season + 1))
    stats = load_nflverse_week_stats(root, [prior_season])
    games = load_nflverse_games(root)
    team_ctx = build_prior_team_context(stats, season=prior_season)
    sos = build_season_sos(games, team_ctx, schedule_season=schedule_season)
    next_opp = next_opponent_map(
        games, schedule_season=schedule_season, week=week, as_of=as_of
    )

    team_map = (
        {str(r["team"]): {k: r[k] for k in r.index if k != "team"} for _, r in team_ctx.iterrows()}
        if not team_ctx.empty
        else {}
    )
    sos_map = (
        {str(r["team"]): {k: r[k] for k in r.index if k != "team"} for _, r in sos.iterrows()}
        if not sos.empty
        else {}
    )

    return {
        "prior_season": int(prior_season),
        "schedule_season": int(schedule_season),
        "week": None if week is None else int(week),
        "team_context": team_map,
        "season_sos": sos_map,
        "next_opponent": next_opp,
        "n_teams": int(len(team_map)),
        "training_feature_prices": False,
        "note": (
            "D-039 free nflverse proxies: prior-season pass/rush defense ranks, "
            "QB EPA/att, OL sack-rate allowed, schedule SoS. Not PFF grades. "
            "Game next_opponent is current/upcoming slate (D-055)."
        ),
    }


def apply_bundle_to_projection(
    projected: float,
    *,
    family: str,
    team: str | None,
    bundle: dict[str, Any],
    scope: str = "season",
    opponent: str | None = None,
) -> tuple[float, list[str], dict[str, Any]]:
    team_n = _norm_team(team)
    team_ctx = (bundle.get("team_context") or {}).get(str(team_n)) if team_n else None
    sos = (bundle.get("season_sos") or {}).get(str(team_n)) if team_n else None
    opp_ctx = None
    if scope == "game" and team_n:
        # Prefer caller-supplied matchup (week schedule) over stale Week-1 map.
        opp = _norm_team(opponent) or (bundle.get("next_opponent") or {}).get(str(team_n))
        if opp:
            opp_ctx = (bundle.get("team_context") or {}).get(str(opp))
            if opp_ctx is not None:
                opp_ctx = {**opp_ctx, "opponent": opp}
    mult, flags, detail = context_adjustment(
        family=family,
        team=team_n,
        team_ctx=team_ctx,
        sos=sos,
        opp_ctx=opp_ctx,
        scope=scope,
    )
    if scope == "game" and opp_ctx and opp_ctx.get("opponent"):
        detail["next_opponent"] = opp_ctx.get("opponent")
    return float(max(0.0, projected * mult)), flags, detail


def write_context_report(root: Path, bundle: dict[str, Any]) -> Path:
    from common import write_json
    from lane06_paths import assert_lane06_write_allowed

    path = root / "reports" / "team-context-latest.json"
    assert_lane06_write_allowed(path, root=root)
    payload = json.loads(json.dumps(bundle, default=str))
    write_json(path, payload)
    return path
