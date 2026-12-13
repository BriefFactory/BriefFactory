"""Season-long quality upgrades (D-040).

Age/decline, injury games distribution, HC scheme proxy, target/air-yard share,
dome/weather schedule mix, depth-behind risk, archetype bias helpers.
Free nflverse + OurLads only. Paid PFF grades stay out (D-004). Prices never features.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from build_passing_yards_outcomes import latest_capture

# Age cutoffs (as-of Sept 1 of the season being projected).
RB_DECLINE_AGE = 30
RB_STEEP_AGE = 32
WR_DECLINE_AGE = 32
WR_STEEP_AGE = 34
QB_DECLINE_AGE = 37
TE_DECLINE_AGE = 33

# Injury / availability
CHRONIC_MISS_GAMES = 4  # missed vs 17
CHRONIC_AVG_GAMES = 10.0
INJURY_GAMES_MULT = 0.90
CHRONIC_FILL_BLOCK_AVG = 9.0

# Share blend weights (D-043: lighter blend until opportunity decomposition lands)
TARGET_SHARE_BLEND = 0.20
AIR_YARDS_BLEND = 0.10

# Dome / outdoor mix — disabled for mean (D-043 E3); kept for flags only.
DOME_PASS_BOOST = 0.04
OUTDOOR_PASS_HAIRCUT = 0.02

# Depth behind listed primary (slot-aligned)
RANK2_VOLUME_HAIRCUT = 0.94
RANK2_RUSH_SHARE_THREAT = 0.25

# Scheme (HC change is free proxy; OC not in nflverse schedules)
# D-043: HC change is uncertainty only — no directional mean haircut.
HC_CHANGE_PASS_MULT = 1.00
HC_CHANGE_RUSH_MULT = 1.00
HC_CHANGE_SIGMA_INFLATE = 1.05

# Vacated teammate share (e.g. AJ Brown leaves → DeVonta inherits targets).
VACATED_MIN_TARGET_SHARE = 0.15
VACATED_MIN_REC_YARDS = 600.0
# Unconfirmed disappearances (not on any chart) only count at this yard floor.
VACATED_UNCONFIRMED_MIN_YARDS = 900.0
VACATED_ABSORB_FRAC = 0.50  # rest leaks to TE/RB/scheme/new arrivals
VACATED_MAX_MULT = 1.18
VACATED_TE_WEIGHT = 0.40  # TE departure is not full WR vacancy
VACATED_TS_CAP = 0.32  # max vacated share credited per team before absorb
# Incoming competition haircut when a high-volume WR joins your team.
ARRIVAL_MIN_REC_YARDS = 600.0
ARRIVAL_HAIRCUT_FRAC = 0.45  # fraction of arrival target share that compresses incumbents
ARRIVAL_MIN_MULT = 0.82

# D-043: disable stacked mean levers pending ablation.
ENABLE_DOME_MEAN_ADJ = False
ENABLE_ARCHETYPE_MEAN_BIAS = False
ENABLE_BLANKET_RANK2_HAIRCUT = False

PASS_OFFENSE = frozenset(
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
RUSH_OFFENSE = frozenset({"rushing_yards", "rushing_tds"})
REC_FAMILIES = frozenset({"receiving_yards", "receptions", "receiving_tds"})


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
    aliases = {"PK": "K", "HB": "RB", "FB": "RB"}
    return aliases.get(text, text)


def load_players_table(root: Path) -> pd.DataFrame:
    capture = latest_capture(root)
    path = capture / "players" / "players.parquet"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_parquet(path)


def player_age_map(
    players: pd.DataFrame,
    *,
    as_of: date,
) -> dict[str, dict[str, Any]]:
    """gsis_id -> {age, draft_round, draft_pick}."""
    if players.empty or "gsis_id" not in players.columns:
        return {}
    work = players.copy()
    work["gsis_id"] = work["gsis_id"].astype(str)
    out: dict[str, dict[str, Any]] = {}
    for row in work.to_dict(orient="records"):
        pid = str(row.get("gsis_id") or "")
        if not pid or pid == "nan":
            continue
        age = None
        bd = row.get("birth_date")
        if bd is not None and not (isinstance(bd, float) and pd.isna(bd)):
            try:
                if hasattr(bd, "date"):
                    bdate = bd.date() if not isinstance(bd, date) else bd
                else:
                    bdate = date.fromisoformat(str(bd)[:10])
                age = (as_of - bdate).days / 365.25
            except (TypeError, ValueError):
                age = None
        dr = row.get("draft_round")
        try:
            draft_round = int(dr) if dr is not None and not pd.isna(dr) else None
        except (TypeError, ValueError):
            draft_round = None
        dp = row.get("draft_pick")
        try:
            draft_pick = int(dp) if dp is not None and not pd.isna(dp) else None
        except (TypeError, ValueError):
            draft_pick = None
        out[pid] = {
            "age": float(age) if age is not None else None,
            "draft_round": draft_round,
            "draft_pick": draft_pick,
        }
    return out


def age_adjustment(
    *,
    family: str,
    pos: str | None,
    age: float | None,
) -> tuple[float, list[str]]:
    """Return (multiplier, flags) for age/decline curves."""
    if age is None or age != age:
        return 1.0, []
    flags: list[str] = []
    pos_n = _norm_pos(pos)
    mult = 1.0
    if family in RUSH_OFFENSE and pos_n == "RB":
        if age >= RB_STEEP_AGE:
            mult *= 0.85
            flags.append("age_rb_steep_decline")
        elif age >= RB_DECLINE_AGE:
            mult *= 0.92
            flags.append("age_rb_decline")
    elif family in REC_FAMILIES:
        if pos_n == "WR":
            if age >= WR_STEEP_AGE:
                mult *= 0.88
                flags.append("age_wr_steep_decline")
            elif age >= WR_DECLINE_AGE:
                mult *= 0.94
                flags.append("age_wr_decline")
        elif pos_n == "TE" and age >= TE_DECLINE_AGE:
            mult *= 0.94
            flags.append("age_te_decline")
        elif pos_n == "RB" and age >= RB_DECLINE_AGE:
            mult *= 0.93
            flags.append("age_rb_rec_decline")
    elif family in {"passing_yards", "passing_tds", "completions", "attempts"} and pos_n == "QB":
        if age >= QB_DECLINE_AGE:
            mult *= 0.95
            flags.append("age_qb_decline")
    # Mild breakout persistence: young players with age already handled elsewhere.
    if age is not None and 22 <= age <= 25 and family in REC_FAMILIES | RUSH_OFFENSE:
        flags.append("age_breakout_window")
        # tiny lift only when not already declining
        if mult >= 0.99:
            mult *= 1.02
    return float(mult), flags


def injury_games_adjustment(
    *,
    prior_games: float,
    prior2_games: float,
    career_games: float,
    career_seasons: int,
    expected_games: float,
) -> tuple[float, float, list[str], bool]:
    """Adjust expected games + extra sigma fraction; optionally block fills.

    Returns (games, sigma_inflate, flags, season_fill_ok_extra).
    sigma_inflate is a multiplier (>=1) applied to model sigma later.
    """
    flags: list[str] = []
    games = float(expected_games)
    sigma_inflate = 1.0
    fill_ok = True
    missed_prior = max(0.0, 17.0 - float(prior_games))
    avg_games = (
        float(career_games) / max(float(career_seasons), 1.0)
        if career_seasons > 0
        else float(prior_games)
    )

    if missed_prior >= CHRONIC_MISS_GAMES and float(prior2_games) < 12:
        games *= INJURY_GAMES_MULT
        sigma_inflate *= 1.15
        flags.append("injury_durability_haircut")
    elif missed_prior >= CHRONIC_MISS_GAMES and float(prior2_games) >= 12:
        # rebound path already sticky; still inflate sigma a bit
        sigma_inflate *= 1.08
        flags.append("injury_rebound_sigma")

    if career_seasons >= 2 and avg_games < CHRONIC_AVG_GAMES:
        games = min(games, max(avg_games + 2.0, 8.0))
        sigma_inflate *= 1.12
        flags.append("chronic_miss_games_dist")
        if avg_games < CHRONIC_FILL_BLOCK_AVG:
            fill_ok = False
            flags.append("chronic_injury_fill_block")

    # Store distribution width via sigma; mean stays sticky games.
    games = float(max(1.0, min(games, 17.0)))
    return games, float(sigma_inflate), flags, fill_ok


def build_team_coach_map(games: pd.DataFrame, *, season: int) -> dict[str, str]:
    """Most-recent HC for each team in a season (nflverse home_coach/away_coach)."""
    if games.empty:
        return {}
    g = games.copy()
    g = g.loc[pd.to_numeric(g["season"], errors="coerce") == int(season)]
    if "game_type" in g.columns:
        g = g.loc[g["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})]
    elif "season_type" in g.columns:
        g = g.loc[g["season_type"].astype(str).str.upper().eq("REG")]
    if g.empty:
        return {}
    sort_cols = [c for c in ("week", "gameday") if c in g.columns]
    if sort_cols:
        g = g.sort_values(sort_cols)
    last: dict[str, str] = {}
    for _, row in g.iterrows():
        home = _norm_team(row.get("home_team"))
        away = _norm_team(row.get("away_team"))
        hc = row.get("home_coach")
        ac = row.get("away_coach")
        if home and hc is not None and not (isinstance(hc, float) and pd.isna(hc)):
            last[home] = str(hc).strip()
        if away and ac is not None and not (isinstance(ac, float) and pd.isna(ac)):
            last[away] = str(ac).strip()
    return last


def coach_change_teams(prior_coaches: dict[str, str], next_coaches: dict[str, str]) -> set[str]:
    changed: set[str] = set()
    for team, coach in next_coaches.items():
        prev = prior_coaches.get(team)
        if prev and coach and prev != coach:
            changed.add(team)
    return changed


def scheme_adjustment(
    *,
    family: str,
    team: str | None,
    coach_changed: set[str],
) -> tuple[float, list[str], float]:
    """Return (mean_mult, flags, sigma_inflate). D-043: no directional mean."""
    team_n = _norm_team(team)
    if not team_n or team_n not in coach_changed:
        return 1.0, [], 1.0
    flags = ["hc_scheme_change", "scheme_change_uncertain"]
    return 1.0, flags, float(HC_CHANGE_SIGMA_INFLATE)


def build_share_index(week_stats: pd.DataFrame, *, season: int) -> dict[str, dict[str, float]]:
    """player_id -> {target_share, air_yards_share, targets, carries} — D-043 denominator-weighted."""
    if week_stats.empty:
        return {}
    work = week_stats.copy()
    if "season" in work.columns:
        work = work.loc[pd.to_numeric(work["season"], errors="coerce") == int(season)]
    st = work.get("season_type", work.get("game_type"))
    if st is not None:
        work = work.loc[st.astype(str).str.upper().isin({"REG", "REGULAR"})]
    if work.empty or "player_id" not in work.columns:
        return {}
    for col in ("target_share", "air_yards_share", "targets", "carries", "rushing_yards", "receiving_air_yards", "receptions", "rushing_tds", "receiving_tds"):
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
    work["team"] = work["team"].map(_norm_team) if "team" in work.columns else None
    work["player_id"] = work["player_id"].astype(str)

    # Season target share = sum(player targets) / sum(team targets) over REG weeks.
    team_tgt = (
        work.groupby("team", dropna=True)["targets"].sum()
        if "targets" in work.columns
        else pd.Series(dtype=float)
    )
    team_air = (
        work.groupby("team", dropna=True)["receiving_air_yards"].sum()
        if "receiving_air_yards" in work.columns
        else pd.Series(dtype=float)
    )
    team_carries = (
        work.groupby("team", dropna=True)["carries"].sum()
        if "carries" in work.columns
        else pd.Series(dtype=float)
    )

    rows: dict[str, dict[str, float]] = {}
    for pid, chunk in work.groupby("player_id"):
        tgt = float(chunk["targets"].sum()) if "targets" in chunk.columns else 0.0
        carries = float(chunk["carries"].sum()) if "carries" in chunk.columns else 0.0
        air = float(chunk["receiving_air_yards"].sum()) if "receiving_air_yards" in chunk.columns else 0.0
        recs = float(chunk["receptions"].sum()) if "receptions" in chunk.columns else 0.0
        rush_yds = float(chunk["rushing_yards"].sum()) if "rushing_yards" in chunk.columns else 0.0
        team = _norm_team(chunk["team"].dropna().iloc[-1]) if "team" in chunk.columns and chunk["team"].notna().any() else None
        t_tot = float(team_tgt.get(team, 0.0)) if team is not None else 0.0
        a_tot = float(team_air.get(team, 0.0)) if team is not None else 0.0
        c_tot = float(team_carries.get(team, 0.0)) if team is not None else 0.0
        # Fallback to week-mean shares if team totals missing.
        ts_fallback = float(chunk["target_share"].mean()) if "target_share" in chunk.columns else 0.0
        ays_fallback = float(chunk["air_yards_share"].mean()) if "air_yards_share" in chunk.columns else 0.0
        rows[str(pid)] = {
            "target_share": float(tgt / t_tot) if t_tot > 0 else (ts_fallback if pd.notna(ts_fallback) else 0.0),
            "air_yards_share": float(air / a_tot) if a_tot > 0 else (ays_fallback if pd.notna(ays_fallback) else 0.0),
            "targets": tgt,
            "receptions": recs,
            "carries": carries,
            "rushing_yards": rush_yds,
            "carry_share": float(carries / c_tot) if c_tot > 0 else 0.0,
            "n_games": float(chunk["week"].nunique()) if "week" in chunk.columns else float(len(chunk)),
        }
    return rows


def share_blend_projection(
    *,
    family: str,
    base_projected: float,
    expected_games: float,
    share_row: dict[str, float] | None,
    league_rec_pg: float = 4.5,
    league_ypr: float = 11.5,
) -> tuple[float, list[str]]:
    """Blend sticky rate projection with target/air-yard share stability."""
    if not share_row or family not in REC_FAMILIES:
        return float(base_projected), []
    flags: list[str] = []
    ts = float(share_row.get("target_share") or 0.0)
    ays = float(share_row.get("air_yards_share") or 0.0)
    if ts <= 0.02:
        return float(base_projected), []
    # Team targets proxy ~ league WR1 share * games → rough receptions from share.
    # Use share * typical team targets/game (~32) * catch rate ~0.62
    team_tgt_pg = 32.0
    catch_rate = 0.62
    rec_from_share = ts * team_tgt_pg * catch_rate * float(expected_games)
    if family == "receptions":
        blended = (1.0 - TARGET_SHARE_BLEND) * base_projected + TARGET_SHARE_BLEND * rec_from_share
        flags.append("target_share_blend")
        return float(max(0.0, blended)), flags
    if family == "receiving_yards":
        yds_from_share = rec_from_share * league_ypr
        if ays >= 0.05:
            # air-yards heavy receivers: slight extra weight
            yds_from_share *= 1.0 + AIR_YARDS_BLEND * min(ays, 0.35)
            flags.append("air_yards_share_tilt")
        blended = (1.0 - TARGET_SHARE_BLEND) * base_projected + TARGET_SHARE_BLEND * yds_from_share
        flags.append("target_share_blend")
        return float(max(0.0, blended)), flags
    if family == "receiving_tds":
        # soft: scale TDs with target share vs typical 0.18 WR1
        scale = min(1.25, max(0.75, ts / 0.18))
        blended = 0.80 * base_projected + 0.20 * (base_projected * scale)
        flags.append("target_share_blend")
        return float(max(0.0, blended)), flags
    return float(base_projected), flags


def build_team_roof_mix(games: pd.DataFrame, *, schedule_season: int) -> dict[str, dict[str, float]]:
    """team -> {dome_frac, outdoor_frac, n} for REG schedule."""
    if games.empty:
        return {}
    g = games.copy()
    g = g.loc[pd.to_numeric(g["season"], errors="coerce") == int(schedule_season)]
    if "game_type" in g.columns:
        g = g.loc[g["game_type"].astype(str).str.upper().isin({"REG", "REGULAR"})]
    elif "season_type" in g.columns:
        g = g.loc[g["season_type"].astype(str).str.upper().eq("REG")]
    if g.empty or "roof" not in g.columns:
        return {}
    rows: list[dict[str, Any]] = []
    for _, row in g.iterrows():
        roof = str(row.get("roof") or "").strip().lower()
        is_dome = roof in {"dome", "closed"}
        is_out = roof in {"outdoors", "open"}
        for side in ("home_team", "away_team"):
            team = _norm_team(row.get(side))
            if team:
                rows.append({"team": team, "dome": 1.0 if is_dome else 0.0, "outdoor": 1.0 if is_out else 0.0})
    if not rows:
        return {}
    frame = pd.DataFrame(rows)
    out: dict[str, dict[str, float]] = {}
    for team, chunk in frame.groupby("team"):
        n = float(len(chunk))
        out[str(team)] = {
            "dome_frac": float(chunk["dome"].mean()),
            "outdoor_frac": float(chunk["outdoor"].mean()),
            "n": n,
        }
    return out


def weather_dome_adjustment(
    *,
    family: str,
    team: str | None,
    roof_mix: dict[str, dict[str, float]],
) -> tuple[float, list[str]]:
    team_n = _norm_team(team)
    if not team_n or team_n not in roof_mix:
        return 1.0, []
    mix = roof_mix[team_n]
    dome = float(mix.get("dome_frac") or 0.0)
    outdoor = float(mix.get("outdoor_frac") or 0.0)
    flags: list[str] = []
    if family in PASS_OFFENSE:
        if dome >= 0.40:
            flags.append("dome_heavy_schedule")
        if outdoor >= 0.85:
            flags.append("outdoor_heavy_schedule")
    # D-043 E3: no mean adjustment until ablation justifies it.
    if not ENABLE_DOME_MEAN_ADJ:
        return 1.0, flags
    adj = 0.0
    if family in PASS_OFFENSE:
        adj += DOME_PASS_BOOST * (dome - 0.25)
        adj -= OUTDOOR_PASS_HAIRCUT * max(0.0, outdoor - 0.70)
    adj = max(-0.04, min(0.04, adj))
    return float(1.0 + adj), flags


def _norm_player_name(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).lower()
    for ch in [".", ",", "'", '"']:
        text = text.replace(ch, " ")
    for suffix in (" jr", " sr", " ii", " iii", " iv"):
        text = text.replace(suffix, " ")
    return " ".join(text.split())


def _name_match_keys(value: object) -> set[str]:
    n = _norm_player_name(value)
    if not n:
        return set()
    tokens = sorted(n.split())
    keys = {n, " ".join(tokens)}
    if len(tokens) >= 2:
        keys.add(f"{tokens[-1]} {tokens[0]}")  # last first
    return keys


def build_ourlads_roster_maps(
    ourlads: pd.DataFrame,
) -> tuple[dict[str, str], dict[str, set[str]], dict[str, str]]:
    """Return (player_id→team for JOINED), (team→normalized name keys), (pid→team any id).

    Name map catches AMBIGUOUS/MISSING rows still listed on a team (MHJ, Gadsden).
    """
    id_team: dict[str, str] = {}
    any_id_team: dict[str, str] = {}
    team_names: dict[str, set[str]] = {}
    if ourlads is None or ourlads.empty:
        return id_team, team_names, any_id_team
    for row in ourlads.to_dict(orient="records"):
        team = _norm_team(row.get("team"))
        if not team:
            continue
        keys: set[str] = set()
        for field in ("player_name", "identity_display_name", "display_name_raw"):
            keys |= _name_match_keys(row.get(field))
        team_names.setdefault(team, set()).update(keys)
        pid = row.get("player_id")
        if pid is None or (isinstance(pid, float) and pd.isna(pid)):
            continue
        pid_s = str(pid)
        any_id_team[pid_s] = team
        status = str(row.get("identity_status") or "")
        if status == "JOINED" or status == "":
            id_team[pid_s] = team
    return id_team, team_names, any_id_team


def build_vacated_pass_catcher_index(
    *,
    prior_rec_stats: pd.DataFrame,
    share_index: dict[str, dict[str, float]],
    current_team_by_player: dict[str, str],
    ourlads: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """Map remaining player_id -> vacated/arrival-adjusted share inheritance.

    D-042: only count confirmed departures (JOINED elsewhere) or high-yard
    disappearances; keep AMBIGUOUS same-team listings as still here; net out
    incoming high-volume arrivals on the destination team.
    """
    if prior_rec_stats is None or prior_rec_stats.empty:
        return {}
    work = prior_rec_stats.copy()
    if "prop_family" in work.columns:
        work = work.loc[work["prop_family"].astype(str) == "receiving_yards"]
    if work.empty:
        return {}
    work["player_id"] = work["player_id"].astype(str)
    work["last_team"] = work["last_team"].map(_norm_team)
    work["position"] = work.get("position").map(_norm_pos) if "position" in work.columns else None
    work = work.loc[work["last_team"].notna()]

    id_team, team_names, any_id_team = build_ourlads_roster_maps(
        ourlads if ourlads is not None else pd.DataFrame()
    )
    # Prefer explicit JOINED map; fall back to caller map.
    cur = {**{str(k): _norm_team(v) for k, v in (current_team_by_player or {}).items()}, **id_team}
    cur = {k: v for k, v in cur.items() if v}

    name_by_pid = {
        str(r["player_id"]): r.get("display_name")
        for r in work.to_dict(orient="records")
    }

    departed: list[dict[str, Any]] = []
    arrivals_by_team: dict[str, list[dict[str, Any]]] = {}
    remaining_by_team: dict[str, list[dict[str, Any]]] = {}

    for row in work.to_dict(orient="records"):
        pid = str(row["player_id"])
        team = str(row["last_team"])
        pos = _norm_pos(row.get("position"))
        ts = float((share_index.get(pid) or {}).get("target_share") or 0.0)
        yards = float(row.get("season_total") or 0.0)
        now_team = cur.get(pid) or any_id_team.get(pid)
        name_keys = _name_match_keys(name_by_pid.get(pid))
        chart_keys = team_names.get(team) or set()
        on_prior_chart = bool(name_keys & chart_keys)
        confirmed_elsewhere = bool(now_team and now_team != team)
        still_here = bool((now_team and now_team == team) or (on_prior_chart and not confirmed_elsewhere))

        entry = {
            "player_id": pid,
            "team": team,
            "pos": pos,
            "target_share": ts,
            "rec_yards": yards,
            "display_name": row.get("display_name"),
        }
        if still_here:
            remaining_by_team.setdefault(team, []).append(entry)
            continue

        if confirmed_elsewhere and pos in {"WR", "TE"} and yards >= VACATED_MIN_REC_YARDS:
            departed.append(entry)
            arrivals_by_team.setdefault(str(now_team), []).append(
                {**entry, "arrival_team": str(now_team), "from_team": team}
            )
        elif (
            (not now_team)
            and (not on_prior_chart)
            and pos in {"WR", "TE"}
            and yards >= VACATED_UNCONFIRMED_MIN_YARDS
            and ts >= VACATED_MIN_TARGET_SHARE
        ):
            # True roster wipe / retirement-class: only elite prior volume.
            departed.append({**entry, "unconfirmed": True})

    if not departed and not arrivals_by_team:
        return {}

    vacated_by_team: dict[str, float] = {}
    vacated_names: dict[str, list[str]] = {}
    for d in departed:
        weight = 1.0 if d.get("pos") == "WR" else VACATED_TE_WEIGHT
        vacated_by_team[d["team"]] = vacated_by_team.get(d["team"], 0.0) + weight * float(
            d["target_share"]
        )
        vacated_names.setdefault(d["team"], []).append(d["player_id"])

    incoming_by_team: dict[str, float] = {}
    incoming_names: dict[str, list[str]] = {}
    # Approximate destination team targets/game from remaining+arriving prior targets.
    team_tgt_pg: dict[str, float] = {}
    for team, rem in remaining_by_team.items():
        tot_tgt = sum(float(r.get("target_share") or 0) for r in rem)  # rough
        # Better: use share_index targets / games for rem
        tgt_sum = 0.0
        g_sum = 0.0
        for r in rem:
            sid = str(r["player_id"])
            sh = share_index.get(sid) or {}
            tgt_sum += float(sh.get("targets") or 0)
            g_sum = max(g_sum, float(sh.get("n_games") or 0))
        if g_sum > 0 and tgt_sum > 0:
            # team targets ≈ sum player targets (under-counts slightly if incomplete)
            team_tgt_pg[team] = max(tgt_sum / g_sum, 28.0)
        else:
            team_tgt_pg[team] = 32.0

    for team, arrs in arrivals_by_team.items():
        dest_tgt_pg = float(team_tgt_pg.get(team) or 32.0)
        for a in arrs:
            if float(a.get("rec_yards") or 0) < ARRIVAL_MIN_REC_YARDS:
                continue
            if a.get("pos") not in {"WR", "TE"}:
                continue
            weight = 1.0 if a.get("pos") == "WR" else VACATED_TE_WEIGHT
            # D-043 R-09: destination-equivalent share from targets/game, not old-team share.
            sid = str(a["player_id"])
            sh = share_index.get(sid) or {}
            games = max(float(sh.get("n_games") or 0), 1.0)
            targets_pg = float(sh.get("targets") or 0) / games
            dest_eq = (targets_pg / max(dest_tgt_pg, 1.0)) if targets_pg > 0 else float(a["target_share"])
            # Shrink for new-team role uncertainty.
            dest_eq *= 0.70
            incoming_by_team[team] = incoming_by_team.get(team, 0.0) + weight * dest_eq
            incoming_names.setdefault(team, []).append(a["player_id"])

    # Ensure arrival destinations have a remaining pool.
    for team in set(remaining_by_team) | set(incoming_by_team) | set(vacated_by_team):
        remaining_by_team.setdefault(team, [])

    out: dict[str, dict[str, Any]] = {}
    all_teams = set(remaining_by_team) | set(vacated_by_team) | set(incoming_by_team)
    for team in all_teams:
        rem = list(remaining_by_team.get(team) or [])
        # One conservation equation (D-043 C6): no second arrival-heavy haircut.
        vacated_ts = min(VACATED_TS_CAP, float(vacated_by_team.get(team) or 0.0))
        incoming_ts = float(incoming_by_team.get(team) or 0.0)
        distributable = VACATED_ABSORB_FRAC * vacated_ts
        arrival_demand = ARRIVAL_HAIRCUT_FRAC * incoming_ts
        net_ts = distributable - arrival_demand

        # Include WR + TE + RB in absorption pool (D-043).
        pool = [r for r in rem if r.get("pos") in {"WR", "TE", "RB"}]
        if not pool:
            continue

        pool = sorted(pool, key=lambda r: float(r.get("target_share") or 0.0), reverse=True)
        weight_sum = sum(max(float(r.get("target_share") or 0.0), 0.02) for r in pool)

        for rank_i, r in enumerate(pool, start=1):
            if r.get("pos") not in {"WR", "TE"}:
                # RBs get a smaller slice of pass-catching vacancy.
                pass
            pid = str(r["player_id"])
            prior_ts = float(r.get("target_share") or 0.0)
            if prior_ts >= 0.28 and net_ts > 0:
                net_for_player = net_ts * 0.35
            else:
                net_for_player = net_ts

            w = max(prior_ts, 0.02) / max(weight_sum, 1e-6)
            if r.get("pos") == "RB":
                w *= 0.35
            heir_boost = 1.10 if rank_i == 1 and r.get("pos") == "WR" else (1.0 if rank_i <= 2 else 0.55)
            delta = net_for_player * w * heir_boost
            if prior_ts > 0.02:
                implied_mult = (prior_ts + delta) / prior_ts
            else:
                implied_mult = 1.0 + max(-0.15, min(0.20, delta))
            implied_mult = float(min(VACATED_MAX_MULT, max(ARRIVAL_MIN_MULT, implied_mult)))

            if abs(implied_mult - 1.0) < 0.015:
                continue

            is_heir = bool(
                rank_i == 1
                and r.get("pos") == "WR"
                and prior_ts >= 0.12
                and vacated_ts >= 0.12
                and incoming_ts < vacated_ts * 0.85
                and implied_mult > 1.04
            )
            out[pid] = {
                "team": team,
                "vacated_target_share": vacated_ts,
                "incoming_target_share": incoming_ts,
                "net_target_share": float(net_ts),
                "absorbed_target_share": float(max(0.0, delta)),
                "share_mult": implied_mult,
                "remaining_wr_rank": int(rank_i),
                "departed_player_ids": vacated_names.get(team) or [],
                "arrival_player_ids": incoming_names.get(team) or [],
                "is_alpha_heir": is_heir,
                "arrival_compression": bool(implied_mult < 0.98 and incoming_ts >= 0.12),
            }
    return out


def vacated_share_adjustment(
    *,
    family: str,
    player_id: str,
    vacated_index: dict[str, dict[str, Any]],
) -> tuple[float, list[str], dict[str, Any]]:
    """Boost or haircut receiving projections for vacated / arrival competition."""
    if family not in REC_FAMILIES:
        return 1.0, [], {}
    info = (vacated_index or {}).get(str(player_id))
    if not info:
        return 1.0, [], {}
    mult = float(info.get("share_mult") or 1.0)
    if abs(mult - 1.0) < 0.015:
        return 1.0, [], {}
    flags: list[str] = []
    if mult > 1.0:
        flags.append("vacated_teammate_share")
        if info.get("is_alpha_heir"):
            flags.append("vacated_alpha_heir")
    if mult < 1.0 or info.get("arrival_compression"):
        flags.append("arrival_competition")
    detail = {
        "vacated_target_share": info.get("vacated_target_share"),
        "incoming_target_share": info.get("incoming_target_share"),
        "absorbed_target_share": info.get("absorbed_target_share"),
        "vacated_share_mult": mult,
        "departed_player_ids": info.get("departed_player_ids"),
        "arrival_player_ids": info.get("arrival_player_ids"),
        "remaining_wr_rank": info.get("remaining_wr_rank"),
    }
    return mult, flags, detail


def build_depth_threat_index(ourlads: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """For each team×pos_slot, note rank-2 player_id when present (D-043 slot-aligned)."""
    if ourlads is None or ourlads.empty:
        return {}
    work = ourlads.copy()
    if "listed_rank" not in work.columns or "player_id" not in work.columns:
        return {}
    work["listed_rank"] = pd.to_numeric(work["listed_rank"], errors="coerce")
    work["team"] = work["team"].map(_norm_team) if "team" in work.columns else None
    work["pos"] = work.get("pos_abb", work.get("position")).map(_norm_pos)
    if "pos_slot" not in work.columns:
        work["pos_slot"] = work["pos"]
    work["pos_slot"] = work["pos_slot"].astype(str).str.upper()
    work = work.loc[work["team"].notna() & work["pos"].notna() & work["player_id"].notna()]
    out: dict[str, dict[str, Any]] = {}
    for (team, slot), chunk in work.groupby(["team", "pos_slot"]):
        r1 = chunk.loc[chunk["listed_rank"] <= 1.0]
        r2 = chunk.loc[(chunk["listed_rank"] > 1.0) & (chunk["listed_rank"] <= 2.0)]
        if r1.empty:
            continue
        threat = str(r2.iloc[0]["player_id"]) if not r2.empty else None
        for _, r1row in r1.iterrows():
            primary = str(r1row["player_id"])
            out[primary] = {
                "team": team,
                "pos": r1row.get("pos") or r1row.get("pos_abb"),
                "pos_slot": slot,
                "rank2_player_id": threat,
            }
    return out


def depth_behind_adjustment(
    *,
    player_id: str,
    family: str,
    depth_index: dict[str, dict[str, Any]],
    rush_shares: dict[str, float],
    share_index: dict[str, dict[str, float]],
) -> tuple[float, list[str]]:
    info = depth_index.get(str(player_id))
    if not info or not info.get("rank2_player_id"):
        return 1.0, []
    r2 = str(info["rank2_player_id"])
    flags: list[str] = []
    threat = False
    if family in RUSH_OFFENSE:
        share2 = float(rush_shares.get(r2) or (share_index.get(r2) or {}).get("carry_share") or 0.0)
        if share2 >= RANK2_RUSH_SHARE_THREAT:
            threat = True
    if family in REC_FAMILIES:
        ts2 = float((share_index.get(r2) or {}).get("target_share") or 0.0)
        if ts2 >= 0.12:
            threat = True
    if not threat:
        # D-043 E2: listed rank-2 with no measurable workload is a flag only.
        flags.append("depth_rank2_present")
        if ENABLE_BLANKET_RANK2_HAIRCUT:
            return 0.98, flags
        return 1.0, flags
    flags.append("depth_behind_threat")
    return RANK2_VOLUME_HAIRCUT, flags


def volume_tier(prior_total: float, family: str) -> str:
    """Coarse volume archetype for calibration slices."""
    floors = {
        "passing_yards": (3500.0, 2800.0),
        "rushing_yards": (1000.0, 600.0),
        "receiving_yards": (1000.0, 600.0),
        "receptions": (90.0, 50.0),
        "passing_tds": (25.0, 18.0),
        "rushing_tds": (10.0, 6.0),
        "receiving_tds": (8.0, 4.0),
    }
    hi, mid = floors.get(family, (None, None))
    if hi is None:
        return "other"
    if prior_total >= hi:
        return "high"
    if prior_total >= mid:
        return "mid"
    return "low"


def archetype_key(pos: str | None, family: str, prior_total: float) -> str:
    return f"{_norm_pos(pos) or 'UNK'}|{family}|{volume_tier(prior_total, family)}"


def apply_archetype_bias(
    mean: float,
    key: str,
    calibration: dict[str, Any] | None,
    *,
    strength: float = 0.35,
) -> tuple[float, str | None]:
    bias_map = (calibration or {}).get("archetype_bias") or {}
    if key not in bias_map:
        return float(mean), None
    bias = float(bias_map[key])
    # skip tiny / noisy
    n_map = (calibration or {}).get("archetype_n") or {}
    if int(n_map.get(key) or 0) < 8:
        return float(mean), None
    adjusted = max(0.0, float(mean) + strength * bias)
    return adjusted, f"archetype_bias_{bias:+.1f}"


def build_d040_bundle(
    root: Path,
    *,
    prior_season: int,
    schedule_season: int | None = None,
    ourlads: pd.DataFrame | None = None,
    rush_shares: dict[str, float] | None = None,
    prior_rec_stats: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Assemble free features for season projection adjustments."""
    from team_context_features import load_nflverse_games, load_nflverse_week_stats

    schedule_season = int(schedule_season or (prior_season + 1))
    players = load_players_table(root)
    as_of = date(schedule_season, 9, 1)
    ages = player_age_map(players, as_of=as_of)
    games = load_nflverse_games(root)
    # load_games may be long-form; coach columns need raw csv
    capture = latest_capture(root)
    raw_games_path = capture / "schedules" / "games.csv"
    raw_games = pd.read_csv(raw_games_path) if raw_games_path.is_file() else pd.DataFrame()
    prior_coaches = build_team_coach_map(raw_games, season=prior_season)
    next_coaches = build_team_coach_map(raw_games, season=schedule_season)
    if not next_coaches:
        # 2026 schedule may still list prior coaches until updated — compare prior vs prior-1
        next_coaches = prior_coaches
        prior_coaches = build_team_coach_map(raw_games, season=prior_season - 1)
    changed = coach_change_teams(prior_coaches, next_coaches)
    week = load_nflverse_week_stats(root, [prior_season])
    shares = build_share_index(week, season=prior_season)
    try:
        from season_opportunity_d044 import (
            attach_team_and_goal_line,
            build_goal_line_index,
            build_team_nonqb_carry_pg,
            build_team_rush_td_pg,
            enrich_share_index_with_tds,
            load_pbp_for_season,
        )

        shares = enrich_share_index_with_tds(week, shares)
        team_carry_pg = build_team_nonqb_carry_pg(week, season=prior_season)
        team_rush_td_pg = build_team_rush_td_pg(week, season=prior_season)
        pbp = load_pbp_for_season(root, prior_season)
        goal_line = build_goal_line_index(pbp, season=prior_season)
        player_team: dict[str, str] = {}
        if not week.empty and "player_id" in week.columns and "team" in week.columns:
            wtmp = week.copy()
            if "season" in wtmp.columns:
                wtmp = wtmp.loc[pd.to_numeric(wtmp["season"], errors="coerce") == int(prior_season)]
            for pid, chunk in wtmp.groupby("player_id"):
                if chunk["team"].notna().any():
                    team = _norm_team(chunk["team"].dropna().iloc[-1])
                    if team:
                        player_team[str(pid)] = team
        shares = attach_team_and_goal_line(
            shares,
            team_carry_pg=team_carry_pg,
            goal_line=goal_line,
            player_team=player_team,
            team_rush_td_pg=team_rush_td_pg,
        )
    except Exception:
        pass
    roof = build_team_roof_mix(raw_games if not raw_games.empty else games, schedule_season=schedule_season)
    if not roof:
        # fall back to prior season roof mix as schedule proxy
        roof = build_team_roof_mix(raw_games if not raw_games.empty else games, schedule_season=prior_season)
    depth = build_depth_threat_index(ourlads if ourlads is not None else pd.DataFrame())

    current_team_by_player: dict[str, str] = {}
    if ourlads is not None and not ourlads.empty and "player_id" in ourlads.columns:
        for row in ourlads.to_dict(orient="records"):
            pid = row.get("player_id")
            if pid is None or (isinstance(pid, float) and pd.isna(pid)):
                continue
            team = _norm_team(row.get("team"))
            if team:
                current_team_by_player[str(pid)] = team

    vacated: dict[str, dict[str, Any]] = {}
    if prior_rec_stats is not None and not prior_rec_stats.empty:
        vacated = build_vacated_pass_catcher_index(
            prior_rec_stats=prior_rec_stats,
            share_index=shares,
            current_team_by_player=current_team_by_player,
            ourlads=ourlads if ourlads is not None else pd.DataFrame(),
        )

    return {
        "prior_season": int(prior_season),
        "schedule_season": int(schedule_season),
        "player_meta": ages,
        "coach_changed_teams": sorted(changed),
        "share_index": shares,
        "roof_mix": roof,
        "depth_index": depth,
        "vacated_share_index": vacated,
        "rush_shares": rush_shares or {},
        "n_players_meta": int(len(ages)),
        "n_coach_changes": int(len(changed)),
        "n_vacated_heirs": int(len(vacated)),
        "note": (
            "D-040/D-042/D-044 free features: age/injury/HC/share/dome/depth + confirmed "
            "vacated/arrival + rush/rec opportunity + availability mixture. PFF out (D-004)."
        ),
        "training_feature_prices": False,
    }


def apply_d040_to_projection(
    projected: float,
    *,
    expected_games: float,
    family: str,
    player_id: str,
    team: str | None,
    pos: str | None,
    prior_games: float,
    prior2_games: float,
    career_games: float,
    career_seasons: int,
    prior_total: float,
    bundle: dict[str, Any] | None,
    calibration: dict[str, Any] | None = None,
) -> tuple[float, float, list[str], dict[str, Any], bool]:
    """Apply D-040 multipliers. Returns (mean, games, flags, detail, fill_ok_extra)."""
    flags: list[str] = []
    detail: dict[str, Any] = {}
    mean = float(projected)
    games = float(expected_games)
    fill_ok = True
    sigma_inflate = 1.0
    if not bundle:
        return mean, games, flags, detail, fill_ok

    meta = (bundle.get("player_meta") or {}).get(str(player_id)) or {}
    age = meta.get("age")
    detail["age"] = age
    detail["draft_round"] = meta.get("draft_round")

    age_m, age_f = age_adjustment(family=family, pos=pos, age=age)
    mean *= age_m
    flags.extend(age_f)

    # D-044: explicit availability mixture (replaces simple haircut-only path).
    from season_opportunity_d044 import (
        availability_mixture,
        project_receiving_opportunity,
        project_rush_opportunity,
        rush_injury_role_fill_gate,
    )

    games_mix, sig_mix, mix_f = availability_mixture(
        games,
        prior_games=prior_games,
        prior2_games=prior2_games,
        career_games=career_games,
        career_seasons=career_seasons,
        family=family,
    )
    games, sig_i, inj_f, fill_extra = injury_games_adjustment(
        prior_games=prior_games,
        prior2_games=prior2_games,
        career_games=career_games,
        career_seasons=career_seasons,
        expected_games=games_mix,
    )
    # Prefer mixture mean; keep chronic fill blocks from injury helper.
    games = float(0.65 * games_mix + 0.35 * games)
    sigma_inflate *= sig_mix * sig_i
    flags.extend(mix_f)
    flags.extend(inj_f)
    if not fill_extra:
        fill_ok = False
    # rescale mean if games changed vs original expected
    if expected_games > 0 and abs(games - expected_games) > 0.05:
        mean *= games / expected_games

    coach_set = set(bundle.get("coach_changed_teams") or [])
    sch_m, sch_f, sch_sig = scheme_adjustment(family=family, team=team, coach_changed=coach_set)
    mean *= sch_m
    flags.extend(sch_f)
    sigma_inflate *= sch_sig

    share_row = (bundle.get("share_index") or {}).get(str(player_id))

    # Vacancy first → adjust target share, then opportunity (avoid double-count).
    vac_m, vac_f, vac_d = vacated_share_adjustment(
        family=family,
        player_id=str(player_id),
        vacated_index=bundle.get("vacated_share_index") or {},
    )
    flags.extend(vac_f)
    detail.update(vac_d)

    if family in {"rushing_yards", "rushing_tds"}:
        mean, rush_f, rush_d, rush_fill = project_rush_opportunity(
            family=family,
            base_projected=mean,
            expected_games=games,
            share_row=share_row,
            prior_total=prior_total,
        )
        flags.extend(rush_f)
        detail.update(rush_d)
        if not rush_fill:
            fill_ok = False
        role_ok_extra, role_f = rush_injury_role_fill_gate(
            family=family,
            prior_games=prior_games,
            prior_total=prior_total,
            share_row=share_row,
            flags_so_far=flags,
        )
        flags.extend(role_f)
        if not role_ok_extra:
            fill_ok = False
            if "rush_injury_role_fill_block_d046" not in flags:
                flags.append("rush_injury_role_fill_block_d046")
    elif family in REC_FAMILIES:
        mean, rec_f, rec_d = project_receiving_opportunity(
            family=family,
            base_projected=mean,
            expected_games=games,
            share_row=share_row,
            prior_total=prior_total,
            share_mult=float(vac_m),
        )
        flags.extend(rec_f)
        detail.update(rec_d)
        # Light legacy share blend only when opportunity did not fire.
        if "rec_opportunity_d044" not in flags:
            mean, sh_f = share_blend_projection(
                family=family,
                base_projected=mean,
                expected_games=games,
                share_row=share_row,
            )
            flags.extend(sh_f)
            mean *= vac_m
        # else vacancy already in target share via share_mult
    else:
        if abs(vac_m - 1.0) > 0.015 and family in REC_FAMILIES:
            mean *= vac_m

    if share_row:
        detail["target_share"] = share_row.get("target_share")
        detail["air_yards_share"] = share_row.get("air_yards_share")
        detail["carry_share"] = share_row.get("carry_share")

    wx_m, wx_f = weather_dome_adjustment(
        family=family,
        team=team,
        roof_mix=bundle.get("roof_mix") or {},
    )
    mean *= wx_m
    flags.extend(wx_f)
    if team and _norm_team(team) in (bundle.get("roof_mix") or {}):
        detail["dome_frac"] = (bundle["roof_mix"][_norm_team(team)] or {}).get("dome_frac")

    dep_m, dep_f = depth_behind_adjustment(
        player_id=str(player_id),
        family=family,
        depth_index=bundle.get("depth_index") or {},
        rush_shares=bundle.get("rush_shares") or {},
        share_index=bundle.get("share_index") or {},
    )
    mean *= dep_m
    flags.extend(dep_f)

    arch = archetype_key(pos, family, prior_total)
    detail["archetype"] = arch
    if ENABLE_ARCHETYPE_MEAN_BIAS:
        if "vacated_alpha_heir" in flags:
            bias_map = (calibration or {}).get("archetype_bias") or {}
            if float(bias_map.get(arch) or 0.0) < 0:
                flags.append("archetype_bias_skipped_vacated_heir")
            else:
                mean, arch_flag = apply_archetype_bias(mean, arch, calibration)
                if arch_flag:
                    flags.append(arch_flag)
        else:
            mean, arch_flag = apply_archetype_bias(mean, arch, calibration)
            if arch_flag:
                flags.append(arch_flag)
    else:
        flags.append("archetype_mean_disabled_d043")

    detail["sigma_inflate"] = sigma_inflate
    detail["d040_games"] = games
    if flags:
        flags.append("season_long_d040")
    return float(max(0.0, mean)), float(games), flags, detail, fill_ok
