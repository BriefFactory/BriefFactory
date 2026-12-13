"""Canonical NFL kickoffs from nflverse schedules (venue books often disagree).

Kalshi ``occurrence_datetime`` / expiration is frequently a window close (e.g. 20:00Z
or 03:15Z) while Polymarket and the real slate use the true kickoff (e.g. 00:15Z TNF).
Desk filters must use one truth per matchup or yards props vanish from "tonight".

D-053: Kalshi game event slugs like ``26SEP17DETBUF`` are the matchup source of truth
when present — never trust projection ``opponent`` alone for kickoff remap.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

TEAM_ALIASES = {
    "LAR": "LA",
    "WSH": "WAS",
    "JAC": "JAX",
    "GNB": "GB",
    "KAN": "KC",
    "NOR": "NO",
    "NWE": "NE",
    "SFO": "SF",
    "TAM": "TB",
    "SD": "LAC",
    "OAK": "LV",
    "STL": "LA",
}

# NFL abbreviations used in Kalshi event slugs (longest first for split).
_NFL_ABBRS = tuple(
    sorted(
        {
            "ARI",
            "ATL",
            "BAL",
            "BUF",
            "CAR",
            "CHI",
            "CIN",
            "CLE",
            "DAL",
            "DEN",
            "DET",
            "GB",
            "HOU",
            "IND",
            "JAX",
            "KC",
            "LA",
            "LAC",
            "LV",
            "MIA",
            "MIN",
            "NE",
            "NO",
            "NYG",
            "NYJ",
            "PHI",
            "PIT",
            "SEA",
            "SF",
            "TB",
            "TEN",
            "WAS",
            *TEAM_ALIASES.keys(),
            *TEAM_ALIASES.values(),
        },
        key=len,
        reverse=True,
    )
)

_MONTHS = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}

_KALSHI_EVENT_SLUG_RE = re.compile(
    r"(?:^|-)(?P<yy>\d{2})(?P<mon>JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)"
    r"(?P<dd>\d{2})(?P<teams>[A-Z]{4,6})(?:-|$)",
    re.I,
)


def norm_team(code: object) -> str:
    text = str(code or "").strip().upper()
    if not text or text in {"NAN", "NONE", "<NA>"}:
        return ""
    return TEAM_ALIASES.get(text, text)


def _known_team_set() -> set[str]:
    return {norm_team(a) for a in _NFL_ABBRS} | set(TEAM_ALIASES.values())


def _split_kalshi_team_blob(blob: str) -> tuple[str, str] | None:
    text = str(blob or "").strip().upper()
    known = _known_team_set()
    if len(text) < 4:
        return None
    for away_raw in _NFL_ABBRS:
        if not text.startswith(away_raw):
            continue
        home_raw = text[len(away_raw) :]
        if not home_raw:
            continue
        away = norm_team(away_raw)
        home = norm_team(home_raw)
        if away in known and home in known and away != home:
            return away, home
    return None


def parse_kalshi_game_event_matchup(ticker: object) -> dict[str, Any] | None:
    """Parse Kalshi game slug ``…-26SEP17DETBUF-…`` → away/home + gameday.

    Kalshi order is away then home (DET @ BUF → DETBUF).
    """
    raw = str(ticker or "").strip().upper()
    if not raw:
        return None
    match = _KALSHI_EVENT_SLUG_RE.search(raw)
    if not match:
        return None
    teams = _split_kalshi_team_blob(match.group("teams"))
    if not teams:
        return None
    away, home = teams
    year = 2000 + int(match.group("yy"))
    month = _MONTHS[match.group("mon").upper()]
    day = int(match.group("dd"))
    gameday = f"{year:04d}-{month:02d}-{day:02d}"
    return {
        "away_team": away,
        "home_team": home,
        "gameday": gameday,
        "schedule_season": year,
    }


def opponent_from_kalshi_matchup(player_team: object, matchup: dict[str, Any] | None) -> str:
    team = norm_team(player_team)
    if not matchup or not team:
        return ""
    away = norm_team(matchup.get("away_team"))
    home = norm_team(matchup.get("home_team"))
    if team == away:
        return home
    if team == home:
        return away
    return ""


def _kickoff_from_gameday(gameday: object, gametime: object) -> pd.Timestamp | pd.NaT:
    day = str(gameday or "").strip()
    clock = str(gametime or "").strip()
    if not day or day.lower() == "nan":
        return pd.NaT
    if not clock or clock.lower() == "nan":
        clock = "13:00"
    try:
        local = pd.Timestamp(f"{day} {clock}")
        if local.tzinfo is None:
            local = local.tz_localize("America/New_York")
        else:
            local = local.tz_convert("America/New_York")
        return local.tz_convert("UTC")
    except (TypeError, ValueError):
        return pd.NaT


def load_schedule_kickoff_table(root: Path) -> pd.DataFrame:
    """Return rows: team, opponent, kickoff_utc, gameday, game_id, season, week."""
    schedules = sorted((root / "data" / "raw" / "nflverse").glob("*/schedules/games.csv"))
    if not schedules:
        return pd.DataFrame(
            columns=["team", "opponent", "kickoff_utc", "gameday", "game_id", "season", "week"]
        )
    try:
        games = pd.read_csv(
            schedules[-1],
            usecols=[
                "game_id",
                "season",
                "week",
                "game_type",
                "gameday",
                "gametime",
                "away_team",
                "home_team",
            ],
        )
    except Exception:
        return pd.DataFrame(
            columns=["team", "opponent", "kickoff_utc", "gameday", "game_id", "season", "week"]
        )
    work = games.copy()
    work["season"] = pd.to_numeric(work["season"], errors="coerce")
    work["week"] = pd.to_numeric(work["week"], errors="coerce")
    if "game_type" in work.columns:
        work = work.loc[work["game_type"].astype(str).str.upper().isin(["REG", "REGULAR"])].copy()
    rows: list[dict[str, Any]] = []
    for _, row in work.iterrows():
        away = norm_team(row.get("away_team"))
        home = norm_team(row.get("home_team"))
        kick = _kickoff_from_gameday(row.get("gameday"), row.get("gametime"))
        if not away or not home or pd.isna(kick):
            continue
        kick_s = kick.isoformat().replace("+00:00", "Z")
        base = {
            "kickoff_utc": kick_s,
            "gameday": str(row.get("gameday") or ""),
            "game_id": str(row.get("game_id") or ""),
            "season": row.get("season"),
            "week": row.get("week"),
        }
        rows.append({**base, "team": away, "opponent": home})
        rows.append({**base, "team": home, "opponent": away})
    if not rows:
        return pd.DataFrame(
            columns=["team", "opponent", "kickoff_utc", "gameday", "game_id", "season", "week"]
        )
    return pd.DataFrame(rows)


def infer_current_reg_week(
    root: Path,
    *,
    schedule_season: int,
    as_of: pd.Timestamp | None = None,
) -> int:
    """Next REG week with a kickoff still ahead (TNF/Sunday slate)."""
    sched = load_schedule_kickoff_table(root)
    if sched.empty:
        return 1
    hit = sched.loc[pd.to_numeric(sched["season"], errors="coerce") == int(schedule_season)].copy()
    if hit.empty:
        return 1
    hit["_kick"] = pd.to_datetime(hit["kickoff_utc"], utc=True, errors="coerce")
    hit = hit.loc[hit["_kick"].notna()].copy()
    if hit.empty:
        return 1
    now = as_of if as_of is not None else pd.Timestamp.now(tz="UTC")
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    else:
        now = now.tz_convert("UTC")
    future = hit.loc[hit["_kick"] >= now].sort_values("_kick")
    if not future.empty:
        return int(future.iloc[0]["week"])
    return int(pd.to_numeric(hit["week"], errors="coerce").max())


def apply_schedule_kickoffs(frame: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Overwrite game-scope kickoff_utc from nflverse.

    Prefer Kalshi event/market ticker matchup (D-053) over projection opponent so
    TNF yards props are not glued to last week's foe / kickoff.
    """
    if frame.empty or "kickoff_utc" not in frame.columns:
        return frame
    sched = load_schedule_kickoff_table(root)
    if sched.empty:
        return frame
    out = frame.copy()
    if "team" not in out.columns:
        out["team"] = pd.NA
    if "opponent" not in out.columns:
        out["opponent"] = pd.NA
    if "week" not in out.columns:
        out["week"] = pd.NA
    if "schedule_season" not in out.columns:
        out["schedule_season"] = pd.NA
    if "rec_flags" not in out.columns:
        out["rec_flags"] = ""

    scope = (
        out["market_scope"].astype(str).str.lower()
        if "market_scope" in out.columns
        else pd.Series(["game"] * len(out), index=out.index)
    )
    tickers = (
        out["market_ticker"].astype(str)
        if "market_ticker" in out.columns
        else pd.Series([""] * len(out), index=out.index)
    )
    if "event_ticker" in out.columns:
        events = out["event_ticker"].astype(str)
        tickers = events.where(events.str.len() > 3, tickers)

    buckets: dict[tuple[str, str], list[tuple[pd.Timestamp, str, float, float]]] = {}
    by_gameday: dict[tuple[str, str, str], tuple[pd.Timestamp, str, float, float]] = {}
    for _, row in sched.iterrows():
        key = (str(row["team"]), str(row["opponent"]))
        ts = pd.Timestamp(row["kickoff_utc"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        hit = (
            ts,
            str(row["kickoff_utc"]),
            float(row["season"]) if pd.notna(row["season"]) else float("nan"),
            float(row["week"]) if pd.notna(row["week"]) else float("nan"),
        )
        buckets.setdefault(key, []).append(hit)
        gd = str(row.get("gameday") or "")
        if gd:
            by_gameday[(str(row["team"]), str(row["opponent"]), gd)] = hit

    new_kicks: list[object] = []
    new_opps: list[object] = []
    new_weeks: list[object] = []
    new_seasons: list[object] = []
    sources: list[str] = []
    flags: list[str] = []

    for idx in out.index:
        sc = str(scope.loc[idx]) if idx in scope.index else "game"
        if sc != "game":
            new_kicks.append(pd.NA)
            new_opps.append(pd.NA)
            new_weeks.append(pd.NA)
            new_seasons.append(pd.NA)
            sources.append("market")
            flags.append(str(out.at[idx, "rec_flags"] or ""))
            continue

        team = norm_team(out.at[idx, "team"])
        opp = norm_team(out.at[idx, "opponent"])
        ticker = tickers.loc[idx] if idx in tickers.index else ""
        matchup = parse_kalshi_game_event_matchup(ticker)
        flag = str(out.at[idx, "rec_flags"] or "")
        source = "market"
        pick = None

        if matchup:
            ticker_opp = opponent_from_kalshi_matchup(team, matchup)
            if ticker_opp:
                if opp and opp != ticker_opp:
                    flag = ",".join(
                        p for p in (flag, "kickoff_opp_overridden_from_ticker_d053") if p
                    )
                opp = ticker_opp
                source = "kalshi_event_ticker"
            gd = str(matchup.get("gameday") or "")
            gd_hit = by_gameday.get((team, opp, gd)) if team and opp else None
            if gd_hit is None:
                for t, o in (
                    (matchup["away_team"], matchup["home_team"]),
                    (matchup["home_team"], matchup["away_team"]),
                ):
                    gd_hit = by_gameday.get((t, o, gd))
                    if gd_hit is not None:
                        if not team:
                            team = t
                            opp = o
                        elif team == t:
                            opp = o
                        elif team == o:
                            opp = t
                        break
            if gd_hit is not None:
                pick = gd_hit

        if pick is None and team and opp:
            cands = buckets.get((team, opp)) or []
            mk = pd.to_datetime(out.at[idx, "kickoff_utc"], utc=True, errors="coerce")
            week = out.at[idx, "week"]
            season = out.at[idx, "schedule_season"]
            if cands:
                if pd.notna(week) and pd.notna(season):
                    exact = [
                        c for c in cands if c[2] == float(season) and c[3] == float(week)
                    ]
                    if len(exact) == 1:
                        pick = exact[0]
                    elif exact:
                        cands = exact
                if pick is None and mk is not None and not pd.isna(mk):
                    best = min(cands, key=lambda c: abs((c[0] - mk).total_seconds()))
                    if abs((best[0] - mk).total_seconds()) <= 7 * 24 * 3600:
                        pick = best
                if pick is None:
                    upcoming = [
                        c
                        for c in cands
                        if c[0] >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=6)
                    ]
                    pick = (
                        min(upcoming, key=lambda c: c[0])
                        if upcoming
                        else max(cands, key=lambda c: c[0])
                    )
                if pick is not None and source == "market":
                    source = "nflverse_schedule"

        if pick is not None:
            new_kicks.append(pick[1])
            new_opps.append(opp if opp else pd.NA)
            new_weeks.append(pick[3] if pick[3] == pick[3] else pd.NA)
            new_seasons.append(pick[2] if pick[2] == pick[2] else pd.NA)
            sources.append(source if source != "market" else "nflverse_schedule")
            if source == "kalshi_event_ticker":
                flag = ",".join(p for p in (flag, "kickoff_from_kalshi_event_d053") if p)
            flags.append(flag)
        else:
            new_kicks.append(pd.NA)
            new_opps.append(opp if opp else pd.NA)
            new_weeks.append(pd.NA)
            new_seasons.append(pd.NA)
            sources.append("market")
            if matchup:
                flag = ",".join(p for p in (flag, "kalshi_event_unmatched_schedule_d053") if p)
            flags.append(flag)

    overlay = pd.Series(new_kicks, index=out.index)
    out["kickoff_utc"] = overlay.where(overlay.notna(), out["kickoff_utc"])
    opp_overlay = pd.Series(new_opps, index=out.index)
    out["opponent"] = opp_overlay.where(opp_overlay.notna(), out["opponent"])
    week_overlay = pd.Series(new_weeks, index=out.index)
    out["week"] = week_overlay.where(week_overlay.notna(), out["week"])
    season_overlay = pd.Series(new_seasons, index=out.index)
    out["schedule_season"] = season_overlay.where(season_overlay.notna(), out["schedule_season"])
    out["kickoff_source"] = pd.Series(sources, index=out.index, dtype="string")
    out["rec_flags"] = pd.Series(flags, index=out.index, dtype="string")
    return out


def void_kalshi_ticker_kickoff_mismatches(desk: pd.DataFrame) -> pd.DataFrame:
    """Fail closed when a Kalshi ticker's gameday still disagrees with row kickoff (ET)."""
    if desk is None or desk.empty or "paper_side" not in desk.columns:
        return desk
    work = desk.copy()
    for idx, row in work.iterrows():
        if str(row.get("market_scope") or "").lower() != "game":
            continue
        if str(row.get("paper_venue") or "").lower() != "kalshi":
            continue
        side = str(row.get("paper_side") or "")
        if side not in {"BUY_YES", "BUY_NO"}:
            continue
        ticker = row.get("event_ticker") or row.get("market_ticker")
        matchup = parse_kalshi_game_event_matchup(ticker)
        if not matchup:
            continue
        kick = pd.to_datetime(row.get("kickoff_utc"), utc=True, errors="coerce")
        gameday = str(matchup.get("gameday") or "")
        if pd.isna(kick) or not gameday:
            work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = ",".join(
                p
                for p in (str(row.get("rec_flags") or ""), "kalshi_ticker_missing_kickoff_d053")
                if p
            )
            continue
        kick_day = kick.tz_convert("America/New_York").strftime("%Y-%m-%d")
        if kick_day != gameday:
            work.at[idx, "paper_side"] = "NO_TRADE_KICKOFF"
            work.at[idx, "paper_entry_price"] = None
            work.at[idx, "rec_flags"] = ",".join(
                p
                for p in (str(row.get("rec_flags") or ""), "kalshi_ticker_kickoff_mismatch_d053")
                if p
            )
    return work
