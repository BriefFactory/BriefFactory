"""ESPN final box scores → per-player prop outcomes for paper settlement.

Read-only research settlement proxy until nflverse weekly lands for the week.
Not a training feature. Name join is fuzzy within team; DNP counts as 0.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

import pandas as pd

from schedule_kickoffs import norm_team

ESPN_SCOREBOARD = (
    "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
)
ESPN_SUMMARY = (
    "https://site.web.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event_id}"
)

_SUFFIX_RE = re.compile(r"\b(jr\.?|sr\.?|ii|iii|iv|v)\b\.?", re.I)
_TD_SCORER_RE = re.compile(
    r"^(.+?) \d+ Yd (?:pass from|Rush|Run|Reception|Interception Return|"
    r"Kickoff Return|Punt Return|Fumble Return|Fumble Recovery)",
    re.I,
)


def _http_json(url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; lane06-paper-settle/1.0)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _f(val: object) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _parse_frac(text: object) -> tuple[float, float]:
    raw = str(text or "")
    if "/" not in raw:
        return 0.0, 0.0
    a, b = raw.split("/", 1)
    return _f(a), _f(b)


def normalize_player_name(name: object) -> str:
    text = str(name or "").strip().lower()
    text = text.replace(".", " ")
    text = _SUFFIX_RE.sub("", text)
    text = re.sub(r"[^a-z0-9\s'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def name_key_parts(name: object) -> tuple[str, str]:
    norm = normalize_player_name(name)
    parts = norm.split()
    if not parts:
        return "", ""
    return parts[0], parts[-1]


def names_match(a: object, b: object) -> bool:
    na, nb = normalize_player_name(a), normalize_player_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    fa, la = name_key_parts(a)
    fb, lb = name_key_parts(b)
    if la and la == lb and fa and fb:
        if fa == fb or fa[0] == fb[0] or fa.startswith(fb) or fb.startswith(fa):
            return True
    if na in nb or nb in na:
        return True
    return False


def list_scoreboard_events() -> list[dict[str, Any]]:
    payload = _http_json(ESPN_SCOREBOARD)
    out: list[dict[str, Any]] = []
    for ev in payload.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        status = ((comp.get("status") or {}).get("type") or {})
        abbrs: list[str] = []
        for c in comp.get("competitors") or []:
            ab = norm_team((c.get("team") or {}).get("abbreviation"))
            if ab:
                abbrs.append(ab)
        out.append(
            {
                "event_id": str(ev.get("id") or ""),
                "name": ev.get("shortName"),
                "state": str(status.get("state") or ""),
                "detail": status.get("detail"),
                "teams": abbrs,
            }
        )
    return out


def _empty_stat() -> dict[str, float]:
    return {
        "passing_yards": 0.0,
        "passing_tds": 0.0,
        "completions": 0.0,
        "attempts": 0.0,
        "interceptions": 0.0,
        "rushing_yards": 0.0,
        "rushing_tds": 0.0,
        "rushing_attempts": 0.0,
        "receiving_yards": 0.0,
        "receiving_tds": 0.0,
        "receptions": 0.0,
        "targets": 0.0,
        "longest_reception": 0.0,
        "longest_rush": 0.0,
        "field_goals": 0.0,
        "kick_return_tds": 0.0,
        "punt_return_tds": 0.0,
        "first_td": 0.0,
        "team_first_td": 0.0,
    }


def _ingest_athlete_stats(
    bucket: dict[str, dict[str, Any]],
    *,
    name: str,
    team: str,
    category: str,
    keys: list[str],
    vals: list[Any],
) -> None:
    if not name or not team:
        return
    key = f"{team}|{name.strip().lower()}"
    row = bucket.setdefault(key, {"player_name": name, "team": team, **_empty_stat()})
    kv = {str(k): vals[i] if i < len(vals) else None for i, k in enumerate(keys)}
    cat = (category or "").lower()

    def take(*names: str) -> float:
        for n in names:
            if n in kv and kv[n] is not None:
                return _f(kv[n])
        return 0.0

    if "passing" in cat:
        c, a = _parse_frac(kv.get("completions/passingAttempts") or kv.get("C/ATT"))
        row["completions"] = max(row["completions"], c)
        row["attempts"] = max(row["attempts"], a)
        row["passing_yards"] = max(row["passing_yards"], take("passingYards", "YDS"))
        row["passing_tds"] = max(row["passing_tds"], take("passingTouchdowns", "TD"))
        row["interceptions"] = max(row["interceptions"], take("interceptions", "INT"))
    elif "rushing" in cat:
        row["rushing_attempts"] = max(row["rushing_attempts"], take("rushingAttempts", "CAR"))
        row["rushing_yards"] = max(row["rushing_yards"], take("rushingYards", "YDS"))
        row["rushing_tds"] = max(row["rushing_tds"], take("rushingTouchdowns", "TD"))
        row["longest_rush"] = max(row["longest_rush"], take("longRushing", "LONG"))
    elif "receiving" in cat:
        row["receptions"] = max(row["receptions"], take("receptions", "REC"))
        row["receiving_yards"] = max(row["receiving_yards"], take("receivingYards", "YDS"))
        row["receiving_tds"] = max(row["receiving_tds"], take("receivingTouchdowns", "TD"))
        row["targets"] = max(row["targets"], take("receivingTargets", "TGTS"))
        row["longest_reception"] = max(row["longest_reception"], take("longReception", "LONG"))
    elif "kicking" in cat:
        made, _att = _parse_frac(kv.get("fieldGoalsMade-fieldGoalsAttempted") or kv.get("FG"))
        if made:
            row["field_goals"] = max(row["field_goals"], made)
        else:
            row["field_goals"] = max(row["field_goals"], take("fieldGoalsMade"))
    elif "kickReturns" in cat or "kick return" in cat:
        row["kick_return_tds"] = max(row["kick_return_tds"], take("kickReturnTouchdowns", "TD"))
    elif "puntReturns" in cat or "punt return" in cat:
        row["punt_return_tds"] = max(row["punt_return_tds"], take("puntReturnTouchdowns", "TD"))


def _td_scorer_from_text(text: object) -> str | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    match = _TD_SCORER_RE.match(raw)
    return match.group(1).strip() if match else None


def _apply_scoring_plays(bucket: dict[str, dict[str, Any]], scoring_plays: list[Any]) -> None:
    first_game_done = False
    first_team_done: set[str] = set()
    for play in scoring_plays or []:
        if not isinstance(play, dict):
            continue
        ptype = play.get("type") if isinstance(play.get("type"), dict) else {}
        abbrev = str(ptype.get("abbreviation") or "").upper()
        type_text = str(ptype.get("text") or "").lower()
        if abbrev != "TD" and "touchdown" not in type_text:
            continue
        team = norm_team((play.get("team") or {}).get("abbreviation"))
        scorer = _td_scorer_from_text(play.get("text"))
        if not team or not scorer:
            continue
        row = None
        for brow in bucket.values():
            if brow.get("team") == team and names_match(scorer, brow.get("player_name")):
                row = brow
                break
        if row is None:
            key = f"{team}|{scorer.strip().lower()}"
            row = bucket.setdefault(key, {"player_name": scorer, "team": team, **_empty_stat()})
        if not first_game_done:
            row["first_td"] = 1.0
            first_game_done = True
        if team not in first_team_done:
            row["team_first_td"] = 1.0
            first_team_done.add(team)


def boxscore_player_stats(event_id: str) -> list[dict[str, float | str]]:
    payload = _http_json(ESPN_SUMMARY.format(event_id=event_id))
    bucket: dict[str, dict[str, Any]] = {}
    for team_block in (payload.get("boxscore") or {}).get("players") or []:
        team = norm_team((team_block.get("team") or {}).get("abbreviation"))
        for group in team_block.get("statistics") or []:
            keys = [str(k) for k in (group.get("keys") or [])]
            cat = str(group.get("name") or group.get("type") or "")
            for ath in group.get("athletes") or []:
                athlete = ath.get("athlete") or {}
                name = str(athlete.get("displayName") or "").strip()
                _ingest_athlete_stats(
                    bucket,
                    name=name,
                    team=team or "",
                    category=cat,
                    keys=keys,
                    vals=list(ath.get("stats") or []),
                )
    _apply_scoring_plays(bucket, list(payload.get("scoringPlays") or []))
    rows: list[dict[str, float | str]] = []
    for row in bucket.values():
        ppr = (
            row["passing_yards"] * 0.04
            + row["passing_tds"] * 4.0
            + row["interceptions"] * -2.0
            + row["rushing_yards"] * 0.1
            + row["rushing_tds"] * 6.0
            + row["receptions"] * 1.0
            + row["receiving_yards"] * 0.1
            + row["receiving_tds"] * 6.0
            + row["kick_return_tds"] * 6.0
            + row["punt_return_tds"] * 6.0
        )
        row["fantasy_points_ppr"] = float(ppr)
        row["scrimmage_yards"] = float(row["rushing_yards"] + row["receiving_yards"])
        rush_rec_td = (
            row["rushing_tds"]
            + row["receiving_tds"]
            + row["kick_return_tds"]
            + row["punt_return_tds"]
        )
        row["anytime_td"] = float(1.0 if rush_rec_td >= 1.0 else 0.0)
        rows.append(row)
    return rows


def outcome_for_family(stats: dict[str, Any], family: str) -> float | None:
    fam = str(family or "").strip()
    if fam in stats and isinstance(stats[fam], (int, float)):
        return float(stats[fam])
    if fam == "pass_attempts":
        return float(stats.get("attempts") or 0.0)
    if fam == "rush_attempts":
        return float(stats.get("rushing_attempts") or 0.0)
    return None


def build_espn_week_outcomes(*, sleep_s: float = 0.35) -> pd.DataFrame:
    """Pull final ESPN games on the current scoreboard into long outcome rows."""
    events = list_scoreboard_events()
    rows: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("state") != "post":
            continue
        eid = ev.get("event_id")
        if not eid:
            continue
        try:
            players = boxscore_player_stats(str(eid))
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            continue
        for p in players:
            rows.append(
                {
                    "event_id": eid,
                    "event_name": ev.get("name"),
                    "player_name": p.get("player_name"),
                    "team": p.get("team"),
                    "outcome_source": "espn_boxscore_final",
                    "outcome_is_official_settlement": False,
                    **{
                        k: p.get(k)
                        for k in (
                            "passing_yards",
                            "passing_tds",
                            "completions",
                            "attempts",
                            "interceptions",
                            "rushing_yards",
                            "rushing_tds",
                            "rushing_attempts",
                            "receiving_yards",
                            "receiving_tds",
                            "receptions",
                            "longest_reception",
                            "longest_rush",
                            "field_goals",
                            "fantasy_points_ppr",
                            "scrimmage_yards",
                            "anytime_td",
                            "first_td",
                            "team_first_td",
                        )
                    },
                }
            )
        time.sleep(sleep_s)
    return pd.DataFrame(rows)


def outcomes_lookup(frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    """(team, normalized_name) → stats row."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if frame is None or frame.empty:
        return out
    for _, row in frame.iterrows():
        team = norm_team(row.get("team"))
        name = normalize_player_name(row.get("player_name"))
        if not team or not name:
            continue
        out[(team, name)] = row.to_dict()
    return out


def lookup_player_stats(
    lookup: dict[tuple[str, str], dict[str, Any]],
    *,
    team: str | None,
    player_name: str,
) -> dict[str, Any] | None:
    """Exact then fuzzy (same team) name match."""
    team_u = norm_team(team) or ""
    want = normalize_player_name(player_name)
    if not team_u or not want:
        return None
    hit = lookup.get((team_u, want))
    if hit:
        return hit
    candidates = [row for (t, _n), row in lookup.items() if t == team_u]
    matches = [row for row in candidates if names_match(player_name, row.get("player_name"))]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        fa, la = name_key_parts(player_name)
        tight = []
        for row in matches:
            fb, lb = name_key_parts(row.get("player_name"))
            if la == lb and fa and fb and (fa == fb or fa[0] == fb[0]):
                tight.append(row)
        if len(tight) == 1:
            return tight[0]
    return None
