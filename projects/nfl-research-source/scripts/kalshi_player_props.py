"""Parse Kalshi NFL player-prop market titles and join to gsis_id.

Paper/taxonomy only. Prices are never training features (D-003).
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from gamma_player_props import join_gsis, normalize_name

# Series tickers proven on the public Trade API (no auth).
PLAYER_PROP_SERIES: dict[str, tuple[str, str]] = {
    "KXNFLPASSYDS": ("passing_yards", "game"),
    "KXNFLRSHYDS": ("rushing_yards", "game"),
    "KXNFLRECYDS": ("receiving_yards", "game"),
    "KXNFLPASSTDS": ("passing_tds", "game"),
    "KXNFLPASSATT": ("attempts", "game"),
    "KXNFLPASSCOMP": ("completions", "game"),
    "KXNFLREC": ("receptions", "game"),
    "KXNFLANYTD": ("anytime_td", "game"),
    # Current API series; TD ladders are restricted to the 1+ event below.
    "KXNFLTD": ("anytime_td", "game"),
    "KXNFLFIRSTTD": ("first_td", "game"),
    "KXNFLTEAMFIRSTTD": ("team_first_td", "game"),
    "KXNFLRSHATT": ("rushing_attempts", "game"),
    "KXNFLRRYDS": ("scrimmage_yards", "game"),
    "KXNFLPASSINT": ("interceptions", "game"),
    "KXNFLLONGREC": ("longest_reception", "game"),
    "KXNFLLONGRSH": ("longest_rush", "game"),
    "KXNFLSEASONPASSYDS": ("passing_yards", "season"),
    "KXNFLSEASONPASSTDS": ("passing_tds", "season"),
    "KXNFLSEASONRSHYDS": ("rushing_yards", "season"),
    "KXNFLSEASONRUSHYDS": ("rushing_yards", "season"),
    "KXNFLSEASONRSHTD": ("rushing_tds", "season"),
    "KXNFLSEASONRECYDS": ("receiving_yards", "season"),
    "KXNFLSEASONREC": ("receptions", "season"),
    "KXNFLSEASONRECTD": ("receiving_tds", "season"),
}

STAT_TO_FAMILY = {
    "passing yards": "passing_yards",
    "passing yard": "passing_yards",
    "rushing yards": "rushing_yards",
    "rushing yard": "rushing_yards",
    "receiving yards": "receiving_yards",
    "receiving yard": "receiving_yards",
    "passing touchdowns": "passing_tds",
    "passing touchdown": "passing_tds",
    "passing tds": "passing_tds",
    "passing td": "passing_tds",
    "rushing touchdowns": "rushing_tds",
    "rushing touchdown": "rushing_tds",
    "rushing tds": "rushing_tds",
    "receiving touchdowns": "receiving_tds",
    "receiving touchdown": "receiving_tds",
    "receiving tds": "receiving_tds",
    "receptions": "receptions",
    "reception": "receptions",
    "passing attempts": "attempts",
    "passing attempt": "attempts",
    "passing completions": "completions",
    "passing completion": "completions",
    "completions": "completions",
    "completion": "completions",
    "rushing attempts": "rushing_attempts",
    "rushing attempt": "rushing_attempts",
    "scrimmage yards": "scrimmage_yards",
    "rushing and receiving yards combined": "scrimmage_yards",
    "passing interceptions": "interceptions",
    "scrimmage yard": "scrimmage_yards",
    "fantasy points": "fantasy_points_ppr",
    "fantasy points ppr": "fantasy_points_ppr",
    "ppr fantasy points": "fantasy_points_ppr",
    "interceptions": "interceptions",
    "interception": "interceptions",
    "longest reception": "longest_reception",
    "longest rush": "longest_rush",
}

GAME_PLUS_RE = re.compile(
    r"^(?P<name>.+?):\s*(?P<line>\d+(?:\.\d+)?)\+\s*(?P<stat>"
    r"passing yards|rushing yards|receiving yards|scrimmage yards|rushing and receiving yards combined|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"passing tds?|rushing tds?|receiving tds?|"
    r"passing attempts?|passing completions?|completions?|receptions?|"
    r"rushing attempts?|fantasy points(?:\s*\(?ppr\)?)?|passing interceptions|interceptions?|"
    r"longest reception|longest rush)\s*$",
    re.I,
)
SEASON_RECORD_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+record\s+(?P<line>\d+(?:\.\d+)?)\+\s+(?P<stat>"
    r"passing yards|rushing yards|receiving yards|receptions|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"passing tds?|rushing tds?|receiving tds?)"
    r"(?:\s+during\b.*)?\??\s*$",
    re.I,
)
ANYTIME_COLON_RE = re.compile(
    r"^(?P<name>.+?):\s*anytime touchdowns?\b",
    re.I,
)
ANYTIME_WILL_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+(?:score\s+)?(?:an?\s+)?anytime touchdowns?\b",
    re.I,
)


def series_meta(series_ticker: str | None) -> tuple[str | None, str | None]:
    if not series_ticker:
        return None, None
    hit = PLAYER_PROP_SERIES.get(str(series_ticker).strip().upper())
    if not hit:
        # event ticker embeds series: KXNFLPASSYDS-26AUG23SEATEN
        head = str(series_ticker).split("-", 1)[0].upper()
        hit = PLAYER_PROP_SERIES.get(head)
    if not hit:
        return None, None
    return hit


def parse_player_prop_title(
    title: str,
    series_ticker: str | None = None,
) -> dict[str, Any] | None:
    text = (title or "").strip()
    if not text:
        return None
    family_hint, scope_hint = series_meta(series_ticker)

    # These titles use different grammars from the numeric stat ladders.
    head = str(series_ticker or '').split('-', 1)[0].upper()
    special = {
        'KXNFLTD': r'^(?P<name>.+?):\s*1\+ touchdowns?$',
        'KXNFLFIRSTTD': r'^(?P<name>.+?):\s*1st Touchdown$',
        'KXNFLTEAMFIRSTTD': r'^(?P<name>.+?):\s*1st .+ Touchdown$',
        'KXNFLLONGREC': r'^(?P<name>.+?):\s*longest reception over (?P<line>\d+(?:\.\d+)?) yards$',
        'KXNFLLONGRSH': r'^(?P<name>.+?):\s*longest rush over (?P<line>\d+(?:\.\d+)?) yards$',
    }
    if head in special:
        match = re.fullmatch(special[head], text, re.I)
        if match is None:
            return None  # Never turn 2+/3+ TDs or the no-TD outcome into anytime TD.
        return {
            'display_name_raw': match.group('name').strip(),
            'normalized_name': normalize_name(match.group('name')),
            'prop_family': family_hint, 'market_scope': scope_hint,
            'market_line': float(match.group('line')) if 'line' in match.groupdict()
                           else (1.0 if head == 'KXNFLTD' else .5),
        }

    for pattern, default_scope in (
        (GAME_PLUS_RE, "game"),
        (SEASON_RECORD_RE, "season"),
    ):
        match = pattern.match(text)
        if match:
            stat = match.group("stat").lower().strip()
            family = STAT_TO_FAMILY.get(stat) or family_hint
            if family is None:
                return None
            scope = scope_hint or default_scope
            if "regular season" in text.lower() or "season" in (series_ticker or "").upper():
                if "SEASON" in (series_ticker or "").upper():
                    scope = "season"
            return {
                "display_name_raw": match.group("name").strip(),
                "market_line": float(match.group("line")),
                "prop_family": family,
                "market_scope": scope,
                "normalized_name": normalize_name(match.group("name")),
            }

    for pattern in (ANYTIME_COLON_RE, ANYTIME_WILL_RE):
        match = pattern.match(text)
        if match:
            return {
                "display_name_raw": match.group("name").strip(),
                "market_line": None,
                "prop_family": "anytime_td",
                "market_scope": scope_hint or "game",
                "normalized_name": normalize_name(match.group("name")),
            }

    # Season titles sometimes omit the colon form; trust series + yes_sub_title later.
    if family_hint and scope_hint == "season":
        season_name = re.match(
            r"^Will\s+(.+?)\s+record\s+(\d+(?:\.\d+)?)\+",
            text,
            re.I,
        )
        if season_name:
            return {
                "display_name_raw": season_name.group(1).strip(),
                "market_line": float(season_name.group(2)),
                "prop_family": family_hint,
                "market_scope": "season",
                "normalized_name": normalize_name(season_name.group(1)),
            }
    return None


def _money(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def settled_side(result: object, prop_family: str) -> str | None:
    text = str(result or "").strip().lower()
    if text not in {"yes", "no"}:
        return None
    if prop_family in {"anytime_td", "first_td", "team_first_td"}:
        return "Yes" if text == "yes" else "No"
    return "Over" if text == "yes" else "Under"


def extract_market(market: Mapping[str, Any], series_ticker: str | None = None) -> dict[str, Any] | None:
    title = str(market.get("title") or "").strip()
    series = series_ticker or str(market.get("event_ticker") or "").split("-", 1)[0]
    parsed = parse_player_prop_title(title, series)
    if parsed is None:
        # Fall back to yes_sub_title name + series family for season shells.
        family, scope = series_meta(series)
        subtitle = str(market.get("yes_sub_title") or "").strip()
        if family and scope == "season" and subtitle and ":" not in subtitle:
            floor = _money(market.get("floor_strike"))
            line = None
            if floor is not None:
                # Kalshi uses 2999.5 for "3000+".
                line = float(int(floor) + 1) if floor == int(floor) + 0.5 else floor
            m = re.match(r"^(.+?):\s*(\d+(?:\.\d+)?)\+\s*$", subtitle)
            if m:
                parsed = {
                    "display_name_raw": m.group(1).strip(),
                    "market_line": float(m.group(2)),
                    "prop_family": family,
                    "market_scope": scope,
                    "normalized_name": normalize_name(m.group(1)),
                }
            elif line is not None:
                parsed = {
                    "display_name_raw": subtitle,
                    "market_line": line,
                    "prop_family": family,
                    "market_scope": scope,
                    "normalized_name": normalize_name(subtitle),
                }
    if parsed is None:
        return None

    kickoff = market.get("occurrence_datetime") or market.get("expected_expiration_time")
    yes_bid = _money(market.get("yes_bid_dollars") or market.get("yes_bid"))
    yes_ask = _money(market.get("yes_ask_dollars") or market.get("yes_ask"))
    no_bid = _money(market.get("no_bid_dollars") or market.get("no_bid"))
    no_ask = _money(market.get("no_ask_dollars") or market.get("no_ask"))
    last = _money(market.get("last_price_dollars") or market.get("last_price"))
    floor = _money(market.get("floor_strike"))
    line = parsed["market_line"]
    if line is None and floor is not None:
        line = float(int(floor) + 1) if abs(floor - int(floor) - 0.5) < 1e-9 else floor

    return {
        "event_ticker": market.get("event_ticker"),
        "market_ticker": market.get("ticker"),
        "series_ticker": series,
        "question": title,
        "display_name_raw": parsed["display_name_raw"],
        "prop_family": parsed["prop_family"],
        "market_scope": parsed["market_scope"],
        "market_line": line,
        "floor_strike": floor,
        "kickoff_utc": str(kickoff).replace(" ", "T") if kickoff else None,
        "status": market.get("status"),
        "result": market.get("result") or None,
        "settled_side": settled_side(market.get("result"), parsed["prop_family"]),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        "no_bid": no_bid,
        "no_ask": no_ask,
        "last_price": last,
        "volume": _money(market.get("volume_fp") or market.get("volume")),
        "open_time": market.get("open_time"),
        "close_time": market.get("close_time"),
        "rules_primary": market.get("rules_primary"),
        "rules_secondary": market.get("rules_secondary"),
        "strike_type": market.get("strike_type"),
        "training_feature": False,
        "edge_claim_allowed": False,
        "source": "kalshi_public_trade_api",
    }


def join_market_row(
    row: Mapping[str, Any],
    identity_index: Mapping[str, list[dict[str, str]]],
) -> dict[str, Any]:
    out = dict(row)
    joined = join_gsis(str(row["display_name_raw"]), str(row["prop_family"]), identity_index)
    out.update(joined)
    return out
