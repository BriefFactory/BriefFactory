"""Polymarket US (api.polymarket.us) — CFTC DCM, separate from global Gamma.

D-051: desk/archive may use Polymarket US only. Global polymarket.com / Gamma
is research/taxonomy only and must not feed paper fills.

Auth: POLYMARKET_KEY_ID + POLYMARKET_SECRET_KEY (Ed25519 from polymarket.us/developer).
Optional SDK: `pip install polymarket-us`.

US sports props are **not** Gamma-shaped. Prefer structured fields:
- game: sportsMarketType=football_player_*, line, metadata.playerName
- season O/U + ladders: marketType=futures, line embedded in title, family from event slug
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from gamma_player_props import parse_player_prop_question  # fallback only

POLYMARKET_US_BASE = "https://api.polymarket.us"
ENV_KEY_ID = "POLYMARKET_KEY_ID"
ENV_SECRET = "POLYMARKET_SECRET_KEY"
ENV_KEY_ID_ALIASES = (ENV_KEY_ID, "POLYMARKET_US_KEY_ID")
ENV_SECRET_ALIASES = (ENV_SECRET, "POLYMARKET_US_SECRET")

# US sportsMarketType → lane prop_family (game props).
FOOTBALL_PLAYER_FAMILY: dict[str, str] = {
    "football_player_passing_yards": "passing_yards",
    "football_player_rushing_yards": "rushing_yards",
    "football_player_receiving_yards": "receiving_yards",
    "football_player_passing_touchdowns": "passing_tds",
    "football_player_touchdowns": "anytime_td",
    "football_player_receptions": "receptions",
    "football_player_passing_attempts": "attempts",
    "football_player_passing_completions": "completions",
    "football_player_fantasy_points_ppr": "fantasy_points_ppr",
    "football_player_rushing_attempts": "rushing_attempts",
    "football_player_scrimmage_yards": "scrimmage_yards",
    "football_player_interceptions_thrown": "interceptions",
    "football_player_first_touchdown": "first_td",
    "football_player_team_first_touchdown": "team_first_td",
    "football_player_longest_reception": "longest_reception",
    "football_player_longest_rush": "longest_rush",
    "football_player_most_receiving_yards": "most_receiving_yards",
    "football_player_most_rushing_yards": "most_rushing_yards",
    "football_player_most_passing_yards": "most_passing_yards",
}

# Event-slug family codes (season O/U + ladders).
SLUG_FAMILY: dict[str, str] = {
    "passyds": "passing_yards",
    "passtds": "passing_tds",
    "rushyds": "rushing_yards",
    "rushtds": "rushing_tds",
    "recyds": "receiving_yards",
    "rectds": "receiving_tds",
    "rec": "receptions",
}

GAME_EVENT_SLUG_RE = re.compile(
    r"^nfl-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}$",
    re.I,
)
SEASON_OU_EVENT_RE = re.compile(
    r"^nfl-(?P<code>passyds|passtds|rushyds|rushtds|recyds|rectds|rec)-ou-\d{4}-\d{2}-\d{2}$",
    re.I,
)
SEASON_LADDER_EVENT_RE = re.compile(
    r"^nfl-(?P<code>passyds|passtds|rushyds|rushtds|recyds|rectds|rec)"
    r"-\d{4}-\d{2}-\d{2}-[a-z0-9]+$",
    re.I,
)
# "Aaron Rodgers 3149.5+" or "A.J. Brown 7.5+"
TITLE_PLAYER_LINE_RE = re.compile(
    r"^(?P<name>.+?)\s+(?P<line>[\d,]+(?:\.\d+)?)\+\s*$",
    re.I,
)
# "4,000.5+ Passing Yards" (player on event / metadata)
TITLE_LINE_STAT_RE = re.compile(
    r"^(?P<line>[\d,]+(?:\.\d+)?)\+\s*(?:Passing Yards|Rushing Yards|Receiving Yards|"
    r"Passing TDs?|Rushing TDs?|Receiving TDs?|Receptions)?\s*$",
    re.I,
)
# Derive game event slug from market slug like astatc-nfl-sf-lar-2026-09-10-pyd-...
MARKET_GAME_SLUG_RE = re.compile(
    r"(?:^|-)(?P<event>nfl-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2})(?:-|$)",
    re.I,
)


def load_lane_dotenv(root: Path | None = None) -> Path | None:
    """Deprecated alias — prefer polymarket_us_creds.load_polymarket_us_creds."""
    from polymarket_us_creds import _parse_env_file

    path = (Path(root) / ".env") if root is not None else Path(__file__).resolve().parents[1] / ".env"
    values = _parse_env_file(path)
    for key, value in values.items():
        if key not in os.environ:
            os.environ[key] = value
    return path if path.is_file() else None


def us_credentials() -> tuple[str, str] | None:
    from polymarket_us_creds import load_polymarket_us_creds

    return load_polymarket_us_creds(required=False)

def _money(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("value")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_line(raw: object) -> float | None:
    if raw is None:
        return None
    try:
        return float(str(raw).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _metadata(raw: Mapping[str, Any]) -> dict[str, Any]:
    md = raw.get("metadata")
    if isinstance(md, Mapping):
        return dict(md)
    if isinstance(md, str) and md.strip():
        try:
            parsed = json.loads(md)
            return dict(parsed) if isinstance(parsed, Mapping) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _yes_price(raw: Mapping[str, Any]) -> float | None:
    """Yes/Over price — prefer marketSides.long, then outcomes alignment."""
    sides = raw.get("marketSides")
    if isinstance(sides, list):
        for side in sides:
            if isinstance(side, Mapping) and side.get("long") is True:
                price = _money(side.get("quote") or side.get("price") or side.get("yesPrice"))
                if price is not None:
                    return price

    outcomes = raw.get("outcomes")
    prices = raw.get("outcomePrices")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except json.JSONDecodeError:
            outcomes = None
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except json.JSONDecodeError:
            prices = None
    if isinstance(outcomes, list) and isinstance(prices, list) and outcomes and prices:
        for i, label in enumerate(outcomes):
            if str(label).lower() in {"yes", "over"} and i < len(prices):
                return _money(prices[i])
        # Default first price when labels missing / unordered
        return _money(prices[0])

    return _money(raw.get("yesPrice") or raw.get("yes_price") or raw.get("lastPrice"))


def _family_from_event_slug(event_slug: str) -> str | None:
    for pattern in (SEASON_OU_EVENT_RE, SEASON_LADDER_EVENT_RE):
        match = pattern.match(event_slug or "")
        if match:
            return SLUG_FAMILY.get(match.group("code").lower())
    return None


def is_nfl_player_prop_event_slug(slug: str) -> bool:
    """True for NFL game cards, season O/U boards, and named-player season ladders."""
    s = (slug or "").strip()
    if GAME_EVENT_SLUG_RE.match(s):
        return True
    if SEASON_OU_EVENT_RE.match(s) or SEASON_LADDER_EVENT_RE.match(s):
        return True
    return False


def event_slug_from_market(raw: Mapping[str, Any], event: Mapping[str, Any] | None = None) -> str:
    if event:
        slug = str(event.get("slug") or "")
        if slug:
            return slug
    for key in ("eventSlug", "event_slug"):
        if raw.get(key):
            return str(raw.get(key))
    market_slug = str(raw.get("slug") or "")
    match = MARKET_GAME_SLUG_RE.search(market_slug)
    if match:
        return match.group("event").lower()
    return ""


def normalize_us_market(
    raw: Mapping[str, Any],
    *,
    event: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Map a Polymarket US market (+ optional parent event) into lane desk columns."""
    meta = _metadata(raw)
    slug = str(raw.get("slug") or raw.get("marketSlug") or "")
    event_slug = event_slug_from_market(raw, event)
    event_title = str((event or {}).get("title") or (event or {}).get("name") or event_slug)
    question = str(raw.get("question") or raw.get("title") or slug)
    title = str(raw.get("title") or "")
    smt = str(raw.get("sportsMarketType") or "")
    market_type = str(raw.get("marketType") or "").lower()

    display_name = str(
        meta.get("playerName")
        or meta.get("player_name")
        or ""
    ).strip()
    family: str | None = None
    scope: str | None = None
    line = _parse_line(raw.get("line"))

    # --- Game player props (structured) ---
    if smt in FOOTBALL_PLAYER_FAMILY:
        family = FOOTBALL_PLAYER_FAMILY[smt]
        scope = "game"
        if not display_name:
            m_title = TITLE_PLAYER_LINE_RE.match(title or "")
            if m_title:
                display_name = m_title.group("name").strip()
            elif title:
                # "Puka Nacua 140+ receiving yards" / bare "Brock Purdy"
                display_name = re.sub(r"\s+\d[\d,]*(?:\.\d+)?\+.*$", "", title).strip() or title
        if family == "anytime_td" and line is None:
            line = 0.5  # binary yes = scores a TD
        if family in {"first_td", "team_first_td"} and line is None:
            line = 0.5
        if family.startswith("most_") and line is None:
            line = 0.5

    # --- Season futures O/U + ladders ---
    elif market_type == "futures" or smt in {"futures", "SPORTS_MARKET_TYPE_FUTURE"}:
        family = _family_from_event_slug(event_slug)
        if family is None:
            # Question like "Regular Season Passing Yards O/U"
            qlow = question.lower()
            for needle, fam in (
                ("passing yards", "passing_yards"),
                ("passing tds", "passing_tds"),
                ("passing touchdowns", "passing_tds"),
                ("rushing yards", "rushing_yards"),
                ("rushing tds", "rushing_tds"),
                ("rushing touchdowns", "rushing_tds"),
                ("receiving yards", "receiving_yards"),
                ("receiving tds", "receiving_tds"),
                ("receiving touchdowns", "receiving_tds"),
                ("receptions", "receptions"),
            ):
                if needle in qlow:
                    family = fam
                    break
        if family is None or not (meta.get("playerName") or display_name):
            # Not a named-player season prop (team wins, awards, etc.)
            parsed = parse_player_prop_question(question)
            if parsed is None:
                return None
            family = str(parsed["prop_family"])
            scope = str(parsed["market_scope"]).lower()
            display_name = str(parsed["display_name_raw"])
            line = parsed.get("market_line") if line is None else line
        else:
            scope = "season"
            if not display_name:
                display_name = str(meta.get("playerName") or "").strip()
            if line is None:
                m_title = TITLE_PLAYER_LINE_RE.match(title)
                if m_title:
                    # Season O/U board: title is "Player Line+"
                    if not display_name:
                        display_name = m_title.group("name").strip()
                    line = _parse_line(m_title.group("line"))
                else:
                    m_line = TITLE_LINE_STAT_RE.match(title)
                    if m_line:
                        line = _parse_line(m_line.group("line"))
            if not display_name:
                return None

    else:
        # Last resort: Gamma-style question parse
        parsed = parse_player_prop_question(question)
        if parsed is None:
            for alt_key in ("subtitle", "description", "title"):
                alt = raw.get(alt_key)
                if alt:
                    parsed = parse_player_prop_question(str(alt))
                    if parsed is not None:
                        question = str(alt)
                        break
        if parsed is None or parsed.get("market_line") is None:
            return None
        display_name = str(parsed["display_name_raw"])
        family = str(parsed["prop_family"])
        scope = str(parsed["market_scope"]).lower()
        line = parsed.get("market_line")

    if not display_name or not family or line is None:
        return None
    # Scoring two or three touchdowns is not the binary anytime-TD event.
    if scope=='game' and family=='anytime_td' and line not in {0.5,1.0}:
        return None

    # Structured game threshold must agree with the contract's threshold identity.
    threshold = re.search(r'-gte(\d+(?:pt\d+)?)$', slug)
    if scope == 'game' and threshold and float(threshold[1].replace('pt','.')) != line:
        return None

    yes = _yes_price(raw)
    bid = _money(raw.get("bestBidQuote") or raw.get("yesBid") or raw.get("bestBid"))
    ask = _money(raw.get("bestAskQuote") or raw.get("yesAsk") or raw.get("bestAsk"))
    closed = bool(
        raw.get("closed")
        or raw.get("isClosed")
        or str(raw.get("status") or "").lower() in {"closed", "resolved", "settled"}
    )
    kickoff = (
        raw.get("gameStartTime")
        or (event or {}).get("startTime")
        or (event or {}).get("startDate")
        or raw.get("startTime")
    )

    return {
        "event_id": str((event or {}).get("id") or raw.get("eventId") or ""),
        "event_slug": event_slug,
        "event_title": event_title,
        "market_id": str(raw.get("id") or slug),
        "market_slug": slug,
        "market_ticker": slug or str(raw.get("id") or ""),
        "question": question,
        "rules_primary": str(raw.get('description') or question),
        "display_name_raw": display_name,
        "prop_family": family,
        "market_scope": scope or "game",
        "market_line": float(line),
        "kickoff_utc": kickoff,
        "closed": closed,
        "over_price": yes,
        "under_price": (1.0 - yes) if yes is not None else None,
        "yes_price": yes,
        "no_price": (1.0 - yes) if yes is not None else None,
        "yes_bid": bid,
        "yes_ask": ask,
        "settled_side": None,
        "volume": raw.get("volume") or raw.get("volumeNum"),
        "condition_id": raw.get("conditionId"),
        "sports_market_type": smt or market_type,
        "us_player_id": meta.get("playerId"),
        "us_player_abbreviation": meta.get("playerAbbreviation"),
        "training_feature": False,
        "edge_claim_allowed": False,
        "source": "polymarket_us",
        "venue_region": "US",
        "paper_url": f"https://polymarket.us/event/{event_slug}" if event_slug else "https://polymarket.us",
    }


def looks_like_nfl_player_prop(row: Mapping[str, Any]) -> bool:
    if row.get("prop_family") and row.get("display_name_raw") and row.get("market_line") is not None:
        slug = f"{row.get('event_slug') or ''} {row.get('market_slug') or ''}".lower()
        if "nfl" in slug:
            return True
        smt = str(row.get("sports_market_type") or "")
        if smt.startswith("football_player"):
            return True
    q = f"{row.get('question') or ''} {row.get('event_title') or ''} {row.get('market_slug') or ''}".lower()
    if "nfl" in q or "pro football" in q or "football" in q:
        return True
    return bool(re.search(r"\b(passing|rushing|receiving|receptions|touchdown|yards)\b", q))
