"""Parse Polymarket Gamma NFL player-prop questions and join to gsis_id."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Mapping

# Position sets used only to break ambiguous display names. Missing position
# never invents a match.
FAMILY_POSITIONS: dict[str, frozenset[str] | None] = {
    "passing_yards": frozenset({"QB"}),
    "passing_tds": frozenset({"QB"}),
    "completions": frozenset({"QB"}),
    "attempts": frozenset({"QB"}),
    "interceptions": frozenset({"QB"}),
    "rushing_yards": frozenset({"RB", "QB", "WR", "FB", "HB"}),
    "rushing_tds": frozenset({"RB", "QB", "WR", "FB", "HB"}),
    "receiving_yards": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receptions": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receiving_tds": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "anytime_td": None,
    "field_goals": frozenset({"K"}),
    "sacks": frozenset({"DE", "DT", "OLB", "LB", "EDGE", "NT", "ILB", "MLB"}),
}

STAT_TO_FAMILY = {
    "passing yards": "passing_yards",
    "passing yard": "passing_yards",
    "rushing yards": "rushing_yards",
    "rushing yard": "rushing_yards",
    "receiving yards": "receiving_yards",
    "receiving yard": "receiving_yards",
    "receptions": "receptions",
    "reception": "receptions",
    "passing tds": "passing_tds",
    "passing td": "passing_tds",
    "passing touchdowns": "passing_tds",
    "passing touchdown": "passing_tds",
    "rushing tds": "rushing_tds",
    "rushing td": "rushing_tds",
    "rushing touchdowns": "rushing_tds",
    "receiving tds": "receiving_tds",
    "receiving td": "receiving_tds",
    "receiving touchdowns": "receiving_tds",
    "completions": "completions",
    "interceptions": "interceptions",
    "sacks": "sacks",
    "field goals": "field_goals",
}

SKIP_TAG = re.compile(
    r"^(nfl|sports|football|all|nfl draft|nfl week \d+|super bowl.*|.+\s+vs\.?\s+.+)$",
    re.I,
)
TEAM_VS = re.compile(r".+\s+vs\.?\s+.+", re.I)
SPREAD_OR_GAME_TOTAL = re.compile(
    r"^(spread:|.+:\s*o/u\s+\d|o/u\s+\d+(?:\.\d+)?\s*$)",
    re.I,
)

OU_RE = re.compile(
    r"^(?P<name>.+?)\s+O/?U\s+(?P<line>\d+(?:\.\d+)?)\s+(?P<stat>"
    r"passing yards|rushing yards|receiving yards|receptions|"
    r"passing tds?|rushing tds?|receiving tds?|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"completions|interceptions|sacks|field goals)\??\s*$",
    re.I,
)
WILL_RECORD_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+record\s+(?P<line>\d+(?:\.\d+)?)\s+(?:or more\s+|\+?\s*)(?P<stat>"
    r"passing yards|rushing yards|receiving yards|receptions|"
    r"passing tds?|rushing tds?|receiving tds?|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"completions|interceptions|sacks)\b",
    re.I,
)
WILL_MAKE_FG_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+make\s+(?P<line>\d+(?:\.\d+)?)\s+or more field goals\b",
    re.I,
)
# Polymarket season ladders: "Will J.K. Dobbins have 874.5+ rushing yards in the 2026-27 NFL regular season?"
WILL_HAVE_SEASON_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+have\s+(?P<line>[\d,]+(?:\.\d+)?)\+?\s+(?P<stat>"
    r"passing yards|rushing yards|receiving yards|receptions|"
    r"passing tds?|rushing tds?|receiving tds?|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"completions|interceptions|sacks|field goals)"
    r"(?:\s+in the\s+\d{4}(?:-\d{2})?\s+NFL regular season)?\??\s*$",
    re.I,
)
# Game ladders sometimes use the same "have N+" wording without "record … or more".
WILL_HAVE_GAME_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+have\s+(?P<line>[\d,]+(?:\.\d+)?)\+?\s+(?P<stat>"
    r"passing yards|rushing yards|receiving yards|receptions|"
    r"passing tds?|rushing tds?|receiving tds?|"
    r"passing touchdowns?|rushing touchdowns?|receiving touchdowns?|"
    r"completions|interceptions|sacks)\b",
    re.I,
)
ANYTIME_TD_COLON_RE = re.compile(
    r"^(?P<name>.+?):\s*Anytime touchdowns?\b",
    re.I,
)
ANYTIME_TD_RE = re.compile(
    r"^Will\s+(?P<name>.+?)\s+(?:score\s+)?(?:an?\s+)?anytime touchdowns?\b",
    re.I,
)
SEASON_RE = re.compile(
    r"^Pro Football:\s+(?P<name>.+?)\s+\d{4}(?:-\d{2})?\s+Regular Season\s+(?P<stat>"
    r"Passing Yards|Rushing Yards|Receiving Yards|Passing TDs|Rushing TDs|Receiving TDs|"
    r"Receptions)\s*$",
    re.I,
)


def _parse_line(raw: str) -> float:
    return float(str(raw).replace(",", "").strip())


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace(".", "").replace("'", "").replace("’", "")
    text = re.sub(r"\b(jr|sr|iii|ii|iv)\b", "", text)
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _family_for_stat(stat: str) -> str | None:
    return STAT_TO_FAMILY.get(stat.lower().strip())


def parse_player_prop_question(question: str) -> dict[str, Any] | None:
    text = (question or "").strip()
    if not text:
        return None
    if TEAM_VS.match(text) and "O/U" not in text.upper() and "record" not in text.lower():
        return None
    if SPREAD_OR_GAME_TOTAL.match(text):
        return None
    lowered = text.lower()
    if "national anthem" in lowered or "draft" in lowered and "yard" not in lowered:
        return None
    # Leader / "any player" props are not named-player O/U fills.
    if lowered.startswith("will any player") or "finish the" in lowered and "most " in lowered:
        return None

    match = OU_RE.match(text)
    scope = "game"
    if match:
        family = _family_for_stat(match.group("stat"))
        if not family:
            return None
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": float(match.group("line")),
            "prop_family": family,
            "market_scope": scope,
        }

    match = WILL_RECORD_RE.match(text)
    if match:
        family = _family_for_stat(match.group("stat"))
        if not family:
            return None
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": float(match.group("line")),
            "prop_family": family,
            "market_scope": scope,
        }

    match = WILL_MAKE_FG_RE.match(text)
    if match:
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": float(match.group("line")),
            "prop_family": "field_goals",
            "market_scope": scope,
        }

    # Season ladders before generic "have N+" so scope is season when season text present.
    match = WILL_HAVE_SEASON_RE.match(text)
    if match and "regular season" in lowered:
        family = _family_for_stat(match.group("stat"))
        if not family:
            return None
        name = match.group("name").strip(" ?")
        if name.lower() in {"any player", "a player"}:
            return None
        return {
            "display_name_raw": name,
            "market_line": _parse_line(match.group("line")),
            "prop_family": family,
            "market_scope": "season",
        }

    match = WILL_HAVE_GAME_RE.match(text)
    if match:
        family = _family_for_stat(match.group("stat"))
        if not family:
            return None
        name = match.group("name").strip(" ?")
        if name.lower() in {"any player", "a player"}:
            return None
        return {
            "display_name_raw": name,
            "market_line": _parse_line(match.group("line")),
            "prop_family": family,
            "market_scope": "game",
        }

    match = ANYTIME_TD_COLON_RE.match(text)
    if match:
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": None,
            "prop_family": "anytime_td",
            "market_scope": scope,
        }

    match = ANYTIME_TD_RE.match(text)
    if match:
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": None,
            "prop_family": "anytime_td",
            "market_scope": scope,
        }

    # Parent event title only — no strike. Prefer ladder children when present.
    match = SEASON_RE.match(text)
    if match:
        family = _family_for_stat(match.group("stat"))
        if not family:
            return None
        return {
            "display_name_raw": match.group("name").strip(" ?"),
            "market_line": None,
            "prop_family": family,
            "market_scope": "season",
        }
    return None


def player_name_from_tags(tags: list[Mapping[str, Any]] | None) -> str | None:
    names: list[str] = []
    for tag in tags or []:
        label = str(tag.get("label") or "").strip()
        if not label or SKIP_TAG.match(label):
            continue
        names.append(label)
    if len(names) == 1:
        return names[0]
    return None


def parse_jsonish(value: Any) -> Any:
    if isinstance(value, (list, dict)) or value is None:
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def extract_markets(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    event_id = str(event.get("id") or "")
    event_slug = str(event.get("slug") or "")
    event_title = str(event.get("title") or "")
    tags = event.get("tags") if isinstance(event.get("tags"), list) else []
    tag_name = player_name_from_tags(tags)
    start_time = event.get("startTime") or event.get("gameStartTime")
    kickoff = None
    markets = event.get("markets") if isinstance(event.get("markets"), list) else []
    if not markets:
        markets = [event]

    nfl_tagged = any(str(tag.get("label") or "").upper() == "NFL" for tag in tags)
    if not nfl_tagged and not event_slug.startswith("nfl-") and "nfl" not in event_title.lower():
        # Keep explicit player-prop questions even if the parent tag list is thin.
        pass

    for market in markets:
        if not isinstance(market, Mapping):
            continue
        question = str(market.get("question") or market.get("groupItemTitle") or event_title)
        parsed = parse_player_prop_question(question)
        if parsed is None:
            continue
        if not parsed.get("display_name_raw") and tag_name:
            parsed["display_name_raw"] = tag_name

        kickoff = market.get("gameStartTime") or start_time or event.get("startTime")
        outcomes = parse_jsonish(market.get("outcomes"))
        prices = parse_jsonish(market.get("outcomePrices"))
        over_price = None
        under_price = None
        yes_price = None
        no_price = None
        settled_side = None
        if isinstance(outcomes, list) and isinstance(prices, list):
            labeled: list[tuple[str, float]] = []
            for outcome, price in zip(outcomes, prices):
                try:
                    number = float(price)
                except (TypeError, ValueError):
                    continue
                labeled.append((str(outcome).strip(), number))
            for label, number in labeled:
                low = label.lower()
                if low == "over":
                    over_price = number
                elif low == "under":
                    under_price = number
                elif low == "yes":
                    yes_price = number
                elif low == "no":
                    no_price = number
            winners = [label for label, number in labeled if number == 1.0]
            if len(winners) == 1:
                settled_side = winners[0]

        rows.append(
            {
                "event_id": event_id,
                "event_slug": event_slug,
                "event_title": event_title,
                "market_id": str(market.get("id") or ""),
                "market_slug": str(market.get("slug") or ""),
                "question": question,
                "display_name_raw": parsed["display_name_raw"],
                "prop_family": parsed["prop_family"],
                "market_scope": str(parsed["market_scope"]).lower(),
                "market_line": parsed["market_line"],
                "kickoff_utc": str(kickoff).replace(" ", "T") if kickoff else None,
                "closed": bool(market.get("closed", event.get("closed"))),
                "over_price": over_price,
                "under_price": under_price,
                "yes_price": yes_price,
                "no_price": no_price,
                "settled_side": settled_side,
                "volume": market.get("volumeNum") or market.get("volume") or event.get("volume"),
                "condition_id": market.get("conditionId"),
                "sports_market_type": market.get("sportsMarketType"),
                "training_feature": False,
                "edge_claim_allowed": False,
                "source": "polymarket_gamma",
            }
        )
    # Only fall back to parent title when no child markets parsed. Parent season
    # titles have no strike — skip null-line parents so the desk does not keep empties.
    if not rows:
        parsed = parse_player_prop_question(event_title)
        if parsed is not None and parsed.get("market_line") is not None:
            rows.append(
                {
                    "event_id": event_id,
                    "event_slug": event_slug,
                    "event_title": event_title,
                    "market_id": str(event.get("id") or ""),
                    "market_slug": event_slug,
                    "question": event_title,
                    "display_name_raw": parsed["display_name_raw"],
                    "prop_family": parsed["prop_family"],
                    "market_scope": str(parsed["market_scope"]).lower(),
                    "market_line": parsed["market_line"],
                    "kickoff_utc": str(start_time).replace(" ", "T") if start_time else None,
                    "closed": bool(event.get("closed")),
                    "over_price": None,
                    "under_price": None,
                    "yes_price": None,
                    "no_price": None,
                    "settled_side": None,
                    "volume": event.get("volume"),
                    "condition_id": None,
                    "sports_market_type": None,
                    "training_feature": False,
                    "edge_claim_allowed": False,
                    "source": "polymarket_gamma",
                }
            )
    return rows


def build_identity_index(rows: list[Mapping[str, Any]]) -> dict[str, list[dict[str, str]]]:
    index: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        player_id = str(row.get("player_id") or "").strip()
        name = str(row.get("display_name") or "").strip()
        if not player_id or not name:
            continue
        key = normalize_name(name)
        if not key:
            continue
        index.setdefault(key, []).append(
            {
                "player_id": player_id,
                "display_name": name,
                "position_registry": str(row.get("position_registry") or ""),
            }
        )
    return index


def join_gsis(
    display_name_raw: str,
    prop_family: str,
    index: Mapping[str, list[dict[str, str]]],
) -> dict[str, Any]:
    key = normalize_name(display_name_raw)
    candidates = list(index.get(key, []))
    # Dedup by gsis.
    unique: dict[str, dict[str, str]] = {}
    for row in candidates:
        unique[row["player_id"]] = row
    candidates = list(unique.values())
    allowed = FAMILY_POSITIONS.get(prop_family)
    if allowed and len(candidates) > 1:
        filtered = [row for row in candidates if row.get("position_registry") in allowed]
        if len(filtered) == 1:
            candidates = filtered
        elif len(filtered) > 1:
            candidates = filtered

    if not candidates:
        return {
            "player_id": None,
            "identity_status": "MISSING_IDENTITY",
            "identity_display_name": None,
            "identity_candidates": 0,
        }
    if len(candidates) > 1:
        return {
            "player_id": None,
            "identity_status": "AMBIGUOUS_IDENTITY",
            "identity_display_name": None,
            "identity_candidates": len(candidates),
        }
    hit = candidates[0]
    return {
        "player_id": hit["player_id"],
        "identity_status": "JOINED",
        "identity_display_name": hit["display_name"],
        "identity_candidates": 1,
    }
