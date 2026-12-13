"""Parse public OurLads NFL depth charts. Listed rank is not starter truth."""

from __future__ import annotations

import html
import re
from typing import Any

from gamma_player_props import join_gsis

OURLADS_TEAM_TO_ABBR = {
    "ARZ": "ARI",
    "RAM": "LA",
    "LAR": "LA",
}

POS_COLLAPSE = {
    "LWR": "WR",
    "RWR": "WR",
    "SWR": "WR",
    "WR": "WR",
    "PK": "K",
    "K": "K",
    "QB": "QB",
    "RB": "RB",
    "FB": "FB",
    "HB": "RB",
    "TE": "TE",
}

WATCH_POS = frozenset({"QB", "RB", "FB", "WR", "TE", "K"})
HEADER_RE = re.compile(
    r"<h2\s+Class='([A-Z]{2,3})'>([^<]+?)\s*<small>Updated:\s*([^<]+)</small></h2>",
    re.I,
)
ROW_RE = re.compile(
    r"<tr class='row-dc-(?:wht|grey)'><td><b>([A-Z]{2,3})</b></td><td>([A-Z]{1,5})</td>(.*?)</tr>",
    re.I | re.S,
)
PAIR_RE = re.compile(
    r"<td>([^<]*)</td>\s*<td><a href='([^']+)'[^>]*>([^<]*)</a></td>",
    re.I,
)
TRAILING_CODE = re.compile(
    r"\s+(?:\d{2}/\d+|[UTWP]/[A-Za-z]{2,4}|CC/[A-Za-z]{2,4}|SF\d{2}|CF\d{2}|FA|CC)\s*$",
    re.I,
)


def canonical_team(code: str) -> str:
    raw = (code or "").strip().upper()
    return OURLADS_TEAM_TO_ABBR.get(raw, raw)


def collapse_pos(raw: str) -> str:
    token = (raw or "").strip().upper()
    return POS_COLLAPSE.get(token, token)


def family_for_pos(pos_abb: str) -> str:
    if pos_abb == "QB":
        return "passing_yards"
    if pos_abb in {"RB", "FB", "HB"}:
        return "rushing_yards"
    if pos_abb in {"WR", "TE"}:
        return "receiving_yards"
    if pos_abb == "K":
        return "field_goals"
    return "anytime_td"


def display_name_from_ourlads(raw: str) -> str:
    text = html.unescape(re.sub(r"\s+", " ", (raw or "").strip()))
    if not text:
        return ""
    text = TRAILING_CODE.sub("", text).strip()
    if "," not in text:
        return text.title() if text.isupper() else text
    last, first = [part.strip() for part in text.split(",", 1)]
    if not first:
        return last
    if last.isupper() and first.isupper():
        return f"{first.title()} {last.title()}".replace("Jr.", "Jr.").replace("Sr.", "Sr.")
    return f"{first} {last}".strip()


def robots_depth_status(robots_body: str) -> str:
    in_star = False
    for raw in robots_body.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("user-agent:"):
            in_star = line.split(":", 1)[1].strip() == "*"
            continue
        if not in_star:
            continue
        if lowered.startswith("disallow:"):
            path = line.split(":", 1)[1].strip()
            if path == "/" or path.startswith("/nfldepthcharts"):
                return "disallowed"
    return "allowed"


def parse_team_updates(html_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for match in HEADER_RE.finditer(html_text):
        out[canonical_team(match.group(1))] = match.group(3).strip()
    return out


def parse_depth_rows(html_text: str) -> list[dict[str, Any]]:
    updates = parse_team_updates(html_text)
    rows: list[dict[str, Any]] = []
    for match in ROW_RE.finditer(html_text):
        team = canonical_team(match.group(1))
        pos_slot = match.group(2).strip().upper()
        pos_abb = collapse_pos(pos_slot)
        pairs = PAIR_RE.findall(match.group(3))
        for rank, (jersey, href, label) in enumerate(pairs, start=1):
            name = display_name_from_ourlads(label)
            if not name:
                continue
            player_href = html.unescape(href).strip()
            ourlads_player_id = None
            id_match = re.search(r"/player/(\d+)/?", player_href)
            if id_match and id_match.group(1) != "0":
                ourlads_player_id = id_match.group(1)
            rows.append(
                {
                    "team": team,
                    "pos_slot": pos_slot,
                    "pos_abb": pos_abb,
                    "listed_rank": rank,
                    "jersey": (jersey or "").strip() or None,
                    "display_name_raw": html.unescape(label).strip(),
                    "player_name": name,
                    "ourlads_player_id": ourlads_player_id,
                    "source_updated_text": updates.get(team),
                    "usable_as_pregame_starter": False,
                    "source": "ourlads_depth_charts",
                }
            )
    return rows


def join_depth_rows(
    rows: list[dict[str, Any]],
    identity_index: dict[str, list[dict[str, str]]],
    *,
    current_teams: dict[str, str] | None = None,
    prior_teams: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Join OurLads names to gsis_id.

    Fail closed when the joined player_id's *current* roster team (active 53)
    disagrees with the chart team. Do **not** use prior-season outcomes teams —
    that voids legitimate offseason movers (Doubs NE, Brown NE, Tua ATL, …).

    ``prior_teams`` is accepted only as a deprecated alias for ``current_teams``.
    """
    out: list[dict[str, Any]] = []
    current = current_teams if current_teams is not None else (prior_teams or {})
    for row in rows:
        family = family_for_pos(str(row["pos_abb"]))
        joined = join_gsis(str(row["player_name"]), family, identity_index)
        item = dict(row)
        item["player_id"] = joined.get("player_id")
        item["identity_status"] = joined.get("identity_status")
        item["identity_ok"] = joined.get("identity_status") == "JOINED"
        item["identity_display_name"] = joined.get("identity_display_name")
        chart_team = str(row.get("team") or "").strip().upper()
        pid = item.get("player_id")
        if pid and chart_team and current:
            roster_team = current.get(str(pid))
            if roster_team and roster_team != chart_team:
                # Name matched a player who is currently rostered elsewhere.
                item["identity_status"] = "TEAM_MISMATCH"
                item["identity_ok"] = False
                item["roster_team"] = roster_team
        out.append(item)
    return out
