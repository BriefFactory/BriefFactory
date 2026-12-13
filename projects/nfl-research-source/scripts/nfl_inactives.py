"""Parse NFL.com inactive-report articles. Listed inactive is not starter truth."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from gamma_player_props import join_gsis

TEAM_NICK_TO_ABBR = {
    "CARDINALS": "ARI",
    "FALCONS": "ATL",
    "RAVENS": "BAL",
    "BILLS": "BUF",
    "PANTHERS": "CAR",
    "BEARS": "CHI",
    "BENGALS": "CIN",
    "BROWNS": "CLE",
    "COWBOYS": "DAL",
    "BRONCOS": "DEN",
    "LIONS": "DET",
    "PACKERS": "GB",
    "TEXANS": "HOU",
    "COLTS": "IND",
    "JAGUARS": "JAX",
    "CHIEFS": "KC",
    "RAIDERS": "LV",
    "CHARGERS": "LAC",
    "RAMS": "LA",
    "DOLPHINS": "MIA",
    "VIKINGS": "MIN",
    "PATRIOTS": "NE",
    "SAINTS": "NO",
    "GIANTS": "NYG",
    "JETS": "NYJ",
    "EAGLES": "PHI",
    "STEELERS": "PIT",
    "49ERS": "SF",
    "NINERS": "SF",
    "SEAHAWKS": "SEA",
    "BUCCANEERS": "TB",
    "BUCS": "TB",
    "TITANS": "TEN",
    "COMMANDERS": "WAS",
}

BLOCK_RE = re.compile(r"<h3>(.*?)</h3>\s*<ul>(.*?)</ul>", re.I | re.S)
LI_RE = re.compile(r"<li>(.*?)</li>", re.I | re.S)
LDJSON_RE = re.compile(
    r'<script type="application/ld\+json">(.*?)</script>',
    re.I | re.S,
)
POS_ABBR = frozenset(
    {
        "QB", "RB", "FB", "HB", "WR", "TE", "OL", "OT", "OG", "C", "T", "G",
        "DL", "DE", "DT", "NT", "EDGE", "LB", "ILB", "OLB", "MLB",
        "CB", "S", "FS", "SS", "DB", "K", "P", "LS",
    }
)

# Sunday packages drop morning-of. Do not stretch this into next week's slate.
PREGAME_WINDOW = timedelta(hours=48)


def parse_ldjson_dates(html: str) -> dict[str, str | None]:
    published = None
    modified = None
    headline = None
    for match in LDJSON_RE.finditer(html):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("@type") != "NewsArticle":
            continue
        published = payload.get("datePublished")
        modified = payload.get("dateModified")
        headline = payload.get("headline")
        break
    return {
        "date_published": str(published) if published else None,
        "date_modified": str(modified) if modified else None,
        "headline": str(headline) if headline else None,
    }


def _team_abbr(label: str) -> str | None:
    key = re.sub(r"[^A-Z0-9]", "", label.upper())
    return TEAM_NICK_TO_ABBR.get(key) or TEAM_NICK_TO_ABBR.get(label.upper())


def _valid_pos(pos: str) -> bool:
    token = pos.upper().strip()
    if token in POS_ABBR:
        return True
    parts = [part.strip() for part in token.split("/") if part.strip()]
    return bool(parts) and all(part in POS_ABBR for part in parts)


def _family_for_position(position: str) -> str:
    primary = position.split("/", 1)[0].upper()
    if primary == "QB":
        return "passing_yards"
    if primary in {"RB", "FB", "HB"}:
        return "rushing_yards"
    if primary in {"WR", "TE"}:
        return "receiving_yards"
    if primary == "K":
        return "field_goals"
    return "anytime_td"


def parse_inactive_items(html: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for block in BLOCK_RE.finditer(html):
        heading = re.sub(r"<[^>]+>", " ", block.group(1))
        heading = re.sub(r"\s+", " ", heading).strip()
        abbr = _team_abbr(heading)
        if abbr is None:
            continue
        for item in LI_RE.finditer(block.group(2)):
            text = re.sub(r"<[^>]+>", " ", item.group(1))
            text = text.replace("\ufeff", " ")
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            parts = text.split(" ", 1)
            if len(parts) != 2:
                continue
            pos, name = parts[0].strip().upper(), parts[1].strip()
            name = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()
            name = re.sub(r"\s+", " ", name.replace("\ufeff", " ")).strip()
            if not _valid_pos(pos) or not name:
                continue
            rows.append(
                {
                    "team": abbr,
                    "position": pos,
                    "display_name_raw": name,
                }
            )
    return rows


def parse_inactive_article(html: str, url: str) -> dict[str, Any]:
    meta = parse_ldjson_dates(html)
    items = parse_inactive_items(html)
    return {
        "url": url,
        "date_published": meta["date_published"],
        "date_modified": meta["date_modified"],
        "headline": meta["headline"],
        "items": items,
        "item_count": len(items),
        "usable_as_pregame_starter": False,
    }


def join_inactive_items(
    items: list[dict[str, str]],
    identity_index: dict[str, list[dict[str, str]]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items:
        family = _family_for_position(item["position"])
        joined = join_gsis(item["display_name_raw"], family, identity_index)
        row = dict(item)
        row.update(joined)
        out.append(row)
    return out


def parse_utc(value: object) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, datetime):
        parsed = value
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None
    text = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def apply_pregame_inactives(
    forecast: pd.DataFrame,
    inactives: pd.DataFrame,
    window: timedelta = PREGAME_WINDOW,
) -> pd.DataFrame:
    """Void a guess only when the player is listed inactive before kickoff.

    Not being on the list does not mean they start.
    """
    work = forecast.copy()
    if "void_reason" not in work.columns:
        work["void_reason"] = pd.NA
    if "inactive_as_of_utc" not in work.columns:
        work["inactive_as_of_utc"] = pd.NA
    if inactives is None or inactives.empty or work.empty:
        return work

    joined = inactives.copy()
    if "identity_status" in joined.columns:
        joined = joined.loc[joined["identity_status"] == "JOINED"].copy()
    joined = joined.loc[joined["player_id"].notna()].copy()
    if joined.empty:
        return work

    left = work.reset_index(drop=False).rename(columns={"index": "_row"})
    left["_kick"] = pd.to_datetime(left["kickoff_utc"], utc=True, errors="coerce")
    right = joined[["player_id", "date_published"]].copy()
    if "team" in joined.columns:
        right["team_ina"] = joined["team"]
    else:
        right["team_ina"] = pd.NA
    if "source_url" in joined.columns:
        right["source_url"] = joined["source_url"]
    right["_pub"] = pd.to_datetime(right["date_published"], utc=True, errors="coerce")
    merged = left.merge(right, on="player_id", how="left")
    ok = merged["_pub"].notna() & merged["_kick"].notna()
    ok &= merged["_pub"] < merged["_kick"]
    delta = merged["_kick"] - merged["_pub"]
    ok &= delta.le(window) & delta.ge(pd.Timedelta(0))
    if "team" in merged.columns:
        team_ok = merged["team_ina"].isna() | (merged["team"].astype("string") == merged["team_ina"].astype("string"))
        ok &= team_ok
    hits = merged.loc[ok].copy()
    if hits.empty:
        return work
    hits = hits.sort_values("_pub")
    latest = hits.groupby("_row", sort=False).tail(1)
    work.loc[latest["_row"].to_numpy(), "baseline_status"] = "INACTIVE"
    work.loc[latest["_row"].to_numpy(), "void_reason"] = "listed_inactive_before_kickoff"
    published = pd.to_datetime(latest["date_published"], utc=True, errors="coerce")
    work.loc[latest["_row"].to_numpy(), "inactive_as_of_utc"] = published.dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()
    return work


def robots_news_status(robots_body: str) -> str:
    """Line-based check. Substring 'Disallow: /' is not a blanket ban."""
    in_star = False
    for raw in robots_body.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith("user-agent:"):
            agent = line.split(":", 1)[1].strip()
            in_star = agent == "*"
            continue
        if not in_star:
            continue
        if lowered.startswith("disallow:"):
            path = line.split(":", 1)[1].strip()
            if path in {"/news", "/news/"} or path == "/":
                return "disallowed"
        if lowered.startswith("allow:"):
            path = line.split(":", 1)[1].strip()
            if path.startswith("/news"):
                return "allowed"
    return "allowed"
