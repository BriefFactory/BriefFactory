"""Capture public NFL.com inactive-report articles into Lane 06.

Sunday packages cover Sunday games only. Thursday / Monday need matchup articles.
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from nfl_inactives import robots_news_status  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
ROBOTS_URL = "https://www.nfl.com/robots.txt"
NFL_NEWS = "https://www.nfl.com/news"

# Proven Sunday packages. Thursday/Monday games need their own articles.
KNOWN_SUNDAY_URLS = (
    "https://www.nfl.com/news/inactive-reports-for-sunday-s-week-1-games-of-2026-nfl-season",
    "https://www.nfl.com/news/inactive-reports-for-sunday-s-week-1-games-of-2025-nfl-season",
    "https://www.nfl.com/news/nfl-week-2-inactives-players-ruled-out-for-sunday-s-13-games",
    "https://www.nfl.com/news/nfl-week-9-inactives-players-ruled-out-for-sunday-s-12-games",
    "https://www.nfl.com/news/nfl-week-10-inactives-players-ruled-out-for-sunday-s-12-games",
    "https://www.nfl.com/news/nfl-week-11-inactives-players-ruled-out-for-sunday-s-13-games",
    "https://www.nfl.com/news/nfl-week-12-inactives-players-ruled-out-for-sunday-s-12-games",
    "https://www.nfl.com/news/nfl-week-13-inactives-players-ruled-out-for-sunday-s-11-games",
    "https://www.nfl.com/news/nfl-week-15-inactives-players-ruled-out-for-sunday-s-14-games",
    "https://www.nfl.com/news/nfl-week-16-inactives-players-ruled-out-for-sunday-s-12-games",
    "https://www.nfl.com/news/nfl-week-17-inactives-players-ruled-out-for-sunday-s-10-games",
)

# Matchup articles (away-at-home). Same slugs often update year-to-year when NFL.com republishes.
KNOWN_MIDWEEK_URLS = (
    "https://www.nfl.com/news/week-1-thursday-inactives-dallas-cowboys-at-philadelphia-eagles",
    "https://www.nfl.com/news/week-1-monday-inactives-minnesota-vikings-at-chicago-bears",
    "https://www.nfl.com/news/cowboys-vs-eagles-week-1-inactives-players-ruled-out-for-thursday-s-game",
    "https://www.nfl.com/news/vikings-vs-bears-week-1-inactives-players-ruled-out-for-monday-s-game",
)

# (week, day, away_slug, home_slug) — used to generate URL candidates when NFL.com publishes.
# Slugs are city-nick hyphenated (dallas-cowboys) for at-style, or nick-only for vs-style.
KNOWN_MIDWEEK_MATCHUPS: dict[int, list[tuple[str, str, str]]] = {
    1: [
        ("thursday", "dallas-cowboys", "philadelphia-eagles"),
        ("monday", "minnesota-vikings", "chicago-bears"),
    ],
}

CURRENT_SEASON = 2026
SLATES = frozenset({"sunday", "thursday", "monday", "all"})


def http_get(url: str, timeout: int = 45) -> tuple[bytes, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), int(response.status)
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp else b""
        return body, int(exc.code)


def slug_from_url(url: str) -> str:
    path = urllib.parse.urlparse(url).path.rstrip("/")
    return path.rsplit("/", 1)[-1] or "article"


def _week_from_url(url: str) -> int | None:
    match = re.search(r"week-(\d+)", url.lower())
    return int(match.group(1)) if match else None


def _url_matches_week(url: str, week: int) -> bool:
    return _week_from_url(url) == week


def _url_season(url: str) -> int | None:
    match = re.search(r"(20\d{2})-nfl-season", url.lower())
    return int(match.group(1)) if match else None


def _url_slate_kind(url: str) -> str:
    low = url.lower()
    if "thursday" in low:
        return "thursday"
    if "monday" in low:
        return "monday"
    return "sunday"


def _nick_only(team_slug: str) -> str:
    # dallas-cowboys -> cowboys; philadelphia-eagles -> eagles
    parts = team_slug.split("-")
    return parts[-1] if parts else team_slug


def midweek_urls_for_matchup(week: int, day: str, away: str, home: str) -> list[str]:
    day = day.lower()
    nick_away, nick_home = _nick_only(away), _nick_only(home)
    return [
        f"{NFL_NEWS}/week-{week}-{day}-inactives-{away}-at-{home}",
        f"{NFL_NEWS}/{nick_away}-vs-{nick_home}-week-{week}-inactives-players-ruled-out-for-{day}-s-game",
        f"{NFL_NEWS}/{away}-vs-{home}-week-{week}-inactives-players-ruled-out-for-{day}-s-game",
    ]


def candidate_urls(
    weeks: list[int],
    *,
    season: int = CURRENT_SEASON,
    include_prior_season: bool = False,
    slate: str = "all",
    extra_urls: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return (url, slate_kind) candidates for the requested slate."""
    week_set = set(weeks)
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    seasons_ok = {season}
    if include_prior_season:
        seasons_ok.add(season - 1)
    want = {"sunday", "thursday", "monday"} if slate == "all" else {slate}

    def _add(url: str, kind: str | None = None) -> None:
        kind = kind or _url_slate_kind(url)
        if kind not in want:
            return
        if url not in seen:
            seen.add(url)
            out.append((url, kind))

    if "sunday" in want:
        for url in KNOWN_SUNDAY_URLS:
            if not any(_url_matches_week(url, w) for w in week_set):
                continue
            url_season = _url_season(url)
            if url_season is not None and url_season not in seasons_ok:
                continue
            _add(url, "sunday")

        for week in weeks:
            if week == 1:
                for yr in sorted(seasons_ok, reverse=True):
                    _add(
                        f"{NFL_NEWS}/inactive-reports-for-sunday-s-week-1-games-of-{yr}-nfl-season",
                        "sunday",
                    )
                continue
            for games in (13, 12, 14, 11, 10, 15, 16, 9):
                _add(
                    f"{NFL_NEWS}/nfl-week-{week}-inactives-players-ruled-out-for-sunday-s-{games}-games",
                    "sunday",
                )

    if want & {"thursday", "monday"}:
        for url in KNOWN_MIDWEEK_URLS:
            if not any(_url_matches_week(url, w) for w in week_set):
                continue
            _add(url, _url_slate_kind(url))

        for week in weeks:
            for day, away, home in KNOWN_MIDWEEK_MATCHUPS.get(week, []):
                if day not in want:
                    continue
                for url in midweek_urls_for_matchup(week, day, away, home):
                    _add(url, day)

    for url in extra_urls or []:
        cleaned = url.strip()
        if cleaned:
            _add(cleaned)

    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture NFL.com Sunday + midweek inactive articles"
    )
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument(
        "--weeks",
        nargs="+",
        type=int,
        default=None,
        help="NFL weeks to probe (default: 1–18). Prefer --week for Sunday morning.",
    )
    parser.add_argument(
        "--week",
        type=int,
        default=None,
        help="Focus capture on one week (Sunday morning path). Overrides --weeks.",
    )
    parser.add_argument("--pause", type=float, default=0.35)
    parser.add_argument("--robots-override", action="store_true")
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 when robots blocks or no HTTP 200 articles yet (ops-friendly).",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=CURRENT_SEASON,
        help=f"NFL season year for week-1 URLs (default {CURRENT_SEASON}).",
    )
    parser.add_argument(
        "--include-prior-season",
        action="store_true",
        help="Also fetch prior-season week-1 articles (research only; off by default).",
    )
    parser.add_argument(
        "--slate",
        choices=sorted(SLATES),
        default="all",
        help="sunday | thursday | monday | all (default all: Sunday package + Thu/Mon matchups).",
    )
    parser.add_argument(
        "--extra-url",
        action="append",
        default=[],
        help="Extra NFL.com news URL to probe (repeatable).",
    )
    args = parser.parse_args()
    weeks = [args.week] if args.week is not None else (args.weeks or list(range(1, 19)))

    root = args.root.resolve()
    assert_not_lane05_path(root)
    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    capture_root = root / "data" / "raw" / "nfl-inactives" / stamp
    articles_dir = capture_root / "articles"
    assert_lane06_write_allowed(capture_root / "manifest.json", root=root)
    capture_root.mkdir(parents=True, exist_ok=True)
    articles_dir.mkdir(parents=True, exist_ok=True)

    robots_body, robots_http = http_get(ROBOTS_URL)
    atomic_write_bytes(capture_root / "robots.txt", robots_body)
    robots_text = robots_body.decode("utf-8", errors="replace")
    robots_status = robots_news_status(robots_text) if robots_http == 200 else f"robots_http_{robots_http}"
    if robots_status == "disallowed" and not args.robots_override:
        write_json(
            capture_root / "manifest.json",
            {
                "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "robots_status": robots_status,
                "robots_override": False,
                "assets": [],
                "note": "Stopped before fetching /news/; robots disallowed.",
            },
        )
        print(json.dumps({"ok": False, "skipped": bool(args.allow_skip), "robots_status": robots_status}))
        return 0 if args.allow_skip else 2

    records: list[dict[str, object]] = []
    # Dedup Sunday template spam once one week package lands; always keep probing midweek.
    found_sunday_weeks: set[int] = set()
    candidates = candidate_urls(
        weeks,
        season=int(args.season),
        include_prior_season=bool(args.include_prior_season),
        slate=str(args.slate),
        extra_urls=list(args.extra_url or []),
    )
    for url, slate_kind in candidates:
        week_hit = _week_from_url(url)
        if week_hit is not None and week_hit not in weeks:
            continue
        if (
            slate_kind == "sunday"
            and week_hit is not None
            and week_hit in found_sunday_weeks
            and url not in KNOWN_SUNDAY_URLS
        ):
            continue
        payload, status = http_get(url)
        slug = slug_from_url(url)
        dest = articles_dir / f"{slug}.html"
        record: dict[str, object] = {
            "url": url,
            "http_status": status,
            "bytes": len(payload),
            "sha256": sha256_bytes(payload) if payload else None,
            "relative_path": None,
            "week_guess": week_hit,
            "slate_kind": slate_kind,
        }
        if status == 200 and payload:
            assert_lane06_write_allowed(dest, root=root)
            atomic_write_bytes(dest, payload)
            record["relative_path"] = str(dest.relative_to(capture_root)).replace("\\", "/")
            if slate_kind == "sunday" and week_hit is not None:
                found_sunday_weeks.add(week_hit)
        records.append(record)
        time.sleep(args.pause)

    by_slate = {
        kind: int(sum(1 for row in records if row.get("slate_kind") == kind and row.get("http_status") == 200))
        for kind in ("sunday", "thursday", "monday")
    }
    manifest = {
        "source": "nfl.com_news_inactives",
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_agent": USER_AGENT,
        "robots_url": ROBOTS_URL,
        "robots_status": robots_status,
        "robots_override": bool(args.robots_override),
        "usable_as_pregame_starter": False,
        "slate": str(args.slate),
        "by_slate_http_200": by_slate,
        "weeks": weeks,
        "season": int(args.season),
        "include_prior_season": bool(args.include_prior_season),
        "http_200": int(sum(1 for row in records if row.get("http_status") == 200)),
        "assets": records,
        "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
    }
    write_json(capture_root / "manifest.json", manifest)
    pointer = root / "data" / "raw" / "nfl-inactives" / "latest.json"
    assert_lane06_write_allowed(pointer, root=root)
    write_json(
        pointer,
        {
            "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
            "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "http_200": manifest["http_200"],
            "by_slate_http_200": by_slate,
        },
    )
    report_path = root / "reports" / "nfl-inactives-capture-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, manifest)
    http_200 = int(manifest["http_200"])
    if http_200 == 0:
        note = (
            "No NFL.com inactive articles returned HTTP 200 yet "
            "(typical before Sunday / Thu / Mon publish)."
        )
        print(
            json.dumps(
                {
                    "ok": bool(args.allow_skip),
                    "skipped": bool(args.allow_skip),
                    "http_200": 0,
                    "weeks": weeks,
                    "slate": str(args.slate),
                    "note": note,
                    "capture_dir": str(capture_root),
                }
            )
        )
        return 0 if args.allow_skip else 2
    print(
        json.dumps(
            {
                "ok": True,
                "http_200": http_200,
                "by_slate_http_200": by_slate,
                "weeks": weeks,
                "slate": str(args.slate),
                "capture_dir": str(capture_root),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
