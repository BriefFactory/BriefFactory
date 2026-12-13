"""Capture nflverse V1 assets into Lane 06 only.

Contract: docs/source-contract-nflverse.md (D-006).
Does not read or write Lane 05 paths.
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
GITHUB_ROBOTS = "https://github.com/robots.txt"
BASE = "https://github.com/nflverse/nflverse-data/releases/download"

DEFAULT_SEASONS = (2022, 2023, 2024, 2025, 2026)


def build_asset_list(seasons: list[int]) -> list[tuple[str, str]]:
    assets = [
        ("players/players.parquet", "players/players.parquet"),
        ("schedules/games.csv", "schedules/games.csv"),
    ]
    for season in seasons:
        assets.append(
            (
                f"stats_player/stats_player_week_{season}.parquet",
                f"stats_player/stats_player_week_{season}.parquet",
            )
        )
        assets.append(
            (
                f"weekly_rosters/roster_weekly_{season}.parquet",
                f"weekly_rosters/roster_weekly_{season}.parquet",
            )
        )
    return assets


def fetch_robots_txt() -> tuple[str, str]:
    request = urllib.request.Request(GITHUB_ROBOTS, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8", errors="replace")
    # GitHub historically disallows automated release-download fetches.
    disallowed = "/releases/download" in body.replace(" ", "").lower() or "disallow: /" in body.lower()
    # Conservative: if User-agent * has any Disallow touching releases or a blanket Disallow.
    status = "disallowed"
    lowered = body.lower()
    if "disallow: /releases/download" in lowered or "disallow: /*/releases/download" in lowered:
        status = "disallowed"
    elif "user-agent: *" in lowered and "disallow: /" not in lowered:
        # No blanket disallow visible; still treat release downloads as historically disallowed
        # unless an explicit Allow is present. Record unknown rather than inventing allowed.
        status = "unknown_treat_as_disallowed"
    return body, status


def http_get(url: str, timeout: int = 120) -> tuple[bytes, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                last_modified = response.headers.get("Last-Modified")
                return payload, last_modified
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code == 404:
                raise RuntimeError(f"GET 404: {url}") from exc
            time.sleep(2 * attempt)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"GET failed after retries: {url} ({last_error})")


def http_get_optional(url: str, timeout: int = 120) -> tuple[bytes, str | None] | None:
    try:
        return http_get(url, timeout=timeout)
    except RuntimeError as exc:
        if "GET 404:" in str(exc):
            return None
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Lane 06 nflverse V1 assets")
    parser.add_argument("--seasons", nargs="+", type=int, default=list(DEFAULT_SEASONS))
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()

    root = args.root.resolve()
    assert_lane06_write_allowed(root / "data/raw/nflverse/.keep", root=root)
    assert_not_lane05_path(root)

    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    capture_root = root / "data" / "raw" / "nflverse" / stamp
    assert_lane06_write_allowed(capture_root / "manifest.json", root=root)

    robots_body, robots_status = fetch_robots_txt()
    robots_override = robots_status != "allowed"

    assets = build_asset_list(args.seasons)
    records: list[dict[str, object]] = []

    for relative, url_tail in assets:
        url = f"{BASE}/{url_tail}"
        dest = capture_root / relative
        assert_lane06_write_allowed(dest, root=root)
        optional = relative.startswith("stats_player/")
        fetched = http_get_optional(url) if optional else http_get(url)
        if fetched is None:
            print(f"skipped missing {relative}", flush=True)
            records.append(
                {
                    "relative_path": relative,
                    "url": url,
                    "skipped": True,
                    "reason": "404_not_published_yet",
                }
            )
            continue
        payload, last_modified = fetched
        atomic_write_bytes(dest, payload)
        records.append(
            {
                "relative_path": relative,
                "url": url,
                "sha256": sha256_bytes(payload),
                "bytes": len(payload),
                "http_last_modified": last_modified,
            }
        )
        print(f"captured {relative} ({len(payload)} bytes)", flush=True)

    robots_path = capture_root / "robots.txt"
    atomic_write_bytes(robots_path, robots_body.encode("utf-8"))

    manifest = {
        "source_id": "nflverse",
        "contract": "docs/source-contract-nflverse.md",
        "decision": "D-006",
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_agent": USER_AGENT,
        "robots_url": GITHUB_ROBOTS,
        "robots_status": robots_status,
        "robots_override": robots_override,
        "robots_sha256": sha256_bytes(robots_body.encode("utf-8")),
        "seasons": args.seasons,
        "assets": records,
        "lane": "06",
        "writes_outside_lane06": False,
        "reads_lane05": False,
    }
    write_json(capture_root / "manifest.json", manifest)

    latest = root / "data" / "raw" / "nflverse" / "latest.json"
    write_json(
        latest,
        {
            "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
            "retrieved_at_utc": manifest["retrieved_at_utc"],
            "asset_count": len(records),
        },
    )

    report = root / "reports" / f"nflverse-capture-{stamp}.json"
    assert_lane06_write_allowed(report, root=root)
    write_json(report, manifest)
    print(json.dumps({"ok": True, "capture_dir": str(capture_root), "assets": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
