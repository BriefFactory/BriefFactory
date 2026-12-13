"""Capture nflverse play-by-play into the current Lane 06 nflverse capture (D-006).

Free/public GitHub release assets only. Records robots override. No Lane 05 reads.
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

from common import atomic_write_bytes, sha256_bytes, utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
GITHUB_ROBOTS = "https://github.com/robots.txt"
BASE = "https://github.com/nflverse/nflverse-data/releases/download"
DEFAULT_SEASONS = (2022, 2023, 2024, 2025)


def http_get(url: str, timeout: int = 180) -> tuple[bytes, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.headers.get("Last-Modified")
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"GET failed after retries: {url} ({last_error})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--seasons", nargs="+", type=int, default=list(DEFAULT_SEASONS))
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    pointer = root / "data" / "raw" / "nflverse" / "latest.json"
    if not pointer.is_file():
        raise SystemExit("missing nflverse latest.json — run capture_nflverse.py first")
    capture_dir = root / json.loads(pointer.read_text(encoding="utf-8"))["capture_dir"]
    assert_lane06_write_allowed(capture_dir / "pbp" / ".keep", root=root)

    robots_status = "disallowed"
    try:
        req = urllib.request.Request(GITHUB_ROBOTS, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
        (capture_dir / "robots.txt").write_text(body, encoding="utf-8")
    except Exception:
        body = ""

    retrieved = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[dict] = []
    for season in args.seasons:
        relative = f"pbp/play_by_play_{season}.parquet"
        url = f"{BASE}/pbp/play_by_play_{season}.parquet"
        dest = capture_dir / relative
        print(f"fetching {url} ...", flush=True)
        payload, last_modified = http_get(url)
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

    manifest_path = capture_dir / "manifest_pbp.json"
    write_json(
        manifest_path,
        {
            "source_id": "nflverse_pbp",
            "decision": "D-006",
            "retrieved_at_utc": retrieved,
            "robots_status": robots_status,
            "robots_override": True,
            "seasons": list(args.seasons),
            "assets": records,
            "lane": "06",
        },
    )
    report = root / "reports" / "nflverse-pbp-capture-latest.json"
    assert_lane06_write_allowed(report, root=root)
    write_json(report, {"ok": True, "n_assets": len(records), "capture_dir": str(capture_dir), "assets": records})
    print(json.dumps({"ok": True, "n_seasons": len(records), "capture_dir": str(capture_dir)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
