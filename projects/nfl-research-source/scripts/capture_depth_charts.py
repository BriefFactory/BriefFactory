"""Capture nflverse depth charts into Lane 06. Daily feed, not NFL.com HTML."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from capture_nflverse import BASE, USER_AGENT, fetch_robots_txt, http_get  # noqa: E402
from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

DEFAULT_SEASONS = (2026,)


def previous_sha(root: Path, relative: str) -> str | None:
    pointer = root / "data" / "raw" / "nflverse-depth-charts" / "latest.json"
    if not pointer.exists():
        return None
    payload = json.loads(pointer.read_text(encoding="utf-8"))
    for asset in payload.get("assets") or []:
        if asset.get("relative_path") == relative:
            return str(asset.get("sha256") or "") or None
    prior = root / payload.get("capture_dir", "")
    manifest_path = prior / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for asset in manifest.get("assets") or []:
        if asset.get("relative_path") == relative:
            return str(asset.get("sha256") or "") or None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Lane 06 nflverse depth charts")
    parser.add_argument("--seasons", nargs="+", type=int, default=list(DEFAULT_SEASONS))
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()

    root = args.root.resolve()
    assert_not_lane05_path(root)
    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    capture_root = root / "data" / "raw" / "nflverse-depth-charts" / stamp
    assert_lane06_write_allowed(capture_root / "manifest.json", root=root)
    capture_root.mkdir(parents=True, exist_ok=True)

    robots_body, robots_status = fetch_robots_txt()
    robots_override = robots_status != "allowed"
    atomic_write_bytes(capture_root / "robots.txt", robots_body.encode("utf-8"))

    records: list[dict[str, object]] = []
    unchanged = True
    for season in args.seasons:
        relative = f"depth_charts_{season}.parquet"
        url = f"{BASE}/depth_charts/{relative}"
        payload, last_modified = http_get(url)
        digest = sha256_bytes(payload)
        prior = previous_sha(root, relative)
        file_unchanged = prior == digest
        unchanged = unchanged and bool(prior) and file_unchanged
        dest = capture_root / relative
        assert_lane06_write_allowed(dest, root=root)
        atomic_write_bytes(dest, payload)
        records.append(
            {
                "relative_path": relative,
                "url": url,
                "sha256": digest,
                "bytes": len(payload),
                "http_last_modified": last_modified,
                "unchanged_from_previous": file_unchanged,
            }
        )

    stamp_url = f"{BASE}/depth_charts/timestamp.json"
    try:
        stamp_raw, stamp_lm = http_get(stamp_url, timeout=30)
        atomic_write_bytes(capture_root / "timestamp.json", stamp_raw)
        source_last_updated = json.loads(stamp_raw.decode("utf-8")).get("last_updated")
    except Exception as exc:  # noqa: BLE001
        stamp_raw, stamp_lm, source_last_updated = b"", None, None
        write_json(capture_root / "timestamp-error.json", {"error": str(exc)})

    manifest = {
        "source_id": "nflverse_depth_charts",
        "contract": "docs/source-contract-nflverse.md",
        "decision": "D-020",
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_agent": USER_AGENT,
        "robots_url": "https://github.com/robots.txt",
        "robots_status": robots_status,
        "robots_override": robots_override,
        "robots_sha256": sha256_bytes(robots_body.encode("utf-8")),
        "seasons": args.seasons,
        "assets": records,
        "source_last_updated": source_last_updated,
        "timestamp_http_last_modified": stamp_lm,
        "bytes_unchanged": unchanged,
        "official_nfl_dot_com": False,
        "usable_as_pregame_starter": False,
        "lane": "06",
        "writes_outside_lane06": False,
        "reads_lane05": False,
        "note": (
            "Compiled nflverse depth charts with row dt. Not NFL.com HTML "
            "(those team URLs 404'd on 2026-08-18). Listed rank is not starter truth."
        ),
    }
    write_json(capture_root / "manifest.json", manifest)
    latest = root / "data" / "raw" / "nflverse-depth-charts" / "latest.json"
    write_json(
        latest,
        {
            "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
            "retrieved_at_utc": manifest["retrieved_at_utc"],
            "bytes_unchanged": unchanged,
            "assets": records,
        },
    )
    report = root / "reports" / f"depth-chart-capture-{stamp}.json"
    assert_lane06_write_allowed(report, root=root)
    write_json(report, manifest)
    print(json.dumps({
        "ok": True,
        "capture_dir": str(capture_root),
        "bytes_unchanged": unchanged,
        "source_last_updated": source_last_updated,
        "assets": len(records),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
