"""Capture the public OurLads league depth-chart HTML into Lane 06."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from ourlads_depth import robots_depth_status  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
ROBOTS_URL = "https://www.ourlads.com/robots.txt"
CHART_URL = "https://www.ourlads.com/nfldepthcharts/depthcharts.aspx"


def http_get(url: str, timeout: int = 45) -> tuple[bytes, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), int(response.status)
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp else b""
        return body, int(exc.code)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture public OurLads NFL depth charts")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--robots-override", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    assert_not_lane05_path(root)
    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    capture_root = root / "data" / "raw" / "ourlads-depth-charts" / stamp
    assert_lane06_write_allowed(capture_root / "manifest.json", root=root)
    capture_root.mkdir(parents=True, exist_ok=True)

    robots_body, robots_http = http_get(ROBOTS_URL)
    atomic_write_bytes(capture_root / "robots.txt", robots_body)
    robots_text = robots_body.decode("utf-8", errors="replace")
    robots_status = robots_depth_status(robots_text) if robots_http == 200 else f"robots_http_{robots_http}"
    if robots_status == "disallowed" and not args.robots_override:
        write_json(
            capture_root / "manifest.json",
            {
                "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "robots_status": robots_status,
                "robots_override": False,
                "note": "Stopped before fetching depth charts; robots disallowed /nfldepthcharts.",
            },
        )
        print(json.dumps({"ok": False, "robots_status": robots_status}))
        return 2

    payload, status = http_get(CHART_URL)
    dest = capture_root / "depthcharts.aspx.html"
    if status == 200 and payload:
        assert_lane06_write_allowed(dest, root=root)
        atomic_write_bytes(dest, payload)

    manifest = {
        "source": "ourlads_depth_charts",
        "official_nfl_dot_com": False,
        "usable_as_pregame_starter": False,
        "training_feature": False,
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_agent": USER_AGENT,
        "robots_url": ROBOTS_URL,
        "robots_status": robots_status,
        "robots_override": bool(args.robots_override),
        "url": CHART_URL,
        "http_status": status,
        "bytes": len(payload),
        "sha256": sha256_bytes(payload) if payload else None,
        "relative_path": "depthcharts.aspx.html" if status == 200 else None,
        "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
        "note": (
            "Public listed chart. Print/subscribe pages were not fetched. "
            "Listed rank is not starter truth. Updated: timestamps have no proven timezone."
        ),
    }
    write_json(capture_root / "manifest.json", manifest)
    pointer = root / "data" / "raw" / "ourlads-depth-charts" / "latest.json"
    assert_lane06_write_allowed(pointer, root=root)
    write_json(
        pointer,
        {
            "capture_dir": str(capture_root.relative_to(root)).replace("\\", "/"),
            "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "http_status": status,
        },
    )
    report_path = root / "reports" / "ourlads-depth-chart-capture-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, manifest)
    print(json.dumps({"ok": status == 200, "http_status": status, "capture_dir": str(capture_root)}))
    return 0 if status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
