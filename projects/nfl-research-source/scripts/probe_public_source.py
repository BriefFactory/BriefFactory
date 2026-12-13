"""Probe a free public URL into Lane 06 with robots + SHA-256. No market parse."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"


def robots_url_for(target: str) -> str:
    parsed = urllib.parse.urlparse(target)
    return f"{parsed.scheme}://{parsed.netloc}/robots.txt"


def fetch(url: str, timeout: int = 45) -> tuple[bytes, int, str | None]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(), int(response.status), response.headers.get("Last-Modified")
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp else b""
        return body, int(exc.code), None


def path_allowed(robots_body: str, path: str) -> str:
    # Conservative: if Disallow: / for User-agent: * and no more specific Allow, mark disallowed.
    # This is not a full robots parser; manifests record the raw file.
    lowered = robots_body.lower()
    if "disallow: /" in lowered and "user-agent: *" in lowered:
        if path.startswith("/"):
            return "maybe_disallowed_review_raw"
    return "unknown_review_raw"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--name", required=True, help="short slug for the capture folder")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--robots-override", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    assert_not_lane05_path(root)
    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    dest_dir = root / "data" / "raw" / "line-hunt" / args.name / stamp
    assert_lane06_write_allowed(dest_dir / "manifest.json", root=root)
    dest_dir.mkdir(parents=True, exist_ok=True)

    robots_target = robots_url_for(args.url)
    robots_body, robots_http, _ = fetch(robots_target)
    atomic_write_bytes(dest_dir / "robots.txt", robots_body)
    robots_text = robots_body.decode("utf-8", errors="replace")
    robots_status = path_allowed(robots_text, urllib.parse.urlparse(args.url).path)
    if robots_http >= 400:
        robots_status = f"robots_http_{robots_http}"

    if robots_status.startswith("maybe_disallowed") and not args.robots_override:
        write_json(
            dest_dir / "manifest.json",
            {
                "url": args.url,
                "name": args.name,
                "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "robots_url": robots_target,
                "robots_status": robots_status,
                "robots_override": False,
                "fetched_target": False,
                "reason": "robots review required; pass --robots-override to fetch under D-016",
            },
        )
        print(json.dumps({"ok": False, "reason": "robots_review", "dir": str(dest_dir)}))
        return 2

    body, http_status, last_modified = fetch(args.url)
    suffix = ".json" if "json" in args.url or body[:1] in (b"{", b"[") else ".bin"
    raw_path = dest_dir / f"response{suffix}"
    atomic_write_bytes(raw_path, body)

    manifest = {
        "contract": "docs/source-contract-free-public-crawl.md",
        "decision": "D-016",
        "name": args.name,
        "url": args.url,
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http_status": http_status,
        "http_last_modified": last_modified,
        "bytes": len(body),
        "sha256": sha256_bytes(body),
        "robots_url": robots_target,
        "robots_http_status": robots_http,
        "robots_status": robots_status,
        "robots_override": bool(args.robots_override),
        "access_denied": http_status in (401, 403),
        "captcha_or_login_bypass": False,
        "parsed_market_rows": 0,
        "training_feature": False,
        "edge_claim_allowed": False,
        "lane": "06",
    }
    write_json(dest_dir / "manifest.json", manifest)
    report = root / "reports" / f"line-hunt-{args.name}-{stamp}.json"
    assert_lane06_write_allowed(report, root=root)
    write_json(report, manifest)
    print(json.dumps({"ok": http_status < 400, "http_status": http_status, "bytes": len(body), "dir": str(dest_dir)}))
    return 0 if http_status < 400 else 1


if __name__ == "__main__":
    raise SystemExit(main())
