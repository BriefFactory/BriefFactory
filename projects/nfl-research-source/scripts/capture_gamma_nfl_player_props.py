"""Paginate public Polymarket Gamma NFL player props and join to gsis_id.

D-051: international Gamma (gamma-api.polymarket.com / polymarket.com) is
**research/taxonomy only**. It must NOT feed the paper desk, opening archives,
or Stage C fills. Use `capture_polymarket_us_nfl_player_props.py` for US fills.

No Odds API. No Lane 05 imports. Lines are paper/taxonomy only (D-003 / D-016).
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from gamma_player_props import build_identity_index, extract_markets, join_gsis  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
GAMMA = "https://gamma-api.polymarket.com"
NFL_TAG_ID = "450"

SEARCH_QUERIES = (
    "O/U passing yards",
    "O/U rushing yards",
    "O/U receiving yards",
    "O/U receptions",
    "or more passing yards",
    "or more rushing yards",
    "or more receiving yards",
    "or more receptions",
    "anytime touchdown",
    "passing TDs",
    "rushing TDs",
    "receiving TDs",
    "kicking props",
    "passing props",
    "reception props",
    "receiving yardage props",
    "Pro Football Regular Season Passing Yards",
    "regular season rushing yards",
    "regular season receiving yards",
    "regular season passing yards",
    "regular season receiving TDs",
    "regular season rushing TDs",
    "regular season passing TDs",
    "NFL regular season have",
)


def fetch_json(url: str, timeout: int = 60) -> tuple[object, bytes, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                return json.loads(payload.decode("utf-8")), payload, int(response.status)
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp else b""
            if exc.code in {429, 500, 502, 503} and attempt < 3:
                time.sleep(2 * attempt)
                last_error = exc
                continue
            return {"error": exc.code, "body": body.decode("utf-8", errors="replace")[:500]}, body, int(exc.code)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"GET failed: {url} ({last_error})")


def paginate_search(query: str, max_pages: int, pause: float) -> list[tuple[int, dict]]:
    pages: list[tuple[int, dict]] = []
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({"q": query, "limit": 50, "page": page})
        url = f"{GAMMA}/public-search?{params}"
        data, _raw, status = fetch_json(url)
        if status >= 400 or not isinstance(data, dict):
            break
        events = data.get("events") or []
        pages.append((page, data))
        pagination = data.get("pagination") or {}
        if not events or not pagination.get("hasMore"):
            break
        time.sleep(pause)
    return pages


def paginate_tag_events(max_pages: int, page_size: int, pause: float) -> list[tuple[int, list]]:
    pages: list[tuple[int, list]] = []
    for page_index in range(max_pages):
        offset = page_index * page_size
        params = urllib.parse.urlencode(
            {"tag_id": NFL_TAG_ID, "limit": page_size, "offset": offset}
        )
        url = f"{GAMMA}/events?{params}"
        data, _raw, status = fetch_json(url)
        if status >= 400 or not isinstance(data, list) or not data:
            break
        pages.append((offset, data))
        if len(data) < page_size:
            break
        time.sleep(pause)
    return pages


def collect_events(
    search_pages: list[tuple[str, int, dict]],
    tag_pages: list[tuple[int, list]],
) -> dict[str, dict]:
    events: dict[str, dict] = {}
    for _query, _page, payload in search_pages:
        for event in payload.get("events") or []:
            if isinstance(event, dict) and event.get("id") is not None:
                events[str(event["id"])] = event
    for _offset, batch in tag_pages:
        for event in batch:
            if isinstance(event, dict) and event.get("id") is not None:
                events.setdefault(str(event["id"]), event)
    return events


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--max-search-pages", type=int, default=12)
    parser.add_argument("--max-tag-pages", type=int, default=80)
    parser.add_argument("--tag-page-size", type=int, default=100)
    parser.add_argument("--pause", type=float, default=0.2)
    parser.add_argument("--skip-tag-walk", action="store_true")
    parser.add_argument("--replay-dir", type=Path, default=None, help="Re-parse a prior capture instead of hitting Gamma")
    args = parser.parse_args()

    root = args.root.resolve()
    assert_not_lane05_path(root)
    identity_path = root / "data" / "canonical" / "player-identity.parquet"
    if not identity_path.exists():
        raise FileNotFoundError(f"missing identity table: {identity_path}")

    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    if args.replay_dir:
        capture_dir = args.replay_dir.resolve()
        assert_lane06_write_allowed(capture_dir / "manifest.json", root=root)
        search_pages = []
        for path in sorted((capture_dir / "search").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            search_pages.append(("replay", 0, payload))
        tag_pages = []
        tag_root = capture_dir / "tag450"
        if tag_root.exists():
            for path in sorted(tag_root.glob("offset-*.json")):
                batch = json.loads(path.read_text(encoding="utf-8"))
                offset = int(path.stem.split("-")[1])
                tag_pages.append((offset, batch))
    else:
        capture_dir = root / "data" / "raw" / "polymarket-gamma" / stamp
        assert_lane06_write_allowed(capture_dir / "manifest.json", root=root)
        capture_dir.mkdir(parents=True, exist_ok=True)

        search_pages = []
        for query in SEARCH_QUERIES:
            for page, payload in paginate_search(query, args.max_search_pages, args.pause):
                search_pages.append((query, page, payload))
                rel = f"search/{query.replace(' ', '_')}_p{page}.json"
                dest = capture_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(dest, json.dumps(payload).encode("utf-8"))
            time.sleep(args.pause)

        tag_pages = []
        if not args.skip_tag_walk:
            tag_pages = paginate_tag_events(args.max_tag_pages, args.tag_page_size, args.pause)
            for offset, batch in tag_pages:
                dest = capture_dir / "tag450" / f"offset-{offset}.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(dest, json.dumps(batch).encode("utf-8"))

    events = collect_events(search_pages, tag_pages)
    identity = pd.read_parquet(identity_path)
    index = build_identity_index(identity.to_dict("records"))

    parsed_rows: list[dict] = []
    for event in events.values():
        for row in extract_markets(event):
            joined = join_gsis(row["display_name_raw"], row["prop_family"], index)
            row.update(joined)
            row["retrieved_at_utc"] = retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ")
            row["source_manifest_id"] = stamp
            parsed_rows.append(row)

    table = pd.DataFrame(parsed_rows)
    if table.empty:
        table = pd.DataFrame(
            columns=[
                "event_id",
                "market_id",
                "display_name_raw",
                "player_id",
                "identity_status",
                "prop_family",
                "market_line",
            ]
        )
    else:
        table = table.drop_duplicates(subset=["event_id", "market_id", "question"], keep="last")
        for col in ("market_line", "over_price", "under_price", "yes_price", "no_price", "volume"):
            if col in table.columns:
                table[col] = pd.to_numeric(table[col], errors="coerce")

    out = root / "data" / "canonical" / "polymarket-player-props.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    counts = table["identity_status"].value_counts().to_dict() if not table.empty else {}
    families = table["prop_family"].value_counts().to_dict() if not table.empty else {}
    report = {
        "contract": "docs/source-contract-free-public-crawl.md",
        "decision": "D-016",
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "search_queries": list(SEARCH_QUERIES),
        "search_pages": len(search_pages),
        "tag_pages": len(tag_pages),
        "unique_events": len(events),
        "parsed_player_prop_rows": int(len(table)),
        "identity_status": {str(k): int(v) for k, v in counts.items()},
        "prop_family": {str(k): int(v) for k, v in families.items()},
        "training_feature": False,
        "edge_claim_allowed": False,
        "odds_api_used": False,
        "lane05_imported": False,
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "raw_sha256": sha256_bytes(
            json.dumps(sorted(events.keys()), sort_keys=True).encode("utf-8")
        ),
    }
    write_json(capture_dir / "manifest.json", report)
    report_path = root / "reports" / f"gamma-nfl-player-props-join-{stamp}.json"
    latest = root / "reports" / "gamma-nfl-player-props-join-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    write_json(latest, report)
    print(json.dumps({"ok": True, **{k: report[k] for k in (
        "parsed_player_prop_rows",
        "identity_status",
        "prop_family",
        "unique_events",
        "output",
    )}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
