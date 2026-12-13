"""Capture public Kalshi NFL player props and join to gsis_id.

No API key. No Odds API. No Lane 05 imports. Lines/prices are paper only (D-003).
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
from gamma_player_props import build_identity_index  # noqa: E402
from kalshi_player_props import PLAYER_PROP_SERIES, extract_market, join_market_row  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
# Documented public Trade API host (works for all markets; no auth for market data).
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
STATUSES = ("open", "settled")


def fetch_json(url: str, timeout: int = 60) -> tuple[object, bytes, int]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    last_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
                return json.loads(payload.decode("utf-8")), payload, int(response.status)
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp else b""
            if exc.code in {429, 500, 502, 503} and attempt < 5:
                time.sleep(2 * attempt)
                last_error = exc
                continue
            return (
                {"error": exc.code, "body": body.decode("utf-8", errors="replace")[:500]},
                body,
                int(exc.code),
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
            time.sleep(2 * attempt)
    raise RuntimeError(f"GET failed: {url} ({last_error})")


def paginate_series_markets(series_ticker: str, status: str, pause: float, max_pages: int) -> list[dict]:
    rows: list[dict] = []
    cursor: str | None = None
    for page_i in range(max_pages):
        params: dict[str, object] = {
            "series_ticker": series_ticker,
            "status": status,
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        url = f"{KALSHI}/markets?{urllib.parse.urlencode(params)}"
        data, _raw, http_status = fetch_json(url)
        if http_status >= 400 or not isinstance(data, dict):
            print(
                f"[kalshi] {series_ticker}/{status} page {page_i + 1}: HTTP {http_status}",
                flush=True,
            )
            break
        batch = data.get("markets") or []
        if not isinstance(batch, list):
            break
        rows.extend([row for row in batch if isinstance(row, dict)])
        cursor = data.get("cursor") or None
        print(
            f"[kalshi] {series_ticker}/{status} page {page_i + 1}: +{len(batch)} (total {len(rows)})",
            flush=True,
        )
        if not cursor or not batch:
            break
        time.sleep(pause)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture Kalshi NFL player props (public, paper only)")
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--pause", type=float, default=0.55)
    parser.add_argument("--max-pages", type=int, default=25)
    parser.add_argument("--series", nargs="*", default=sorted(PLAYER_PROP_SERIES))
    parser.add_argument("--statuses", nargs="*", default=list(STATUSES))
    parser.add_argument("--replay-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    assert_not_lane05_path(root)
    identity_path = root / "data" / "canonical" / "player-identity.parquet"
    if not identity_path.exists():
        raise FileNotFoundError(f"missing identity table: {identity_path}")

    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)

    raw_markets: dict[str, dict] = {}
    if args.replay_dir:
        capture_dir = args.replay_dir.resolve()
        assert_lane06_write_allowed(capture_dir / "manifest.json", root=root)
        markets_root = capture_dir / "markets"
        for path in sorted(markets_root.glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for row in payload if isinstance(payload, list) else []:
                ticker = str(row.get("ticker") or "")
                if ticker:
                    raw_markets[ticker] = row
    else:
        capture_dir = root / "data" / "raw" / "kalshi" / stamp
        assert_lane06_write_allowed(capture_dir / "manifest.json", root=root)
        capture_dir.mkdir(parents=True, exist_ok=True)
        markets_dir = capture_dir / "markets"
        markets_dir.mkdir(parents=True, exist_ok=True)

        for series in args.series:
            for status in args.statuses:
                print(
                    f"[kalshi] fetching {series} status={status} ...",
                    flush=True,
                )
                batch = paginate_series_markets(series, status, args.pause, args.max_pages)
                print(
                    f"[kalshi] {series}/{status}: {len(batch)} markets",
                    flush=True,
                )
                dest = markets_dir / f"{series}_{status}.json"
                atomic_write_bytes(dest, json.dumps(batch).encode("utf-8"))
                for row in batch:
                    ticker = str(row.get("ticker") or "")
                    if ticker:
                        raw_markets[ticker] = row
                time.sleep(args.pause)
        print(f"[kalshi] capture complete: {len(raw_markets)} unique tickers", flush=True)

    identity = pd.read_parquet(identity_path)
    index = build_identity_index(identity.to_dict("records"))

    parsed_rows: list[dict] = []
    skipped = 0
    for market in raw_markets.values():
        extracted = extract_market(market)
        if extracted is None:
            skipped += 1
            continue
        row = join_market_row(extracted, index)
        row["retrieved_at_utc"] = retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ")
        row["source_manifest_id"] = stamp
        parsed_rows.append(row)

    table = pd.DataFrame(parsed_rows)
    if table.empty:
        table = pd.DataFrame(
            columns=[
                "market_ticker",
                "display_name_raw",
                "player_id",
                "identity_status",
                "prop_family",
                "market_line",
            ]
        )
    else:
        table = table.drop_duplicates(subset=["market_ticker"], keep="last")
        for col in ("market_line", "floor_strike", "yes_bid", "yes_ask", "no_bid", "no_ask", "last_price", "volume"):
            if col in table.columns:
                table[col] = pd.to_numeric(table[col], errors="coerce")

    out = root / "data" / "canonical" / "kalshi-player-props.parquet"
    assert_lane06_write_allowed(out, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)

    counts = table["identity_status"].value_counts().to_dict() if not table.empty else {}
    families = table["prop_family"].value_counts().to_dict() if not table.empty else {}
    scopes = table["market_scope"].value_counts().to_dict() if not table.empty else {}
    report = {
        "contract": "docs/source-contract-free-public-crawl.md",
        "decision": "D-026",
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
        "api_base": KALSHI,
        "auth_required": False,
        "series": list(args.series),
        "statuses": list(args.statuses),
        "raw_markets": int(len(raw_markets)),
        "parsed_player_prop_rows": int(len(table)),
        "skipped_unparsed": int(skipped),
        "identity_status": {str(k): int(v) for k, v in counts.items()},
        "prop_family": {str(k): int(v) for k, v in families.items()},
        "market_scope": {str(k): int(v) for k, v in scopes.items()},
        "training_feature": False,
        "edge_claim_allowed": False,
        "odds_api_used": False,
        "lane05_imported": False,
        "output": str(out.relative_to(root)).replace("\\", "/"),
        "raw_sha256": sha256_bytes(json.dumps(sorted(raw_markets.keys())).encode("utf-8")),
        "note": (
            "Public Kalshi Trade API NFL player props. Prices/lines are paper/taxonomy only. "
            "Not training features. Not orders."
        ),
    }
    write_json(capture_dir / "manifest.json", report)
    report_path = root / "reports" / f"kalshi-nfl-player-props-join-{stamp}.json"
    latest = root / "reports" / "kalshi-nfl-player-props-join-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    write_json(latest, report)
    pointer = root / "data" / "raw" / "kalshi" / "latest.json"
    assert_lane06_write_allowed(pointer, root=root)
    write_json(
        pointer,
        {
            "capture_dir": str(capture_dir.relative_to(root)).replace("\\", "/"),
            "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parsed_player_prop_rows": report["parsed_player_prop_rows"],
        },
    )
    print(
        json.dumps(
            {
                "ok": True,
                "parsed_player_prop_rows": report["parsed_player_prop_rows"],
                "identity_status": report["identity_status"],
                "prop_family": report["prop_family"],
                "market_scope": report["market_scope"],
                "output": report["output"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
