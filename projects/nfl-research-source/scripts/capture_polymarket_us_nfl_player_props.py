"""Capture Polymarket US NFL player props (D-051).

Requires POLYMARKET_KEY_ID + POLYMARKET_SECRET_KEY from polymarket.us/developer.
Does **not** use international Gamma (polymarket.com). No live orders.

US listing shape differs from Gamma:
  - Game props: marketType=props, sportsMarketType=football_player_*, line field
  - Season O/U + ladders: marketType=futures under nfl-*-ou / nfl-*-player events
Fetch via open NFL events → event.markets (not unfiltered markets.list).
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, utc_stamp, write_json  # noqa: E402
from gamma_player_props import build_identity_index, join_gsis  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from polymarket_us_creds import load_polymarket_us_creds  # noqa: E402
from polymarket_us_nfl import PolymarketUSNflClient, bbo_long_px, bbo_short_px  # noqa: E402
from polymarket_us_player_props import (  # noqa: E402
    is_nfl_player_prop_event_slug,
    looks_like_nfl_player_prop,
    normalize_us_market,
)

OUT_PARQUET = Path("data/canonical/polymarket-us-player-props.parquet")
OUT_JSON = Path("reports/polymarket-us-nfl-player-props-join-latest.json")
RAW_ROOT = Path("data/raw/polymarket-us")


def _list_nfl_prop_event_slugs(client, limit_events: int) -> list[str]:
    slugs: list[str] = []
    seen: set[str] = set()
    offset = 0
    raw = client.raw if hasattr(client, "raw") else client
    while len(slugs) < limit_events:
        page = raw.events.list(
            {"limit": 100, "offset": offset, "closed": False, "active": True}
        )
        batch = page.get("events") or page.get("data") or []
        if not batch:
            break
        for event in batch:
            if not isinstance(event, Mapping):
                continue
            slug = str(event.get("slug") or "").strip()
            if not slug or slug in seen:
                continue
            if not is_nfl_player_prop_event_slug(slug):
                continue
            seen.add(slug)
            slugs.append(slug)
            if len(slugs) >= limit_events:
                break
        if len(batch) < 100:
            break
        offset += len(batch)
    return slugs


def _fetch_markets_via_events(client, event_slugs: list[str]) -> tuple[list[dict], list[dict]]:
    """Return (raw_markets_with_event, event_summaries)."""
    raw_markets: list[dict] = []
    event_summaries: list[dict] = []
    raw = client.raw if hasattr(client, "raw") else client
    for slug in event_slugs:
        try:
            payload = raw.events.retrieve_by_slug(slug)
        except Exception as exc:  # noqa: BLE001 — keep capture resilient
            event_summaries.append({"slug": slug, "ok": False, "error": str(exc)[:200]})
            continue
        event = payload.get("event") if isinstance(payload, Mapping) else None
        if not isinstance(event, Mapping):
            event = payload if isinstance(payload, Mapping) else {}
        markets = event.get("markets") or []
        event_summaries.append(
            {
                "slug": slug,
                "ok": True,
                "title": event.get("title"),
                "n_markets": len(markets) if isinstance(markets, list) else 0,
            }
        )
        if not isinstance(markets, list):
            continue
        for market in markets:
            if not isinstance(market, Mapping):
                continue
            wrapped = dict(market)
            wrapped["_event"] = {
                "id": event.get("id"),
                "slug": event.get("slug") or slug,
                "title": event.get("title"),
                "startTime": event.get("startTime") or event.get("startDate"),
            }
            raw_markets.append(wrapped)
    return raw_markets, event_summaries


def _apply_bbo_prices(
    us_client: PolymarketUSNflClient,
    rows: list[dict],
    *,
    limit: int,
    wall_timeout_sec: float = 180.0,
) -> int:
    """Refresh yes/no from /v1/markets/{slug}/bbo (long=Yes for player props).

    Wall-clock cap so Refresh cannot hang forever if the gateway stalls.
    Per-call timeout lives in PolymarketUSNflClient.bbo.
    """
    import time as _time

    n = 0
    attempted = 0
    t0 = _time.monotonic()
    print(
        f"bbo_enrich start limit={limit} wall={wall_timeout_sec}s",
        flush=True,
    )
    for row in rows:
        if n >= limit:
            break
        if (_time.monotonic() - t0) >= wall_timeout_sec:
            print(
                f"bbo_enrich wall timeout after {attempted} attempts, {n} enriched",
                flush=True,
            )
            break
        slug = str(row.get("market_slug") or "")
        if not slug:
            continue
        # Prefer BBO for game props; season futures often thin
        if str(row.get("market_scope") or "") != "game" and n > limit // 3:
            continue
        attempted += 1
        try:
            bbo = us_client.bbo(slug)
        except Exception as exc:
            if attempted <= 3 or attempted % 25 == 0:
                print(f"bbo_enrich skip ({type(exc).__name__}) slug={slug[:80]}", flush=True)
            continue
        long_px = bbo_long_px(bbo)
        short_px = bbo_short_px(bbo, long_px)
        if long_px is None:
            continue
        row["yes_price"] = long_px
        row["over_price"] = long_px
        row["no_price"] = short_px
        row["under_price"] = short_px
        row["bbo_enriched"] = True
        n += 1
        if n % 25 == 0:
            print(f"bbo_enrich progress n={n} attempted={attempted}", flush=True)
    print(f"bbo_enrich done n={n} attempted={attempted}", flush=True)
    return n


def _write_empty_canonical(root: Path, stamp: str, raw_n: int, note: str, extra: dict | None = None) -> dict:
    out_parquet = root / OUT_PARQUET
    assert_lane06_write_allowed(out_parquet, root=root)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([]).to_parquet(out_parquet, index=False)
    summary = {
        "ok": True,
        "skipped": False,
        "empty_catalog": True,
        "decision": "D-051",
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_raw_markets": raw_n,
        "n_nfl_prop_rows": 0,
        "n_joined": 0,
        "output": str(OUT_PARQUET).replace("\\", "/"),
        "capture_dir": str(RAW_ROOT / stamp).replace("\\", "/"),
        "api_base": "https://gateway.polymarket.us",
        "live_order": False,
        "training_feature": False,
        "note": note,
    }
    if extra:
        summary.update(extra)
    write_json(root / OUT_JSON, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--limit-events", type=int, default=400)
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 with skip report when credentials missing (ops-friendly)",
    )
    parser.add_argument(
        "--enrich-bbo",
        action="store_true",
        help="Refresh yes/no from /v1/markets/{slug}/bbo (slower; use for liquid mids)",
    )
    parser.add_argument("--bbo-limit", type=int, default=200)
    parser.add_argument(
        "--bbo-wall-sec",
        type=float,
        default=180.0,
        help="Max seconds for BBO enrichment before continuing with catalog mids",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    creds = load_polymarket_us_creds(required=False)
    if not creds:
        payload = {
            "ok": False,
            "skipped": True,
            "reason": "missing_POLYMARKET_KEY_ID_or_POLYMARKET_SECRET_KEY",
            "decision": "D-051",
            "note": (
                "Polymarket US requires Ed25519 keys from https://polymarket.us/developer "
                "after KYC. Desk runs Kalshi-only until this capture succeeds. "
                "International Gamma (polymarket.com) is not used for fills."
            ),
            "live_order": False,
        }
        out = root / OUT_JSON
        assert_lane06_write_allowed(out, root=root)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, payload)
        print(json.dumps(payload))
        return 0 if args.allow_skip else 2

    stamp = utc_stamp()
    raw_dir = root / RAW_ROOT / stamp
    raw_dir.mkdir(parents=True, exist_ok=True)

    try:
        us_client = PolymarketUSNflClient(required_creds=True)
    except ImportError as exc:
        raise SystemExit(
            "polymarket-us SDK not installed. Run: pip install polymarket-us\n"
            f"({exc})"
        ) from exc

    event_slugs = _list_nfl_prop_event_slugs(us_client, args.limit_events)
    raw_markets, event_summaries = _fetch_markets_via_events(us_client, event_slugs)
    (raw_dir / "event_slugs.json").write_text(json.dumps(event_slugs, indent=2), encoding="utf-8")
    (raw_dir / "events_summary.json").write_text(
        json.dumps(event_summaries, indent=2), encoding="utf-8"
    )
    dump_markets = []
    for raw in raw_markets:
        item = {k: v for k, v in raw.items() if k != "_event"}
        item["event_slug"] = (raw.get("_event") or {}).get("slug")
        dump_markets.append(item)
    (raw_dir / "markets.json").write_text(json.dumps(dump_markets, indent=2), encoding="utf-8")

    rows: list[dict] = []
    seen_slugs: set[str] = set()
    for raw in raw_markets:
        if not isinstance(raw, Mapping):
            continue
        event = raw.get("_event") if isinstance(raw.get("_event"), Mapping) else None
        norm = normalize_us_market(raw, event=event)
        if norm is None:
            continue
        if not looks_like_nfl_player_prop(norm):
            continue
        key = str(norm.get("market_slug") or norm.get("market_id") or "")
        if key and key in seen_slugs:
            continue
        if key:
            seen_slugs.add(key)
        rows.append(norm)

    if not rows:
        summary = _write_empty_canonical(
            root,
            stamp,
            len(raw_markets),
            (
                "Polymarket US credentials OK; NFL events fetched but none normalized "
                "as named player props. Desk stays Kalshi-primary (D-051)."
            ),
            extra={
                "n_events": len(event_slugs),
                "by_scope": {"game": 0, "season": 0},
                "by_family": {},
            },
        )
        print(json.dumps({"ok": True, "n_nfl_prop_rows": 0, "empty_catalog": True}))
        return 0

    identity_path = root / "data" / "canonical" / "nflverse-rosters.parquet"
    if not identity_path.is_file():
        for alt in (
            root / "data" / "canonical" / "active-roster-latest.parquet",
            root / "data" / "processed" / "identity-index.parquet",
        ):
            if alt.is_file():
                identity_path = alt
                break
    if identity_path.is_file():
        identity = pd.read_parquet(identity_path)
        if "display_name" not in identity.columns and "player_name" in identity.columns:
            identity = identity.rename(columns={"player_name": "display_name"})
        if "player_id" not in identity.columns and "gsis_id" in identity.columns:
            identity = identity.rename(columns={"gsis_id": "player_id"})
        index = build_identity_index(identity.to_dict("records"))
    else:
        index = {}

    retrieved = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    for row in rows:
        joined = join_gsis(str(row.get("display_name_raw") or ""), str(row.get("prop_family") or ""), index)
        row.update(joined)
        row["retrieved_at_utc"] = retrieved
        row["source_manifest_id"] = stamp
        row["source"] = "polymarket_us"
        row["venue_region"] = "US"

    def _write_rows(*, n_bbo_enriched: int, checkpoint: str) -> dict:
        by_scope_local = {
            "game": sum(1 for r in rows if r.get("market_scope") == "game"),
            "season": sum(1 for r in rows if r.get("market_scope") == "season"),
        }
        by_family_local: dict[str, int] = {}
        for r in rows:
            fam = str(r.get("prop_family") or "")
            by_family_local[fam] = by_family_local.get(fam, 0) + 1
        frame = pd.DataFrame(rows)
        out_parquet = root / OUT_PARQUET
        assert_lane06_write_allowed(out_parquet, root=root)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out_parquet, index=False)
        summary_local = {
            "ok": True,
            "skipped": False,
            "empty_catalog": False,
            "decision": "D-051",
            "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_events": len(event_slugs),
            "n_raw_markets": len(raw_markets),
            "n_nfl_prop_rows": int(len(frame)),
            "n_joined": int((frame.get("identity_status") == "JOINED").sum())
            if "identity_status" in frame.columns
            else 0,
            "n_bbo_enriched": int(n_bbo_enriched),
            "bbo_checkpoint": checkpoint,
            "by_scope": by_scope_local,
            "by_family": dict(sorted(by_family_local.items())),
            "output": str(OUT_PARQUET).replace("\\", "/"),
            "capture_dir": str(RAW_ROOT / stamp).replace("\\", "/"),
            "api_base": "https://gateway.polymarket.us",
            "sdk": "polymarket-us",
            "live_order": False,
            "training_feature": False,
            "note": (
                "Polymarket US SDK (search + events + BBO long/short). "
                "Catalog is checkpointed before BBO so a stalled enrich still leaves today's book. "
                "Global Gamma excluded from desk (D-051). Paper only."
            ),
        }
        write_json(root / OUT_JSON, summary_local)
        print(
            json.dumps(
                {
                    "ok": True,
                    "checkpoint": checkpoint,
                    "n_nfl_prop_rows": summary_local["n_nfl_prop_rows"],
                    "n_joined": summary_local["n_joined"],
                    "n_bbo_enriched": summary_local["n_bbo_enriched"],
                    "by_scope": by_scope_local,
                }
            ),
            flush=True,
        )
        return summary_local

    # Land today's catalog mids first — if BBO hangs/killed later, desk still has fresh lines.
    summary = _write_rows(n_bbo_enriched=0, checkpoint="catalog")

    n_bbo = 0
    if args.enrich_bbo and args.bbo_limit > 0:
        game_first = sorted(
            rows, key=lambda r: 0 if str(r.get("market_scope")) == "game" else 1
        )
        n_bbo = _apply_bbo_prices(
            us_client, game_first, limit=args.bbo_limit, wall_timeout_sec=float(args.bbo_wall_sec)
        )
        summary = _write_rows(n_bbo_enriched=n_bbo, checkpoint="bbo")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
