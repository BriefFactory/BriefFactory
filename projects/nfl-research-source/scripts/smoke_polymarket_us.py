"""Smoke-test Polymarket US credentials + search + BBO (paper/read-only)."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from polymarket_us_creds import load_polymarket_us_creds  # noqa: E402
from polymarket_us_nfl import PolymarketUSNflClient, bbo_long_px, bbo_short_px  # noqa: E402


def main() -> int:
    key_id, _secret = load_polymarket_us_creds(required=True)
    client = PolymarketUSNflClient(required_creds=True)
    # Known open NFL game event pattern; search then BBO one player prop.
    events = client.search_events("NFL", limit=5)
    nfl_events = [
        e
        for e in events
        if str(e.get("slug") or "").startswith("nfl-")
        and len(str(e.get("slug") or "").split("-")) >= 5
    ]
    slug = None
    question = None
    long_px = short_px = None
    if nfl_events:
        ev = nfl_events[0]
        event_slug = str(ev.get("slug") or "")
        payload = client.raw.events.retrieve_by_slug(event_slug)
        event = payload.get("event") if isinstance(payload, dict) else {}
        markets = (event or {}).get("markets") or []
        prop = next(
            (
                m
                for m in markets
                if isinstance(m, dict)
                and str(m.get("sportsMarketType") or "").startswith("football_player")
            ),
            None,
        )
        if prop is None and markets:
            prop = markets[0] if isinstance(markets[0], dict) else None
        if prop:
            slug = str(prop.get("slug") or "")
            question = prop.get("question") or prop.get("title")
            bbo = client.bbo(slug)
            long_px = bbo_long_px(bbo)
            short_px = bbo_short_px(bbo, long_px)

    out = {
        "ok": bool(slug and long_px is not None),
        "key_id_prefix": key_id[:8],
        "sdk": "polymarket-us",
        "gateway": "https://gateway.polymarket.us",
        "n_search_events": len(events),
        "market_slug": slug,
        "question": question,
        "bbo_long_px": long_px,
        "bbo_short_px": short_px,
        "note": "long≈Yes for player props; long≠always home on team markets. Paper only.",
        "live_order": False,
    }
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
