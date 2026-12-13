"""Polymarket US NFL helpers — official polymarket-us SDK (Ed25519), gateway.polymarket.us.

Paper/research reads only. No live orders.
International Gamma/CLOB (polymarket.com) is not used for desk quotes.
"""

from __future__ import annotations

import time
from typing import Any

from polymarket_us_creds import load_polymarket_us_creds

SLEEP_US = 0.05
GATEWAY_NOTE = "https://gateway.polymarket.us"
BBO_CALL_TIMEOUT_SEC = 8.0


def _amount(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("value")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN
        return None
    return out


def bbo_long_px(bbo: dict[str, Any]) -> float | None:
    """Long-side price from /v1/markets/{slug}/bbo.

    For Yes/No player props, long is typically the Yes / Over instrument.
    For team markets, long is NOT always home — inspect marketSides.
    """
    md = bbo.get("marketData") if isinstance(bbo, dict) else None
    if not isinstance(md, dict):
        return None
    sample = md.get("lastPriceSample") if isinstance(md.get("lastPriceSample"), dict) else {}
    return (
        _amount(md.get("longQuote"))
        or _amount(sample.get("longPx"))
        or _amount(md.get("currentPx"))
        or _amount(md.get("lastTradePx"))
    )


def bbo_short_px(bbo: dict[str, Any], long_px: float | None = None) -> float | None:
    md = bbo.get("marketData") if isinstance(bbo, dict) else None
    if not isinstance(md, dict):
        return None
    sample = md.get("lastPriceSample") if isinstance(md.get("lastPriceSample"), dict) else {}
    short = _amount(md.get("shortQuote")) or _amount(sample.get("shortPx"))
    if short is not None:
        return short
    if long_px is None:
        long_px = bbo_long_px(bbo)
    if long_px is not None:
        return max(0.0, min(1.0, 1.0 - float(long_px)))
    return None


def bbo_bid_ask(bbo: dict[str, Any]) -> tuple[float | None, float | None]:
    """Best-effort yes bid/ask from BBO payload when present."""
    md = bbo.get("marketData") if isinstance(bbo, dict) else None
    if not isinstance(md, dict):
        return None, None
    bid = _amount(md.get("longBid")) or _amount(md.get("bestBid")) or _amount(md.get("bid"))
    ask = _amount(md.get("longAsk")) or _amount(md.get("bestAsk")) or _amount(md.get("ask"))
    return bid, ask


class PolymarketUSNflClient:
    """Thin NFL helper over polymarket_us.PolymarketUS (read-only quotes)."""

    def __init__(self, *, required_creds: bool = True) -> None:
        from polymarket_us import PolymarketUS

        creds = load_polymarket_us_creds(required=required_creds)
        if creds is None:
            raise RuntimeError("Polymarket US credentials missing")
        key_id, secret = creds
        self._client = PolymarketUS(key_id=key_id, secret_key=secret)
        self._bbo_cache: dict[str, dict[str, Any]] = {}

    @property
    def raw(self):
        return self._client

    def search_events(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """GET /v1/search via SDK."""
        try:
            from polymarket_us.types.search import SearchParams

            payload = self._client.search.query(SearchParams(query=query, limit=limit))
        except Exception:
            payload = self._client.search.query({"q": query, "limit": limit})
        time.sleep(SLEEP_US)
        if not isinstance(payload, dict):
            return []
        events = payload.get("events") or []
        return [e for e in events if isinstance(e, dict)]

    def bbo(self, slug: str) -> dict[str, Any]:
        """GET /v1/markets/{slug}/bbo via SDK (hard timeout — Refresh must not hang)."""
        if slug in self._bbo_cache:
            return self._bbo_cache[slug]
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(self._client.markets.bbo, slug)
            try:
                payload = fut.result(timeout=BBO_CALL_TIMEOUT_SEC)
            except FuturesTimeout as exc:
                raise TimeoutError(f"Polymarket US BBO timed out after {BBO_CALL_TIMEOUT_SEC}s: {slug}") from exc
        time.sleep(SLEEP_US)
        out = payload if isinstance(payload, dict) else {}
        self._bbo_cache[slug] = out
        return out

    def enrich_yes_from_bbo(self, market: dict[str, Any]) -> dict[str, Any]:
        """Attach yes/no from BBO long/short onto a market dict (copy)."""
        slug = str(market.get("slug") or "")
        if not slug:
            return dict(market)
        out = dict(market)
        try:
            bbo = self.bbo(slug)
        except Exception as exc:  # noqa: BLE001
            out["bbo_error"] = str(exc)[:200]
            return out
        long_px = bbo_long_px(bbo)
        short_px = bbo_short_px(bbo, long_px)
        bid, ask = bbo_bid_ask(bbo)
        if long_px is not None:
            out["yes_price"] = long_px
            out["over_price"] = long_px
            out["bbo_long_px"] = long_px
        if short_px is not None:
            out["no_price"] = short_px
            out["under_price"] = short_px
            out["bbo_short_px"] = short_px
        if bid is not None:
            out["yes_bid"] = bid
            out["bestBidQuote"] = {"value": str(bid), "currency": "USD"}
        if ask is not None:
            out["yes_ask"] = ask
            out["bestAskQuote"] = {"value": str(ask), "currency": "USD"}
        out["bbo_enriched"] = True
        return out
