"""Pull Polymarket US open positions + today's trades (read-only).

Credentials from gitignored .env (POLYMARKET_KEY_ID / POLYMARKET_SECRET_KEY).
Never prints secrets. Writes reports/polymarket-us-positions-today.json.
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from polymarket_us_creds import load_polymarket_us_creds  # noqa: E402

OUT_JSON = Path("reports/polymarket-us-positions-today.json")
ET = timezone(timedelta(hours=-4))


def _amt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("value")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:
        return None
    return out


def _client():
    from polymarket_us import PolymarketUS

    key_id, secret = load_polymarket_us_creds(required=True)
    return PolymarketUS(key_id=key_id, secret_key=secret), key_id


def _paginate_positions(client) -> dict[str, dict[str, Any]]:
    positions: dict[str, dict[str, Any]] = {}
    cursor = None
    for _ in range(40):
        params: dict[str, Any] = {"limit": 100}
        if cursor:
            params["cursor"] = cursor
        resp = client.portfolio.positions(params)
        chunk = resp.get("positions") or {}
        if isinstance(chunk, dict):
            positions.update(chunk)
        if resp.get("eof") or not resp.get("nextCursor"):
            break
        cursor = resp.get("nextCursor")
    return positions


def _trades_today(client, today) -> list[dict[str, Any]]:
    acts: list[dict[str, Any]] = []
    cursor = None
    for _ in range(40):
        params: dict[str, Any] = {
            "limit": 100,
            "sortOrder": "SORT_ORDER_DESCENDING",
            "types": ["ACTIVITY_TYPE_TRADE"],
        }
        if cursor:
            params["cursor"] = cursor
        resp = client.portfolio.activities(params)
        batch = resp.get("activities") or []
        hit_older = False
        for row in batch:
            trade = row.get("trade") or {}
            ts = trade.get("createTime") or trade.get("updateTime") or ""
            try:
                day = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(ET).date()
            except Exception:
                day = None
            if day == today:
                acts.append(row)
            elif day is not None and day < today:
                hit_older = True
        if hit_older or resp.get("eof") or not resp.get("nextCursor") or not batch:
            break
        cursor = resp.get("nextCursor")
    return acts


def _market_question(client, slug: str, cache: dict[str, str]) -> str | None:
    if slug in cache:
        return cache[slug]
    try:
        payload = client.markets.retrieve_by_slug(slug)
        market = payload.get("market") if isinstance(payload, dict) else {}
        q = (market or {}).get("question") or (market or {}).get("title")
        if q:
            cache[slug] = str(q)
            return cache[slug]
    except Exception:
        pass
    cache[slug] = ""
    return None


def _enrich_legs(client, pos: dict[str, Any], cache: dict[str, str]) -> list[dict[str, Any]]:
    legs = pos.get("comboLegDetails") or []
    out: list[dict[str, Any]] = []
    for leg in legs:
        if not isinstance(leg, dict):
            continue
        slug = str(leg.get("slug") or "")
        q = _market_question(client, slug, cache) if slug else None
        out.append(
            {
                "slug": slug,
                "outcome": leg.get("outcome"),
                "event": leg.get("eventSlug"),
                "title": leg.get("title"),
                "question": q or leg.get("title") or slug,
            }
        )
    return out


def build_report() -> dict[str, Any]:
    client, key_id = _client()
    today = datetime.now(ET).date()
    balances = client.account.balances()
    positions = _paginate_positions(client)
    trades = _trades_today(client, today)
    qcache: dict[str, str] = {}

    pos_rows: list[dict[str, Any]] = []
    for slug, pos in positions.items():
        md = pos.get("marketMetadata") or {}
        net = _amt(pos.get("netPositionDecimal")) or _amt(pos.get("netPosition"))
        if net is None or abs(float(net)) < 1e-9:
            continue
        question = _market_question(client, str(slug), qcache)
        legs = _enrich_legs(client, pos, qcache)
        title = question or md.get("title") or md.get("question") or slug
        if legs and not question:
            title = "COMBO: " + " + ".join(
                (leg.get("question") or "").replace("Will ", "").replace("?", "") for leg in legs
            )
        pos_rows.append(
            {
                "slug": slug,
                "title": title,
                "question": question,
                "outcome": md.get("outcome"),
                "event": md.get("eventSlug") or md.get("eventName"),
                "netPosition": net,
                "qtyBought": _amt(pos.get("qtyBoughtDecimal")) or _amt(pos.get("qtyBought")),
                "qtySold": _amt(pos.get("qtySoldDecimal")) or _amt(pos.get("qtySold")),
                "cost": _amt(pos.get("cost")),
                "cashValue": _amt(pos.get("cashValue")),
                "realized": _amt(pos.get("realized")),
                "avgPx": _amt(pos.get("avgPx")),
                "side": "LONG" if float(net) > 0 else "SHORT",
                "expired": pos.get("expired"),
                "updateTime": pos.get("updateTime"),
                "combo_legs": legs,
            }
        )
    pos_rows.sort(key=lambda r: abs(float(r["netPosition"])), reverse=True)

    trade_rows: list[dict[str, Any]] = []
    for row in trades:
        trade = row.get("trade") or {}
        slug = trade.get("marketSlug")
        q = _market_question(client, str(slug), qcache) if slug else None
        create = trade.get("createTime")
        create_et = None
        if create:
            try:
                create_et = (
                    datetime.fromisoformat(create.replace("Z", "+00:00")).astimezone(ET).isoformat()
                )
            except Exception:
                create_et = create
        trade_rows.append(
            {
                "id": trade.get("id"),
                "slug": slug,
                "title": q or slug,
                "createTime_et": create_et,
                "price": _amt(trade.get("price")),
                "qty": _amt(trade.get("qty")),
                "costBasis": _amt(trade.get("costBasis")),
                "realizedPnl": _amt(trade.get("realizedPnl")),
                "state": trade.get("state"),
                "isAggressor": trade.get("isAggressor"),
            }
        )

    return {
        "ok": True,
        "as_of_et": datetime.now(ET).isoformat(),
        "today_et": str(today),
        "key_id_prefix": key_id[:8],
        "balances": balances,
        "n_open_positions": len(pos_rows),
        "n_trades_today": len(trade_rows),
        "positions": pos_rows,
        "trades_today": trade_rows,
        "note": "Read-only. Secrets only in gitignored .env — never commit.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    report = build_report()
    out = root / OUT_JSON
    assert_lane06_write_allowed(out, root=root)
    write_json(out, report)
    print(
        json.dumps(
            {
                "ok": True,
                "n_open_positions": report["n_open_positions"],
                "n_trades_today": report["n_trades_today"],
                "output": str(OUT_JSON).replace("\\", "/"),
            }
        )
    )
    for row in report["positions"]:
        legs = row.get("combo_legs") or []
        print(f"- {row['side']} {row['netPosition']} @ cost ${row['cost']} | {row['title']}")
        for leg in legs:
            print(f"    YES: {leg.get('question')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
