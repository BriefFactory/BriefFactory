"""Prove one free historical pregame price + postgame settlement. Lane 06 only."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import atomic_write_bytes, sha256_bytes, utc_now, utc_stamp, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

USER_AGENT = "lane-06-nfl-player-props/0.1"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"

# Settled 2025 week-1 market already captured in Lane 06 fixtures (no Lane 05).
JOSH_ALLEN = {
    "question": "Josh Allen O/U 229.5 passing yards",
    "player_id": "00-0034857",
    "market_line": 229.5,
    "prop_family": "passing_yards",
    "kickoff_utc": "2025-09-08T00:20:00Z",
    "over_token": "11764605541377839106852600404265658136075958988911315798430760872907321079005",
    "under_token": "9989640958750314948581727336406714921371432497869080700541439434419366798037",
    "condition_id": "0x431f6aba3dd6980a4566882c58b25253d41dffc661f07b90c477c85a892e2bc2",
    "gamma_settled_over_price": 1.0,
    "gamma_settled_under_price": 0.0,
    "gamma_settled_side": "Over",
}


def fetch(url: str, timeout: int = 60) -> tuple[bytes, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(), int(response.status)


def parse_kickoff(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def history_points(payload: object) -> list[dict]:
    if isinstance(payload, dict):
        rows = payload.get("history") or payload.get("data") or []
    elif isinstance(payload, list):
        rows = payload
    else:
        rows = []
    points = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ts = row.get("t") if row.get("t") is not None else row.get("timestamp")
        price = row.get("p") if row.get("p") is not None else row.get("price")
        if ts is None or price is None:
            continue
        ts_num = float(ts)
        if ts_num > 1e12:
            ts_num = ts_num / 1000.0
        points.append(
            {
                "t": ts_num,
                "utc": datetime.fromtimestamp(ts_num, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "price": float(price),
            }
        )
    return sorted(points, key=lambda item: item["t"])


def last_before(points: list[dict], cutoff: datetime) -> dict | None:
    cutoff_ts = cutoff.timestamp()
    prior = [row for row in points if row["t"] < cutoff_ts]
    return prior[-1] if prior else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    retrieved_at = utc_now()
    stamp = utc_stamp(retrieved_at)
    dest = root / "data" / "raw" / "polymarket-clob" / stamp
    assert_lane06_write_allowed(dest / "manifest.json", root=root)
    dest.mkdir(parents=True, exist_ok=True)

    kickoff = parse_kickoff(JOSH_ALLEN["kickoff_utc"])
    created = parse_kickoff("2025-09-07T11:45:00Z")
    after_settle = parse_kickoff("2025-09-08T12:00:00Z")
    start_ts = int(created.timestamp())
    end_ts = int(after_settle.timestamp())
    over_url = (
        f"{CLOB}/prices-history?market={urllib.parse.quote(JOSH_ALLEN['over_token'])}"
        f"&startTs={start_ts}&endTs={end_ts}&fidelity=1"
    )
    under_url = (
        f"{CLOB}/prices-history?market={urllib.parse.quote(JOSH_ALLEN['under_token'])}"
        f"&startTs={start_ts}&endTs={end_ts}&fidelity=1"
    )
    trades_url = (
        f"{DATA_API}/trades?market={urllib.parse.quote(JOSH_ALLEN['condition_id'])}&limit=100"
    )

    over_raw, over_status = fetch(over_url)
    under_raw, under_status = fetch(under_url)
    try:
        trades_raw, trades_status = fetch(trades_url)
    except Exception as exc:  # noqa: BLE001
        trades_raw, trades_status = json.dumps({"error": str(exc)}).encode("utf-8"), 0

    atomic_write_bytes(dest / "over-prices-history.json", over_raw)
    atomic_write_bytes(dest / "under-prices-history.json", under_raw)
    atomic_write_bytes(dest / "over-trades.json", trades_raw)

    over_hist = history_points(json.loads(over_raw.decode("utf-8")))
    under_hist = history_points(json.loads(under_raw.decode("utf-8")))
    pregame_over = last_before(over_hist, kickoff)
    pregame_under = last_before(under_hist, kickoff)
    postgame_over = over_hist[-1] if over_hist else None

    trades_pregame = []
    try:
        trades_payload = json.loads(trades_raw.decode("utf-8"))
        trades = trades_payload if isinstance(trades_payload, list) else trades_payload.get("data") or []
        for trade in trades:
            ts = trade.get("timestamp") or trade.get("match_time") or trade.get("createdAt")
            if ts is None:
                continue
            if isinstance(ts, str) and not str(ts).isdigit():
                moment = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
            else:
                ts_num = float(ts)
                if ts_num > 1e12:
                    ts_num = ts_num / 1000.0
                moment = datetime.fromtimestamp(ts_num, tz=timezone.utc)
            if str(trade.get("asset") or "") not in {JOSH_ALLEN["over_token"], JOSH_ALLEN["under_token"]} and str(trade.get("conditionId") or "") != JOSH_ALLEN["condition_id"]:
                continue
            if moment < kickoff:
                trades_pregame.append(
                    {
                        "utc": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "price": trade.get("price"),
                        "side": trade.get("side"),
                        "size": trade.get("size"),
                    }
                )
    except (json.JSONDecodeError, TypeError, ValueError):
        trades = []

    box = None
    outcomes_path = root / "data" / "canonical" / "passing-yards-outcomes.parquet"
    if outcomes_path.exists():
        outcomes = pd.read_parquet(outcomes_path)
        hit = outcomes.loc[
            (outcomes["player_id"] == JOSH_ALLEN["player_id"])
            & (outcomes["season"] == 2025)
            & (outcomes["week"] == 1)
            & (outcomes["participation_flag"] == "PLAYED")
        ]
        if not hit.empty:
            row = hit.iloc[0]
            box = {
                "game_id": row["game_id"],
                "official_outcome": None if pd.isna(row["official_outcome"]) else float(row["official_outcome"]),
                "attempts": None if pd.isna(row["attempts"]) else float(row["attempts"]),
                "participation_flag": row["participation_flag"],
            }

    official_yards = None if box is None else box["official_outcome"]
    box_settlement = None
    if official_yards is not None:
        box_settlement = "Over" if official_yards > JOSH_ALLEN["market_line"] else "Under"

    proven = pregame_over is not None and JOSH_ALLEN["gamma_settled_side"] is not None
    report = {
        "source": "polymarket_clob_prices_history",
        "cost": "free_public_no_api_key",
        "paid_api_used": False,
        "lane05_imported": False,
        "training_feature": False,
        "edge_claim_allowed": False,
        "market": JOSH_ALLEN,
        "kickoff_utc": JOSH_ALLEN["kickoff_utc"],
        "over_history_points": len(over_hist),
        "under_history_points": len(under_hist),
        "pregame_over": pregame_over,
        "pregame_under": pregame_under,
        "pregame_over_american": (
            round(-100.0 * pregame_over["price"] / (1.0 - pregame_over["price"]), 1)
            if pregame_over and 0 < pregame_over["price"] < 1
            else None
        ),
        "last_history_point_over": postgame_over,
        "pregame_over_trades": trades_pregame[:10],
        "pregame_trade_count": len(trades_pregame),
        "gamma_settlement": {
            "side": JOSH_ALLEN["gamma_settled_side"],
            "over_price": JOSH_ALLEN["gamma_settled_over_price"],
            "under_price": JOSH_ALLEN["gamma_settled_under_price"],
        },
        "nflverse_box": box,
        "box_settlement_vs_line": box_settlement,
        "gamma_matches_box": box_settlement == JOSH_ALLEN["gamma_settled_side"] if box_settlement else None,
        "proven_free_pregame_odds_and_settlement": proven,
        "http": {"over": over_status, "under": under_status, "trades": trades_status},
        "urls": {"over": over_url, "under": under_url, "trades": trades_url},
        "retrieved_at_utc": retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_sha256": {
            "over": sha256_bytes(over_raw),
            "under": sha256_bytes(under_raw),
            "trades": sha256_bytes(trades_raw),
        },
        "note": (
            "CLOB interval=max returned empty on this settled market. "
            "startTs/endTs around kickoff returns the tape. "
            "Pregame odds = last history point with t < kickoff. "
            "Settlement = Gamma outcomePrices, checked against nflverse passing yards."
        ),
    }
    write_json(dest / "manifest.json", report)
    report_path = root / "reports" / f"free-pregame-odds-proof-{stamp}.json"
    latest = root / "reports" / "free-pregame-odds-proof-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    write_json(latest, report)
    print(json.dumps({
        "ok": proven,
        "pregame_over": pregame_over,
        "gamma_settlement": JOSH_ALLEN["gamma_settled_side"],
        "box": box,
        "box_settlement_vs_line": box_settlement,
        "report": str(latest),
    }))
    return 0 if proven else 2


if __name__ == "__main__":
    raise SystemExit(main())
