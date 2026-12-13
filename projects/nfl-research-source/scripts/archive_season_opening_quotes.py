"""Archive immutable season-prop opening quotes from stamped Kalshi captures
plus open Polymarket season ladders from the in-lane Gamma canonical.

Prices remain comparison-only (D-003). No live orders.
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, write_json  # noqa: E402
from kalshi_player_props import series_meta  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from paper_prop_diagnostics import market_yes_mid  # noqa: E402

OUT_DIR = Path("data/processed/season-opening-quotes")
OUT_LATEST = Path("data/processed/season-opening-quotes-latest.parquet")
OUT_JSON = Path("reports/season-opening-quotes-latest.json")
OUT_MD = Path("reports/season-opening-quotes-latest.md")
CANONICAL = Path("data/canonical/kalshi-player-props.parquet")
CANONICAL_POLY = Path("data/canonical/polymarket-us-player-props.parquet")


def _money(value: object) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rows_from_raw_stamp(stamp_dir: Path) -> list[dict]:
    markets_dir = stamp_dir / "markets"
    if not markets_dir.is_dir():
        return []
    as_of = stamp_dir.name
    # Prefer ISO-ish from stamp: 20260830T003758Z -> 2026-08-30T00:37:58Z
    try:
        as_of_utc = (
            f"{as_of[0:4]}-{as_of[4:6]}-{as_of[6:8]}T"
            f"{as_of[9:11]}:{as_of[11:13]}:{as_of[13:15]}Z"
        )
    except Exception:
        as_of_utc = as_of

    out: list[dict] = []
    for path in sorted(markets_dir.glob("KXNFLSEASON*_open.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        markets = payload if isinstance(payload, list) else payload.get("markets") or []
        series = path.name.split("_", 1)[0]
        family, scope = series_meta(series)
        if scope != "season" or not family:
            continue
        for m in markets:
            row = {
                "as_of_utc": as_of_utc,
                "capture_stamp": as_of,
                "venue": "kalshi",
                "series_ticker": series,
                "market_ticker": m.get("ticker"),
                "event_ticker": m.get("event_ticker"),
                "prop_family": family,
                "market_scope": "season",
                "market_line": _money(m.get("floor_strike")),
                "status": m.get("status"),
                "yes_bid": _money(m.get("yes_bid_dollars")),
                "yes_ask": _money(m.get("yes_ask_dollars")),
                "last_price": _money(m.get("last_price_dollars")),
                "open_time": m.get("open_time"),
                "close_time": m.get("close_time"),
                "title": m.get("title"),
                "source_file": path.name,
                "training_feature": False,
            }
            mid = market_yes_mid(row)
            row["mid"] = mid
            if row["market_ticker"]:
                out.append(row)
    return out


def _rows_from_canonical(root: Path, as_of_utc: str) -> list[dict]:
    path = root / CANONICAL
    if not path.is_file():
        return []
    df = pd.read_parquet(path)
    season = df[df["market_scope"].astype(str) == "season"].copy()
    if season.empty:
        return []
    out: list[dict] = []
    for rec in season.to_dict(orient="records"):
        row = {
            "as_of_utc": as_of_utc,
            "capture_stamp": "canonical_latest",
            "venue": "kalshi",
            "series_ticker": rec.get("series_ticker"),
            "market_ticker": rec.get("market_ticker"),
            "event_ticker": rec.get("event_ticker"),
            "prop_family": rec.get("prop_family"),
            "market_scope": "season",
            "market_line": rec.get("market_line"),
            "status": rec.get("status"),
            "yes_bid": rec.get("yes_bid"),
            "yes_ask": rec.get("yes_ask"),
            "last_price": rec.get("last_price"),
            "open_time": rec.get("open_time"),
            "close_time": rec.get("close_time"),
            "title": rec.get("question"),
            "player_id": rec.get("player_id"),
            "identity_status": rec.get("identity_status"),
            "source_file": "kalshi-player-props.parquet",
            "training_feature": False,
        }
        row["mid"] = market_yes_mid(row)
        out.append(row)
    return out


def _rows_from_polymarket_canonical(root: Path, as_of_utc: str) -> list[dict]:
    """Archive open Polymarket season ladder mids (Yes = at-least line)."""
    path = root / CANONICAL_POLY
    if not path.is_file():
        return []
    df = pd.read_parquet(path)
    season = df[
        (df["market_scope"].astype(str).str.lower() == "season")
        & (~df.get("closed", pd.Series(False, index=df.index)).fillna(False))
        & df["market_line"].notna()
    ].copy()
    if season.empty:
        return []
    out: list[dict] = []
    for rec in season.to_dict(orient="records"):
        mid = rec.get("yes_price")
        if mid is None or (isinstance(mid, float) and pd.isna(mid)):
            mid = rec.get("over_price")
        row = {
            "as_of_utc": as_of_utc,
            "capture_stamp": "polymarket_us_canonical_latest",
            "venue": "polymarket_us",
            "series_ticker": rec.get("event_slug"),
            "market_ticker": str(rec.get("market_ticker") or rec.get("market_slug") or rec.get("market_id") or ""),
            "event_ticker": rec.get("event_id"),
            "prop_family": rec.get("prop_family"),
            "market_scope": "season",
            "market_line": rec.get("market_line"),
            "status": "open",
            "yes_bid": rec.get("yes_bid"),
            "yes_ask": rec.get("yes_ask") if rec.get("yes_ask") is not None else mid,
            "last_price": mid,
            "yes_price": mid,
            "open_time": None,
            "close_time": None,
            "title": rec.get("question"),
            "player_id": rec.get("player_id"),
            "identity_status": rec.get("identity_status"),
            "source_file": "polymarket-us-player-props.parquet",
            "training_feature": False,
        }
        row["mid"] = market_yes_mid(row)
        if row["market_ticker"]:
            out.append(row)
    return out


def _rows_from_prior_archives(root: Path) -> list[dict]:
    """Reload prior stamped archives so later null-mid snapshots cannot erase history."""
    prior_root = root / OUT_DIR
    if not prior_root.is_dir():
        return []
    frames: list[pd.DataFrame] = []
    for path in sorted(prior_root.glob("*/quotes.parquet")):
        try:
            frame = pd.read_parquet(path)
        except Exception:
            continue
        if frame.empty:
            continue
        # Drop role tags; rebuild earliest/latest after merge.
        if "quote_role" in frame.columns:
            frame = frame.drop(columns=["quote_role"])
        frames.append(frame)
    if not frames:
        return []
    merged = pd.concat(frames, ignore_index=True, sort=False)
    return merged.to_dict(orient="records")


def _opening_role_views(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefer liquid mids when choosing earliest/latest per ticker.

    Otherwise a later capture with wide/missing book (mid=null) overwrites an
    earlier liquid opening mid and Stage C join rate collapses.
    """
    work = frame.copy()
    work["as_of_utc"] = work["as_of_utc"].astype(str)
    work = work.sort_values(["market_ticker", "as_of_utc"])
    liquid = work[work["mid"].notna()]

    def _prefer_liquid(keep: str) -> pd.DataFrame:
        liq = liquid.drop_duplicates("market_ticker", keep=keep)
        any_row = work.drop_duplicates("market_ticker", keep=keep)
        # Liquid first so drop_duplicates keeps the liquid mid when both exist.
        return pd.concat([liq, any_row], ignore_index=True).drop_duplicates(
            "market_ticker", keep="first"
        )

    earliest = _prefer_liquid("first")
    earliest["quote_role"] = "earliest_in_lane"
    latest = _prefer_liquid("last")
    latest["quote_role"] = "latest_in_lane"
    return pd.concat([earliest, latest], ignore_index=True)


def archive(root: Path) -> dict:
    raw_root = root / "data" / "raw" / "kalshi"
    rows: list[dict] = []
    stamps: list[str] = []
    if raw_root.is_dir():
        for stamp_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
            batch = _rows_from_raw_stamp(stamp_dir)
            if batch:
                stamps.append(stamp_dir.name)
                rows.extend(batch)

    as_of = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    # Prior stamped archives + canonical latest so desk tickers stay covered.
    rows.extend(_rows_from_prior_archives(root))
    rows.extend(_rows_from_canonical(root, as_of))
    rows.extend(_rows_from_polymarket_canonical(root, as_of))
    # International Gamma season ladders (venue=polymarket) still on some freezes.
    intl = root / "data" / "canonical" / "polymarket-player-props.parquet"
    if intl.is_file():
        df = pd.read_parquet(intl)
        season = df[
            (df["market_scope"].astype(str).str.lower() == "season")
            & df["market_line"].notna()
        ].copy()
        for rec in season.to_dict(orient="records"):
            mid = rec.get("yes_price")
            if mid is None or (isinstance(mid, float) and pd.isna(mid)):
                mid = rec.get("over_price")
            ticker = str(rec.get("market_ticker") or rec.get("market_slug") or rec.get("market_id") or "")
            if not ticker:
                continue
            row = {
                "as_of_utc": as_of,
                "capture_stamp": "polymarket_gamma_canonical_latest",
                "venue": "polymarket",
                "series_ticker": rec.get("event_slug"),
                "market_ticker": ticker,
                "event_ticker": rec.get("event_id"),
                "prop_family": rec.get("prop_family"),
                "market_scope": "season",
                "market_line": rec.get("market_line"),
                "status": "closed" if rec.get("closed") else "open",
                "yes_bid": rec.get("yes_bid"),
                "yes_ask": rec.get("yes_ask") if rec.get("yes_ask") is not None else mid,
                "last_price": mid,
                "yes_price": mid,
                "open_time": None,
                "close_time": None,
                "title": rec.get("question"),
                "player_id": rec.get("player_id"),
                "identity_status": rec.get("identity_status"),
                "source_file": "polymarket-player-props.parquet",
                "training_feature": False,
            }
            row["mid"] = market_yes_mid(row)
            rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise SystemExit("no season opening quotes found; run Kalshi/Polymarket capture first")

    # Collapse duplicate history rows before choosing opening roles.
    subset = [c for c in ("market_ticker", "as_of_utc", "capture_stamp", "mid") if c in frame.columns]
    if subset:
        frame = frame.drop_duplicates(subset=subset, keep="last")

    archived = _opening_role_views(frame)

    stamp = utc_now().strftime("%Y%m%dT%H%M%SZ")
    out_dir = root / OUT_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    liquid = archived[archived["mid"].notna()]
    latest = archived[archived["quote_role"] == "latest_in_lane"]
    summary = {
        "created_at_utc": as_of,
        "decision": "D-031",
        "n_rows": int(len(archived)),
        "n_unique_tickers": int(archived["market_ticker"].nunique()),
        "n_liquid_mids": int(liquid["market_ticker"].nunique()),
        "n_raw_stamps_with_season_opens": len(stamps),
        "raw_stamps": stamps,
        "by_family_latest": (
            latest.groupby("prop_family").size().astype(int).to_dict()
            if not latest.empty
            else {}
        ),
        "live_order": False,
        "training_feature": False,
        "note": (
            "Immutable archive of Kalshi + Polymarket season ladder quotes. "
            "earliest/latest_in_lane prefer liquid mids so later null-mid "
            "snapshots cannot erase opening evidence. Prices are not features."
        ),
        "artifacts": {
            "archive_dir": str(OUT_DIR / stamp).replace("\\", "/"),
            "latest_parquet": str(OUT_LATEST).replace("\\", "/"),
        },
    }

    for path, kind, payload in [
        (out_dir / "quotes.parquet", "parquet", archived),
        (out_dir / "summary.json", "json", summary),
        (root / OUT_LATEST, "parquet", archived),
        (root / OUT_JSON, "json", summary),
        (
            root / OUT_MD,
            "md",
            (
                f"# Season opening quotes archive\n\n"
                f"- as_of: **{as_of}**\n"
                f"- unique tickers: {summary['n_unique_tickers']}\n"
                f"- liquid mids: {summary['n_liquid_mids']}\n"
                f"- raw stamps with opens: {stamps}\n"
                f"- live_order: false\n"
            ),
        ),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "parquet":
            payload.to_parquet(path, index=False)
        elif kind == "json":
            write_json(path, payload)
        else:
            path.write_text(payload, encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)
    summary = archive(root)
    print(json.dumps({"ok": True, **{k: summary[k] for k in (
        "n_unique_tickers", "n_liquid_mids", "n_raw_stamps_with_season_opens"
    )}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
