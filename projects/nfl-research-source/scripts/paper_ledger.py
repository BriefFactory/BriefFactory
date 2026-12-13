"""Persistent paper ledger: merge fills across Refresh + settle game props.

GUI tracker reads reports/paper-ledger-props-latest.*. History lives in
data/canonical/paper-ledger-history.parquet so SETTLED rows survive desk rebuilds.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from espn_live_box_outcomes import (
    build_espn_week_outcomes,
    lookup_player_stats,
    names_match,
    outcome_for_family,
    outcomes_lookup,
)
from paper_prop_diagnostics import STAKE_USD, paper_pnl
from schedule_kickoffs import norm_team

HISTORY_PARQUET = Path("data/canonical/paper-ledger-history.parquet")
LEDGER_CSV = Path("reports/paper-ledger-props-latest.csv")
LEDGER_JSON = Path("reports/paper-ledger-props-latest.json")

SETTLEABLE_FAMILIES = frozenset(
    {
        "passing_yards",
        "passing_tds",
        "completions",
        "attempts",
        "pass_attempts",
        "interceptions",
        "rushing_yards",
        "rushing_tds",
        "rushing_attempts",
        "rush_attempts",
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "longest_reception",
        "longest_rush",
        "field_goals",
        "fantasy_points_ppr",
        "scrimmage_yards",
        "anytime_td",
        "first_td",
        "team_first_td",
    }
)

# Prior missing-player voids can be re-opened and graded as DNP=0 / fuzzy rematch.
RESETTLE_VOID_SOURCES = frozenset({"espn_box_missing_player"})


def fill_key(row: dict[str, Any] | pd.Series) -> str:
    parts = [
        str(row.get("player_id") or ""),
        str(row.get("prop_family") or ""),
        str(row.get("market_line") or ""),
        str(row.get("paper_side") or ""),
        str(row.get("paper_venue") or ""),
        str(row.get("kickoff_utc") or ""),
        str(row.get("market_ticker") or row.get("market_id") or ""),
        str(row.get("market_scope") or ""),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def ensure_fill_keys(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    if "fill_key" not in work.columns:
        work["fill_key"] = [fill_key(r) for _, r in work.iterrows()]
    else:
        missing = work["fill_key"].isna() | (work["fill_key"].astype(str).str.len() == 0)
        if missing.any():
            work.loc[missing, "fill_key"] = [
                fill_key(r) for _, r in work.loc[missing].iterrows()
            ]
    return work


def load_history(root: Path) -> pd.DataFrame:
    path = root / HISTORY_PARQUET
    if not path.is_file():
        return pd.DataFrame()
    try:
        return ensure_fill_keys(pd.read_parquet(path))
    except Exception:
        return pd.DataFrame()


def seed_history_from_freezes(root: Path, history: pd.DataFrame) -> pd.DataFrame:
    """Recover OPEN fills wiped by Refresh from opening-freeze ledger copies."""
    freeze_root = root / "data" / "processed" / "paper-opening-freezes"
    if not freeze_root.is_dir():
        return history
    frames = [history] if history is not None and not history.empty else []
    for led in sorted(freeze_root.glob("*/ledger.csv")):
        try:
            df = pd.read_csv(led)
        except Exception:
            continue
        if df.empty:
            continue
        df = ensure_fill_keys(df)
        df["ledger_source"] = f"freeze:{led.parent.name}"
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    return dedupe_prefer_settled(merged)


def dedupe_prefer_settled(frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    work = ensure_fill_keys(frame)
    work["_rank"] = work["status"].astype(str).str.upper().map(
        {"SETTLED": 0, "VOID": 1, "OPEN": 2}
    ).fillna(3)
    if "settled_at_utc" in work.columns:
        work["_settled_ts"] = pd.to_datetime(work["settled_at_utc"], utc=True, errors="coerce")
    else:
        work["_settled_ts"] = pd.NaT
    work = work.sort_values(["fill_key", "_rank", "_settled_ts"], ascending=[True, True, False])
    out = work.drop_duplicates(subset=["fill_key"], keep="first").drop(
        columns=["_rank", "_settled_ts"], errors="ignore"
    )
    return out.reset_index(drop=True)


def merge_new_fills(history: pd.DataFrame, new_fills: pd.DataFrame) -> pd.DataFrame:
    """Append brand-new recommended fills; never clobber SETTLED/VOID."""
    hist = ensure_fill_keys(history) if history is not None else pd.DataFrame()
    fresh = ensure_fill_keys(new_fills) if new_fills is not None else pd.DataFrame()
    if fresh.empty:
        return hist
    if "status" not in fresh.columns:
        fresh["status"] = "OPEN"
    fresh["status"] = fresh["status"].fillna("OPEN")
    if "pnl_usd" not in fresh.columns:
        fresh["pnl_usd"] = pd.NA
    if hist.empty:
        fresh["ledger_source"] = fresh.get("ledger_source", "desk")
        return fresh.reset_index(drop=True)

    existing = set(hist["fill_key"].astype(str))
    add = fresh.loc[~fresh["fill_key"].astype(str).isin(existing)].copy()
    if add.empty:
        return hist.reset_index(drop=True)
    add["ledger_source"] = "desk"
    return pd.concat([hist, add], ignore_index=True)


def _kickoff_passed(kickoff: object, *, grace_hours: float = 3.5) -> bool:
    ts = pd.to_datetime(kickoff, utc=True, errors="coerce")
    if pd.isna(ts):
        return False
    now = datetime.now(timezone.utc)
    # Allow game to finish before settling.
    return now >= (ts.to_pydatetime() + pd.Timedelta(hours=grace_hours))


def _team_game_final(lookup: dict[tuple[str, str], dict[str, Any]], team: str | None) -> bool:
    team_u = norm_team(team) or ""
    if not team_u:
        return False
    return any(t == team_u for (t, _n) in lookup.keys())


def _cross_team_unique_match(
    lookup: dict[tuple[str, str], dict[str, Any]],
    *,
    player_name: str,
) -> dict[str, Any] | None:
    """If team on the fill is wrong, accept a unique fuzzy name hit across finals."""
    matches = [
        row
        for row in lookup.values()
        if names_match(player_name, row.get("player_name"))
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def settle_game_rows(ledger, *, espn_outcomes=None, grace_hours=3.5, verified_rules=None):
    """Legacy adapter: exact IDs and verified rules only; never reopen settled history."""
    from forecast_v2.policies import adjudicate
    if ledger is None or ledger.empty:
        return pd.DataFrame(), {"n_settled_now": 0, "n_open": 0, "n_void_now": 0}
    work = ensure_fill_keys(ledger)
    outcomes = espn_outcomes if espn_outcomes is not None else pd.DataFrame()
    count = 0
    for idx,row in work.iterrows():
        if row.get('status') != 'OPEN' or row.get('market_scope') != 'game':
            continue
        decision = adjudicate(row, outcomes, verified_rules or {})
        if decision['status'] not in {'SETTLED','VOID'}:
            work.at[idx,'settlement_review_reason'] = decision['reason']
            continue
        for key,value in decision.items():
            work.at[idx,key] = value
        work.at[idx,'settled_at_utc'] = datetime.now(timezone.utc).isoformat()
        count += 1
    return work, {"n_settled_now": count, "n_open": int(work.status.eq('OPEN').sum()),
                  "n_void_now": 0, "settle_source": "EXACT_EVENT_VERIFIED_ONLY"}


def ledger_summary(ledger: pd.DataFrame, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    work = ledger if ledger is not None else pd.DataFrame()
    status = work["status"].astype(str).str.upper() if not work.empty and "status" in work.columns else pd.Series(dtype=str)
    settled = work.loc[status == "SETTLED"] if not work.empty else work
    pnl = pd.to_numeric(settled["pnl_usd"], errors="coerce") if not settled.empty and "pnl_usd" in settled.columns else pd.Series(dtype=float)
    out = {
        "n_rows": int(len(work)),
        "n_open": int((status == "OPEN").sum()) if not status.empty else 0,
        "n_settled": int((status == "SETTLED").sum()) if not status.empty else 0,
        "n_void": int((status == "VOID").sum()) if not status.empty else 0,
        "pnl_usd": float(pnl.sum()) if not pnl.empty else 0.0,
        "n_game": int((work.get("market_scope") == "game").sum()) if not work.empty and "market_scope" in work.columns else 0,
        "n_season": int((work.get("market_scope") == "season").sum()) if not work.empty and "market_scope" in work.columns else 0,
        "artifact": str(LEDGER_CSV).replace("\\", "/"),
        "history": str(HISTORY_PARQUET).replace("\\", "/"),
        "live_order": False,
        "note": (
            "Persistent paper ledger. Game fills settle from ESPN finals + scoringPlays "
            "(first_td/team_first_td); DNP counts as 0. Season fills stay OPEN until season end."
        ),
    }
    if extra:
        out.update(extra)
    return out


def write_ledger_artifacts(root: Path, ledger: pd.DataFrame, summary: dict[str, Any]) -> None:
    hist = root / HISTORY_PARQUET
    csv = root / LEDGER_CSV
    js = root / LEDGER_JSON
    hist.parent.mkdir(parents=True, exist_ok=True)
    csv.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(hist, index=False)
    ledger.to_csv(csv, index=False)
    from common import write_json

    write_json(js, summary)
