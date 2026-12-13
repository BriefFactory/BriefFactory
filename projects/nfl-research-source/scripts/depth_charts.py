"""Depth-chart snapshot and change helpers. Listed rank is not starter truth."""

from __future__ import annotations

from typing import Any

import pandas as pd

WATCH_POS = frozenset({"QB", "RB", "WR", "TE", "K"})
KEY_COLS = ("team", "pos_abb", "pos_slot", "listed_rank")


def _clean_id(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "<na>", "none"}:
        return None
    return text


def current_slice(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "dt" not in frame.columns:
        return frame.copy()
    latest = frame["dt"].astype("string").max()
    return frame.loc[frame["dt"].astype("string") == latest].copy()


def snapshot_table(frame: pd.DataFrame, retrieved_at: str, source_manifest_id: str) -> pd.DataFrame:
    work = current_slice(frame)
    if work.empty:
        return work
    work = work.copy()
    work["player_id"] = work["gsis_id"].map(_clean_id) if "gsis_id" in work.columns else None
    work["identity_ok"] = work["player_id"].notna()
    work["listed_rank"] = pd.to_numeric(work.get("pos_rank"), errors="coerce")
    work["usable_as_pregame_starter"] = False
    work["source"] = "nflverse_depth_charts"
    work["retrieved_at_utc"] = retrieved_at
    work["source_manifest_id"] = source_manifest_id
    columns = [
        "dt",
        "team",
        "player_name",
        "player_id",
        "espn_id",
        "pos_grp",
        "pos_abb",
        "pos_name",
        "pos_slot",
        "listed_rank",
        "identity_ok",
        "usable_as_pregame_starter",
        "source",
        "source_manifest_id",
        "retrieved_at_utc",
    ]
    for col in columns:
        if col not in work.columns:
            work[col] = pd.NA
    return work[columns].drop_duplicates(subset=list(KEY_COLS) + ["player_id", "player_name"], keep="last")


def qb1_rows(snapshot: pd.DataFrame) -> pd.DataFrame:
    if snapshot.empty:
        return snapshot
    qb = snapshot.loc[
        (snapshot["pos_abb"].astype("string").str.upper() == "QB")
        & (pd.to_numeric(snapshot["listed_rank"], errors="coerce") == 1)
    ].copy()
    return qb.sort_values(["team", "player_id"])


def unique_qb1_teams(snapshot: pd.DataFrame) -> dict[str, Any]:
    qb = qb1_rows(snapshot)
    if qb.empty:
        return {"teams": 0, "unique_listed_qb1": 0, "ambiguous_teams": []}
    counts = qb.groupby("team")["player_id"].nunique(dropna=False)
    ambiguous = sorted(str(team) for team, n in counts.items() if int(n) != 1)
    return {
        "teams": int(qb["team"].nunique()),
        "unique_listed_qb1": int((counts == 1).sum()),
        "ambiguous_teams": ambiguous,
    }


def _key(row: pd.Series) -> tuple:
    return (
        str(row.get("team") or ""),
        str(row.get("pos_abb") or "").upper(),
        str(row.get("pos_slot") if row.get("pos_slot") is not None else ""),
        str(int(row["listed_rank"])) if pd.notna(row.get("listed_rank")) else "",
    )


def rank1_index(snapshot: pd.DataFrame) -> dict[tuple, dict[str, str | None]]:
    if snapshot.empty:
        return {}
    watch = snapshot.loc[
        snapshot["pos_abb"].astype("string").str.upper().isin(WATCH_POS)
        & (pd.to_numeric(snapshot["listed_rank"], errors="coerce") == 1)
    ]
    out: dict[tuple, dict[str, str | None]] = {}
    for _, row in watch.iterrows():
        out[_key(row)] = {
            "player_id": _clean_id(row.get("player_id")),
            "player_name": None if pd.isna(row.get("player_name")) else str(row.get("player_name")),
            "team": str(row.get("team") or ""),
            "pos_abb": str(row.get("pos_abb") or "").upper(),
        }
    return out


def diff_rank1(previous: pd.DataFrame | None, current: pd.DataFrame) -> list[dict[str, Any]]:
    prev_idx = rank1_index(previous) if previous is not None and not previous.empty else {}
    curr_idx = rank1_index(current)
    changes: list[dict[str, Any]] = []
    keys = sorted(set(prev_idx) | set(curr_idx))
    for key in keys:
        before = prev_idx.get(key)
        after = curr_idx.get(key)
        before_id = None if before is None else before["player_id"]
        after_id = None if after is None else after["player_id"]
        if before_id == after_id and (before or {}).get("player_name") == (after or {}).get("player_name"):
            continue
        team, pos_abb, pos_slot, _rank = key
        changes.append(
            {
                "team": team,
                "pos_abb": pos_abb,
                "pos_slot": pos_slot,
                "listed_rank": 1,
                "from_player_id": before_id,
                "from_player_name": None if before is None else before["player_name"],
                "to_player_id": after_id,
                "to_player_name": None if after is None else after["player_name"],
                "change_type": "added" if before is None else ("removed" if after is None else "replaced"),
            }
        )
    return changes
