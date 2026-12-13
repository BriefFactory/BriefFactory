"""Load Lane 06 research artifacts for the local GUI. Read-only."""

from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

LANE_ROOT = Path(__file__).resolve().parents[1]
EASTERN = ZoneInfo("America/New_York")
IDENTITY = Path("data/canonical/player-identity.parquet")

POS_FILTER_ALIASES = {
    "FB": "RB",
    "HB": "RB",
    "PK": "K",
}
SKILL_POS = ("QB", "RB", "WR", "TE", "K")

QB_WATCH_JSON = Path("reports/qb-watch-list-latest.json")
NAMED_WATCH = Path("data/processed/named-watch-list.parquet")
FORECAST_REPORT = Path("reports/box-score-forecasts-latest.json")
OURLADS_REPORT = Path("reports/ourlads-depth-chart-latest.json")
KALSHI_PARQUET = Path("data/canonical/kalshi-player-props.parquet")
KALSHI_REPORT = Path("reports/kalshi-nfl-player-props-join-latest.json")
POLY_PARQUET = Path("data/canonical/polymarket-player-props.parquet")
POLY_REPORT = Path("reports/gamma-nfl-player-props-join-latest.json")
WEEK1 = Path("reports/week1-readiness.json")
BETTING_READY = Path("reports/betting-readiness-latest.json")
PAPER_FREEZE = Path("reports/paper-opening-freeze-latest.json")

PAPER_DESK_PARQUET = Path("data/processed/paper-prop-desk.parquet")
PAPER_DESK_CSV = Path("reports/paper-prop-desk-latest.csv")
PAPER_DESK_JSON = Path("reports/paper-prop-desk-latest.json")
PAPER_BETS_CSV = Path("reports/paper-bets-to-place-latest.csv")
PAPER_BETS_JSON = Path("reports/paper-bets-to-place-latest.json")
PAPER_LEDGER_CSV = Path("reports/paper-ledger-props-latest.csv")
PAPER_LEDGER_JSON = Path("reports/paper-ledger-props-latest.json")


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def missing_core_artifacts(root: Path | None = None) -> list[str]:
    base = root or LANE_ROOT
    required = [
        QB_WATCH_JSON,
        NAMED_WATCH,
        FORECAST_REPORT,
    ]
    return [str(p).replace("\\", "/") for p in required if not (base / p).is_file()]


def missing_paper_desk_artifacts(root: Path | None = None) -> list[str]:
    base = root or LANE_ROOT
    required = [PAPER_DESK_PARQUET, PAPER_DESK_JSON]
    return [str(p).replace("\\", "/") for p in required if not (base / p).is_file()]


def load_week1_readiness(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / WEEK1)


def load_betting_readiness(root: Path | None = None) -> dict:
    base = root or LANE_ROOT
    import sys
    sys.path.insert(0,str(base/'scripts'))
    from forecast_v2.evidence import read_run
    try:
        folder,manifest = read_run(base)
    except (ValueError,OSError,KeyError):
        return {'honest_status':'RUN_INTEGRITY_FAILED','live_orders_armed':False,
                'desk_freshness':{'level':'fail','age_hours':None}}
    if folder:
        result = _read_json(folder/'readiness.json')
        age = (pd.Timestamp.now(tz='UTC')-pd.Timestamp(manifest['created_at_utc'])).total_seconds()/3600
        result['desk_freshness'] = {'age_hours':age,'level':'fail' if age>24 else 'warn',
                                    'banner':'Research only; prospective validation pending'}
        return result
    return {'honest_status':'LEGACY_EVIDENCE_UNVALIDATED','live_orders_armed':False,
            'desk_freshness':{'level':'fail','age_hours':None}}


def load_paper_freeze_summary(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / PAPER_FREEZE)


def load_forecast_report(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / FORECAST_REPORT)


def load_ourlads_report(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / OURLADS_REPORT)


def load_kalshi_report(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / KALSHI_REPORT)


def load_polymarket_report(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / POLY_REPORT)


def load_paper_desk_summary(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / PAPER_DESK_JSON)


def load_paper_bets_summary(root: Path | None = None) -> dict:
    return _read_json((root or LANE_ROOT) / PAPER_BETS_JSON)


def load_paper_ledger_summary(root: Path | None = None) -> dict:
    base = root or LANE_ROOT
    payload = _read_json(base / PAPER_LEDGER_JSON)
    # Prefer live counts from the ledger CSV so GUI can't show stale 0 settled.
    path = base / PAPER_LEDGER_CSV
    if path.is_file():
        try:
            frame = pd.read_csv(path, usecols=lambda c: c in {"status", "pnl_usd", "market_scope"})
        except Exception:
            frame = pd.DataFrame()
        if not frame.empty and "status" in frame.columns:
            status = frame["status"].astype(str).str.upper()
            payload["n_rows"] = int(len(frame))
            payload["n_open"] = int((status == "OPEN").sum())
            payload["n_settled"] = int((status == "SETTLED").sum())
            payload["n_void"] = int((status == "VOID").sum())
            if "pnl_usd" in frame.columns:
                pnl = pd.to_numeric(frame.loc[status == "SETTLED", "pnl_usd"], errors="coerce")
                payload["pnl_usd"] = float(pnl.sum()) if not pnl.empty else 0.0
    payload.setdefault("n_settled", 0)
    payload.setdefault("n_open", 0)
    payload.setdefault("pnl_usd", 0.0)
    return payload


def _schedule_matchup_labels(root: Path | None = None) -> dict[frozenset[str], str]:
    """Map {away, home} → 'AWAY @ HOME' from latest nflverse games.csv when present."""
    base = root or LANE_ROOT
    schedules = sorted((base / "data" / "raw" / "nflverse").glob("*/schedules/games.csv"))
    if not schedules:
        return {}
    try:
        games = pd.read_csv(schedules[-1], usecols=["away_team", "home_team", "season", "week"])
    except Exception:
        return {}
    out: dict[frozenset[str], str] = {}
    for _, row in games.iterrows():
        away = str(row.get("away_team") or "").strip().upper()
        home = str(row.get("home_team") or "").strip().upper()
        if away and home and away != "NAN" and home != "NAN":
            out[frozenset({away, home})] = f"{away} @ {home}"
    return out


def enrich_paper_desk(frame: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """Attach schedule / matchup labels for desk filters (GUI + desktop)."""
    if frame.empty:
        return frame
    base = root or LANE_ROOT
    out = frame.copy()
    # Venue books disagree on kickoff (Kalshi often uses window close). Prefer nflverse.
    try:
        import sys

        scripts = str(base / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from schedule_kickoffs import apply_schedule_kickoffs  # noqa: WPS433

        out = apply_schedule_kickoffs(out, base)
    except Exception:
        pass
    out["scheduled_game"] = [
        scheduled_game_label(row.get("kickoff_utc"), row.get("market_scope"))
        for _, row in out.iterrows()
    ]
    teams = out["team"].astype("string") if "team" in out.columns else pd.Series([pd.NA] * len(out))
    opps = (
        out["opponent"].astype("string")
        if "opponent" in out.columns
        else pd.Series([pd.NA] * len(out))
    )
    pair_labels = _schedule_matchup_labels(root)
    matchups: list[str] = []
    for team, opp, scope in zip(
        teams.tolist(),
        opps.tolist(),
        (out["market_scope"] if "market_scope" in out.columns else pd.Series([""] * len(out))).tolist(),
        strict=False,
    ):
        scope_s = str(scope or "").strip().lower()
        t = str(team).upper() if team is not None and str(team) not in {"", "<NA>", "nan", "None"} else ""
        o = str(opp).upper() if opp is not None and str(opp) not in {"", "<NA>", "nan", "None"} else ""
        if scope_s == "season" or not t:
            matchups.append("Season" if scope_s == "season" else "—")
        elif o:
            label = pair_labels.get(frozenset({t, o}))
            matchups.append(label or f"{t} vs {o}")
        else:
            matchups.append(t)
    out["matchup"] = matchups
    if "kickoff_utc" in out.columns:
        out["_kick_dt"] = pd.to_datetime(out["kickoff_utc"], utc=True, errors="coerce")
    else:
        out["_kick_dt"] = pd.NaT
    return out


def filter_paper_desk(
    frame: pd.DataFrame,
    *,
    family: str = "All",
    scope: str = "All",
    team: str = "All",
    scheduled_game: str = "All",
    matchup: str = "All",
    plays_only: bool = False,
    search: str = "",
) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame
    if family and family != "All" and "prop_family" in out.columns:
        out = out.loc[out["prop_family"].astype(str) == family].copy()
    if scope and scope != "All" and "market_scope" in out.columns:
        out = out.loc[out["market_scope"].astype(str).str.lower() == scope.lower()].copy()
    if team and team != "All" and "team" in out.columns:
        out = out.loc[out["team"].astype(str).str.upper() == team.upper()].copy()
    if scheduled_game and scheduled_game != "All" and "scheduled_game" in out.columns:
        out = out.loc[out["scheduled_game"].astype(str) == scheduled_game].copy()
    if matchup and matchup != "All" and "matchup" in out.columns:
        out = out.loc[out["matchup"].astype(str) == matchup].copy()
    if plays_only and "paper_side" in out.columns:
        out = out.loc[out["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
    q = (search or "").strip().lower()
    if q and not out.empty:
        mask = False
        for col in ("player_name", "team", "opponent", "matchup", "question", "market_ticker"):
            if col in out.columns:
                mask = mask | out[col].astype(str).str.lower().str.contains(q, regex=False)
        if isinstance(mask, pd.Series):
            out = out.loc[mask].copy()
    return out


def sort_paper_desk(frame: pd.DataFrame, *, mode: str = "Earliest kickoff") -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    if "_kick_dt" not in out.columns and "kickoff_utc" in out.columns:
        out["_kick_dt"] = pd.to_datetime(out["kickoff_utc"], utc=True, errors="coerce")
    if mode == "Latest kickoff":
        out = out.sort_values(["_kick_dt", "player_name"], ascending=[False, True], na_position="last")
    elif mode == "|Edge| high → low":
        edge = out["paper_edge_yes"].abs() if "paper_edge_yes" in out.columns else 0
        out = out.assign(_abs_edge=edge).sort_values(
            ["_abs_edge", "_kick_dt"], ascending=[False, True], na_position="last"
        )
    elif mode == "Player A→Z":
        out = out.sort_values(["player_name", "_kick_dt"], ascending=[True, True], na_position="last")
    else:
        # Earliest kickoff (default) — game slate order
        out = out.sort_values(
            ["_kick_dt", "matchup", "prop_family", "player_name"],
            ascending=[True, True, True, True],
            na_position="last",
        )
    return out


def load_paper_desk(
    root: Path | None = None,
    family: str | None = None,
    scope: str | None = None,
    *,
    enrich: bool = True,
) -> pd.DataFrame:
    base = root or LANE_ROOT
    path = base / PAPER_DESK_PARQUET
    if not path.is_file():
        csv_path = base / PAPER_DESK_CSV
        if csv_path.is_file():
            frame = pd.read_csv(csv_path)
        else:
            return pd.DataFrame()
    else:
        frame = pd.read_parquet(path)
    if family and family != "All" and "prop_family" in frame.columns:
        frame = frame.loc[frame["prop_family"] == family].copy()
    if scope and scope != "All" and "market_scope" in frame.columns:
        frame = frame.loc[frame["market_scope"] == scope].copy()
    if enrich:
        frame = enrich_paper_desk(frame, root=base)
    return frame


def _normalize_pos(value: object) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().upper()
    if not text or text == "NAN":
        return None
    text = POS_FILTER_ALIASES.get(text, text)
    if text in SKILL_POS:
        return text
    return "Other"


def _family_pos_fallback(family: object) -> str | None:
    code = str(family or "").strip().lower()
    if code.startswith("passing"):
        return "QB"
    if code.startswith("rushing"):
        return "RB"
    if code in {"receiving_yards", "receiving_tds", "receptions"}:
        return "WR"
    if code in {"field_goals"}:
        return "K"
    return None


def scheduled_game_label(kickoff_utc: object, market_scope: object = None) -> str:
    """Human label for the Scheduled games dropdown."""
    scope = str(market_scope or "").strip().lower()
    if kickoff_utc is None or (isinstance(kickoff_utc, float) and pd.isna(kickoff_utc)):
        return "Unscheduled"
    try:
        moment = pd.Timestamp(kickoff_utc)
        if moment.tzinfo is None:
            moment = moment.tz_localize("UTC")
        else:
            moment = moment.tz_convert("UTC")
        local = moment.tz_convert(EASTERN)
    except (TypeError, ValueError):
        return "Unscheduled"
    if scope == "season" or local.year >= 2027:
        return f"Season markets (window {local.strftime('%b %d, %Y')})"
    return local.strftime("%a %b %d, %Y - %I:%M %p ET")


def enrich_paper_bets(frame: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    """Attach team / position / schedule labels for bets filters."""
    if frame.empty:
        return frame
    base = root or LANE_ROOT
    out = frame.copy()
    if "team" not in out.columns:
        out["team"] = pd.NA
    if "pos_abb" not in out.columns:
        out["pos_abb"] = pd.NA

    watch_path = base / NAMED_WATCH
    if watch_path.is_file():
        watch = pd.read_parquet(watch_path)
        watch_map = (
            watch.loc[watch["player_id"].notna(), ["player_id", "team", "pos_abb"]]
            .drop_duplicates(subset=["player_id"], keep="first")
            .set_index("player_id")
        )
        out_team = out["player_id"].map(watch_map["team"])
        out_pos = out["player_id"].map(watch_map["pos_abb"])
        out["team"] = out["team"].where(out["team"].notna(), out_team)
        out["pos_abb"] = out["pos_abb"].where(out["pos_abb"].notna(), out_pos)

    id_path = base / IDENTITY
    if id_path.is_file():
        identity = pd.read_parquet(id_path)
        id_map = (
            identity.loc[identity["player_id"].notna(), ["player_id", "position_registry"]]
            .drop_duplicates(subset=["player_id"], keep="first")
            .set_index("player_id")["position_registry"]
        )
        out_pos = out["player_id"].map(id_map)
        out["pos_abb"] = out["pos_abb"].where(out["pos_abb"].notna(), out_pos)

    positions: list[str] = []
    for _, row in out.iterrows():
        pos = _normalize_pos(row.get("pos_abb"))
        if pos is None:
            pos = _normalize_pos(_family_pos_fallback(row.get("prop_family")))
        positions.append(pos or "Other")
    out["position"] = positions
    out["scheduled_game"] = [
        scheduled_game_label(row.get("kickoff_utc"), row.get("market_scope"))
        for _, row in out.iterrows()
    ]
    return out


def filter_paper_bets(
    frame: pd.DataFrame,
    *,
    position: str = "All",
    scope: str = "All",
    team: str = "All",
    scheduled_game: str = "All",
) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame
    if position and position != "All" and "position" in out.columns:
        out = out.loc[out["position"].astype(str) == position].copy()
    if scope and scope != "All" and "market_scope" in out.columns:
        out = out.loc[out["market_scope"].astype(str).str.lower() == scope.lower()].copy()
    if team and team != "All" and "team" in out.columns:
        out = out.loc[out["team"].astype(str).str.upper() == team.upper()].copy()
    if scheduled_game and scheduled_game != "All" and "scheduled_game" in out.columns:
        out = out.loc[out["scheduled_game"].astype(str) == scheduled_game].copy()
    return out


def load_paper_bets(root: Path | None = None, *, enrich: bool = True) -> pd.DataFrame:
    base = root or LANE_ROOT
    path = base / PAPER_BETS_CSV
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if enrich:
        frame = enrich_paper_bets(frame, base)
    return frame


def load_paper_ledger(root: Path | None = None, status: str | None = None) -> pd.DataFrame:
    base = root or LANE_ROOT
    path = base / PAPER_LEDGER_CSV
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if status and status != "All" and "status" in frame.columns:
        frame = frame.loc[frame["status"].astype(str).str.upper() == status.upper()].copy()
    return frame


def load_qb_watch_table(root: Path | None = None) -> pd.DataFrame:
    payload = _read_json((root or LANE_ROOT) / QB_WATCH_JSON)
    rows: list[dict] = []
    for team_row in payload.get("teams") or []:
        team = team_row.get("team")
        agrees = team_row.get("nflverse_listed_qb1_agrees")
        for key in ("qb1", "qb2"):
            player = team_row.get(key) or {}
            if not player:
                continue
            rows.append(
                {
                    "team": team,
                    "slot": key.upper(),
                    "player_name": player.get("player_name"),
                    "player_id": player.get("player_id"),
                    "identity_status": player.get("identity_status"),
                    "predicted_mean": player.get("predicted_mean"),
                    "last_official_outcome": player.get("last_official_outcome"),
                    "last_forecast_kickoff_utc": player.get("last_forecast_kickoff_utc"),
                    "nflverse_listed_qb1_agrees": agrees if key == "qb1" else None,
                    "usable_as_pregame_starter": False,
                }
            )
    return pd.DataFrame(rows)


def load_named_watch(
    root: Path | None = None,
    positions: list[str] | None = None,
    team_q: str = "",
) -> pd.DataFrame:
    path = (root or LANE_ROOT) / NAMED_WATCH
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if positions:
        allowed = {p.upper() for p in positions}
        frame = frame.loc[frame["pos_abb"].astype(str).str.upper().isin(allowed)].copy()
    q = (team_q or "").strip().lower()
    if q and not frame.empty:
        frame = frame.loc[
            frame["team"].astype(str).str.lower().str.contains(q, regex=False)
            | frame["player_name"].astype(str).str.lower().str.contains(q, regex=False)
        ].copy()
    return frame


def load_paper_catalog(
    source: str,
    root: Path | None = None,
    family: str | None = None,
    scope: str | None = None,
    query: str = "",
    joined_only: bool = False,
) -> pd.DataFrame:
    base = root or LANE_ROOT
    if source == "kalshi":
        path = base / KALSHI_PARQUET
    elif source == "polymarket":
        path = base / POLY_PARQUET
    else:
        raise ValueError(f"unknown source: {source}")
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if family and family != "All" and "prop_family" in frame.columns:
        frame = frame.loc[frame["prop_family"] == family].copy()
    if scope and scope != "All" and "market_scope" in frame.columns:
        frame = frame.loc[frame["market_scope"] == scope].copy()
    if joined_only and "identity_status" in frame.columns:
        frame = frame.loc[frame["identity_status"] == "JOINED"].copy()
    q = (query or "").strip().lower()
    if q and not frame.empty:
        name_col = "display_name_raw" if "display_name_raw" in frame.columns else None
        question_col = "question" if "question" in frame.columns else None
        mask = False
        if name_col:
            mask = mask | frame[name_col].astype(str).str.lower().str.contains(q, regex=False)
        if question_col:
            mask = mask | frame[question_col].astype(str).str.lower().str.contains(q, regex=False)
        if isinstance(mask, pd.Series):
            frame = frame.loc[mask].copy()
    return frame


def holdout_family_rows(report: dict) -> pd.DataFrame:
    families = report.get("families") or {}
    rows: list[dict] = []
    for code, payload in families.items():
        if not isinstance(payload, dict):
            continue
        holdout = payload.get("holdout") or {}
        row = {
            "family": code,
            "plain_name": payload.get("plain_name") or code,
            "n": holdout.get("n"),
            "mae": holdout.get("mae"),
            "brier": holdout.get("brier"),
            "kind": holdout.get("kind") or payload.get("kind"),
        }
        slices = payload.get("holdout_by_attempts") or {}
        if isinstance(slices, dict) and "att_15_plus" in slices:
            row["mae_att_15_plus"] = (slices["att_15_plus"] or {}).get("mae")
            row["n_att_15_plus"] = (slices["att_15_plus"] or {}).get("n")
        rows.append(row)
    return pd.DataFrame(rows)
