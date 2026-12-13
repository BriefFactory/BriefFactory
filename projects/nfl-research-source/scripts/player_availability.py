"""Unified pregame availability snapshot + pass-catcher QB-down policy.

Gates / haircuts / modest opp-defense boosts only. Not training features.
Not starter certainty.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from common import utc_now
from schedule_kickoffs import norm_team

OUT_PARQUET = Path("data/canonical/player-availability-latest.parquet")
TEAM_DEF_PARQUET = Path("data/canonical/team-defense-availability-latest.parquet")
OUT_JSON = Path("reports/player-availability-latest.json")
OVERRIDES_PATH = Path("ops/availability-overrides.json")
ESPN_INJURIES = Path("data/canonical/espn-injuries-latest.parquet")

# Mean multiplier when team's likely QB is backup / 3rd+ / unknown after outs.
QB_DOWN_HAIRCUT = 0.70

# Opponent key defensive OUT → offense mean boosts (capped; not training features).
PASS_BOOST_PER_SECONDARY_OUT = 0.04
PASS_BOOST_CAP = 1.12
RUSH_BOOST_PER_FRONT7_OUT = 0.03
RUSH_BOOST_CAP = 1.09
KEY_SECONDARY_MAX_RANK = 2.0
KEY_FRONT7_MAX_RANK = 2.0

PASS_CATCHER_POS = frozenset({"WR", "TE"})
RECEIVING_FAMILIES = frozenset(
    {
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "fantasy_points_ppr",
        "longest_reception",
        "anytime_td",
        "first_td",
        "team_first_td",
        "scrimmage_yards",
    }
)
PASSING_FAMILIES = frozenset(
    {
        "passing_yards",
        "passing_tds",
        "completions",
        "pass_attempts",
        "passing_attempts",
        "longest_completion",
        "interceptions",
    }
)
RUSHING_FAMILIES = frozenset(
    {
        "rushing_yards",
        "rushing_tds",
        "rushing_attempts",
        "rush_attempts",
        "longest_rush",
        "scrimmage_yards",
        "fantasy_points_ppr",
        "anytime_td",
        "first_td",
        "team_first_td",
    }
)

# OurLads defensive slots that matter for pass coverage / run fit.
SECONDARY_POS = frozenset({"LCB", "RCB", "CB", "NB", "FS", "SS", "S"})
FRONT7_POS = frozenset(
    {
        "LDE",
        "RDE",
        "DE",
        "ED",
        "DT",
        "NT",
        "LDT",
        "RDT",
        "MLB",
        "WLB",
        "SLB",
        "LOLB",
        "ROLB",
        "LB",
        "LILB",
        "RILB",
        "RUSH",
    }
)

SCRATCH_STATUSES = frozenset(
    {
        "out",
        "ir",
        "injured reserve",
        "injured-reserve",
        "pup",
        "nf-inj",
        "suspended",
        "covid-19",
    }
)


def _flags_join(*parts: object) -> str:
    bits: list[str] = []
    for part in parts:
        text = str(part or "").strip()
        if not text or text.lower() in {"nan", "none", "<na>"}:
            continue
        for tok in text.split(","):
            t = tok.strip()
            if t and t not in bits:
                bits.append(t)
    return ",".join(bits)


def load_overrides(root: Path) -> dict[str, Any]:
    path = root / OVERRIDES_PATH
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _injury_scratch_ids(injuries: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if injuries is None or injuries.empty:
        return out
    work = injuries.copy()
    if "identity_status" in work.columns:
        work = work.loc[work["identity_status"].astype(str) == "JOINED"].copy()
    work = work.loc[work["player_id"].notna()].copy()
    for _, row in work.iterrows():
        status = str(row.get("status") or "").strip().lower()
        if status not in SCRATCH_STATUSES:
            continue
        pid = str(row["player_id"])
        out[pid] = {
            "status": status,
            "as_of": row.get("as_of_utc") or row.get("date") or row.get("retrieved_at_utc"),
            "source": "espn_injuries",
            "display_name": row.get("display_name_raw") or row.get("player_name"),
        }
    return out


def _inactive_ids(inactives: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if inactives is None or inactives.empty:
        return out
    work = inactives.copy()
    if "identity_status" in work.columns:
        work = work.loc[work["identity_status"].astype(str) == "JOINED"].copy()
    work = work.loc[work["player_id"].notna()].copy()
    for _, row in work.iterrows():
        pid = str(row["player_id"])
        out[pid] = {
            "status": "inactive",
            "as_of": row.get("date_published"),
            "source": "nfl_com_inactives",
            "team": norm_team(row.get("team")),
        }
    return out


def _override_player_map(overrides: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in overrides.get("players") or []:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("player_id") or "").strip()
        if not pid:
            continue
        status = str(row.get("status") or "OUT").strip().upper()
        out[pid] = {
            "status": status,
            "note": row.get("note"),
            "source": "operator_override",
            "as_of": overrides.get("as_of_utc"),
        }
    return out


def _override_team_qb(overrides: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in overrides.get("team_qb") or []:
        if not isinstance(row, dict):
            continue
        team = norm_team(row.get("team"))
        starter = str(row.get("starter_player_id") or "").strip()
        if not team or not starter:
            continue
        out[team] = {
            "starter_player_id": starter,
            "note": row.get("note"),
            "source": "operator_override",
        }
    return out


def _override_team_def(overrides: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Optional Sunday force: key secondary / front-seven OUT counts per team."""
    out: dict[str, dict[str, Any]] = {}
    for row in overrides.get("team_def") or []:
        if not isinstance(row, dict):
            continue
        team = norm_team(row.get("team"))
        if not team:
            continue
        try:
            sec = int(row.get("key_secondary_outs") or 0)
        except (TypeError, ValueError):
            sec = 0
        try:
            front = int(row.get("key_front7_outs") or 0)
        except (TypeError, ValueError):
            front = 0
        out[team] = {
            "key_secondary_outs": max(0, sec),
            "key_front7_outs": max(0, front),
            "note": row.get("note"),
            "source": "operator_override",
        }
    return out


def _defense_depth_rows(ourlads: pd.DataFrame) -> pd.DataFrame:
    if ourlads is None or ourlads.empty:
        return pd.DataFrame()
    work = ourlads.copy()
    if "identity_status" in work.columns:
        work = work.loc[work["identity_status"].astype(str) == "JOINED"].copy()
    work = work.loc[work["player_id"].notna()].copy()
    if work.empty:
        return pd.DataFrame()
    # Prefer raw slot when present (LCB vs CB); fall back to collapsed pos_abb.
    slot = (
        work["pos_slot"].astype(str).str.upper()
        if "pos_slot" in work.columns
        else work["pos_abb"].astype(str).str.upper()
    )
    work = work.loc[slot.isin(SECONDARY_POS | FRONT7_POS)].copy()
    if work.empty:
        return pd.DataFrame()
    work["def_pos"] = slot.loc[work.index]
    work["team"] = work["team"].map(norm_team)
    work["listed_rank"] = pd.to_numeric(work["listed_rank"], errors="coerce")
    work = work.sort_values(["team", "def_pos", "listed_rank"])
    return work.drop_duplicates(subset=["player_id"], keep="first")


def _pass_boost_from_secondary(n: int) -> float:
    if n <= 0:
        return 1.0
    return min(PASS_BOOST_CAP, 1.0 + PASS_BOOST_PER_SECONDARY_OUT * float(n))


def _rush_boost_from_front7(n: int) -> float:
    if n <= 0:
        return 1.0
    return min(RUSH_BOOST_CAP, 1.0 + RUSH_BOOST_PER_FRONT7_OUT * float(n))


def build_team_defense_availability(
    *,
    ourlads: pd.DataFrame,
    scratched: set[str],
    overrides: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Per-team key defensive OUT counts → modest pass/rush boosts for opponents."""
    overrides = overrides or {}
    ov = _override_team_def(overrides)
    depth = _defense_depth_rows(ourlads)
    as_of = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    teams: set[str] = set(ov.keys())
    if not depth.empty:
        teams |= {t for t in depth["team"].tolist() if t}

    rows: list[dict[str, Any]] = []
    for team in sorted(teams):
        flags: list[str] = []
        names: list[str] = []
        sec = 0
        front = 0
        source = "ourlads_minus_scratched"

        if team in ov:
            sec = int(ov[team]["key_secondary_outs"])
            front = int(ov[team]["key_front7_outs"])
            source = "operator_override"
            flags.append("operator_override_team_def")
            if ov[team].get("note"):
                flags.append(f"override_note:{ov[team]['note']}")
        elif not depth.empty:
            grp = depth.loc[depth["team"] == team]
            for _, row in grp.iterrows():
                pid = str(row["player_id"])
                if pid not in scratched:
                    continue
                rank = row.get("listed_rank")
                if rank is None or (isinstance(rank, float) and pd.isna(rank)):
                    continue
                pos = str(row["def_pos"])
                name = str(row.get("player_name") or row.get("display_name_raw") or pid)
                if pos in SECONDARY_POS and float(rank) <= KEY_SECONDARY_MAX_RANK:
                    sec += 1
                    flags.append(f"key_secondary_out:{pos}{int(rank)}")
                    names.append(name)
                elif pos in FRONT7_POS and float(rank) <= KEY_FRONT7_MAX_RANK:
                    front += 1
                    flags.append(f"key_front7_out:{pos}{int(rank)}")
                    names.append(name)

        pass_boost = _pass_boost_from_secondary(sec)
        rush_boost = _rush_boost_from_front7(front)
        if pass_boost > 1.0:
            flags.append("opp_pass_def_injury_boost")
        if rush_boost > 1.0:
            flags.append("opp_rush_def_injury_boost")
        rows.append(
            {
                "team": team,
                "key_secondary_outs": sec,
                "key_front7_outs": front,
                "pass_game_boost": pass_boost,
                "rush_game_boost": rush_boost,
                "def_injury_flags": _flags_join(*flags),
                "def_out_names": ",".join(names[:8]) if names else None,
                "source": source,
                "usable_as_pregame_starter": False,
                "training_feature": False,
                "retrieved_at_utc": as_of,
            }
        )
    return pd.DataFrame(rows)


def team_defense_index(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if frame is None or frame.empty:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        team = norm_team(row.get("team"))
        if team:
            out[team] = row.to_dict()
    return out


def _skill_depth_rows(ourlads: pd.DataFrame) -> pd.DataFrame:
    if ourlads is None or ourlads.empty:
        return pd.DataFrame()
    work = ourlads.copy()
    if "identity_status" in work.columns:
        work = work.loc[work["identity_status"].astype(str) == "JOINED"].copy()
    work = work.loc[work["player_id"].notna()].copy()
    pos = work["pos_abb"].astype(str).str.upper() if "pos_abb" in work.columns else pd.Series([], dtype=str)
    keep = pos.isin({"QB", "RB", "WR", "TE", "K", "FB", "HB"})
    work = work.loc[keep].copy()
    work["team"] = work["team"].map(norm_team)
    work["pos_abb"] = work["pos_abb"].astype(str).str.upper().replace({"FB": "RB", "HB": "RB"})
    work["listed_rank"] = pd.to_numeric(work["listed_rank"], errors="coerce")
    work = work.sort_values(["team", "pos_abb", "listed_rank"])
    return work.drop_duplicates(subset=["player_id"], keep="first")


def resolve_team_qb_status(
    *,
    team: str,
    qb_rows: pd.DataFrame,
    scratched: set[str],
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Pick likely QB after removing scratched; classify LISTED_QB1 / BACKUP / THIRD_PLUS / UNKNOWN."""
    team_u = norm_team(team)
    if override and override.get("starter_player_id"):
        starter = str(override["starter_player_id"])
        rank = None
        if not qb_rows.empty:
            hit = qb_rows.loc[qb_rows["player_id"].astype(str) == starter]
            if not hit.empty:
                rank = float(hit.iloc[0]["listed_rank"]) if pd.notna(hit.iloc[0]["listed_rank"]) else None
        if rank is None:
            status = "UNKNOWN"
        elif rank <= 1.0:
            status = "LISTED_QB1"
        elif rank <= 2.0:
            status = "BACKUP"
        else:
            status = "THIRD_PLUS"
        return {
            "team_qb_starter_id": starter,
            "team_qb_listed_rank": rank,
            "team_qb_status": status,
            "team_qb_source": "operator_override",
            "team_qb_note": override.get("note"),
        }

    if qb_rows.empty:
        return {
            "team_qb_starter_id": None,
            "team_qb_listed_rank": None,
            "team_qb_status": "UNKNOWN",
            "team_qb_source": "none",
            "team_qb_note": None,
        }

    avail = qb_rows.loc[~qb_rows["player_id"].astype(str).isin(scratched)].copy()
    if avail.empty:
        return {
            "team_qb_starter_id": None,
            "team_qb_listed_rank": None,
            "team_qb_status": "UNKNOWN",
            "team_qb_source": "all_listed_qbs_scratched",
            "team_qb_note": None,
        }
    avail = avail.sort_values("listed_rank")
    top = avail.iloc[0]
    rank = float(top["listed_rank"]) if pd.notna(top["listed_rank"]) else None
    starter = str(top["player_id"])
    if rank is None:
        status = "UNKNOWN"
    elif rank <= 1.0:
        status = "LISTED_QB1"
    elif rank <= 2.0:
        status = "BACKUP"
    else:
        status = "THIRD_PLUS"
    return {
        "team_qb_starter_id": starter,
        "team_qb_listed_rank": rank,
        "team_qb_status": status,
        "team_qb_source": "ourlads_minus_scratched",
        "team_qb_note": None,
    }


def scratched_player_ids(
    *,
    inactives: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    overrides: dict[str, Any] | None = None,
) -> set[str]:
    overrides = overrides or {}
    ov_players = _override_player_map(overrides)
    ina = _inactive_ids(inactives if inactives is not None else pd.DataFrame())
    inj = _injury_scratch_ids(injuries if injuries is not None else pd.DataFrame())
    scratched: set[str] = set()
    for pid, meta in ov_players.items():
        if str(meta.get("status") or "").upper() in {"OUT", "INACTIVE", "IR", "SCRATCH"}:
            scratched.add(pid)
    scratched.update(ina.keys())
    scratched.update(inj.keys())
    return scratched


def build_availability_table(
    *,
    ourlads: pd.DataFrame,
    active_roster: pd.DataFrame,
    inactives: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    overrides: dict[str, Any] | None = None,
) -> pd.DataFrame:
    overrides = overrides or {}
    depth = _skill_depth_rows(ourlads)
    if depth.empty and (active_roster is None or active_roster.empty):
        return pd.DataFrame()

    roster_on53: dict[str, bool] = {}
    roster_team: dict[str, str] = {}
    if active_roster is not None and not active_roster.empty:
        for _, row in active_roster.iterrows():
            pid = str(row.get("player_id") or "")
            if not pid:
                continue
            roster_on53[pid] = bool(row.get("on_53") is True)
            roster_team[pid] = norm_team(row.get("team"))

    ov_players = _override_player_map(overrides)
    ov_team_qb = _override_team_qb(overrides)
    ina = _inactive_ids(inactives if inactives is not None else pd.DataFrame())
    inj = _injury_scratch_ids(injuries if injuries is not None else pd.DataFrame())

    scratched = scratched_player_ids(
        inactives=inactives, injuries=injuries, overrides=overrides
    )

    qb_by_team: dict[str, pd.DataFrame] = {}
    if not depth.empty:
        qbs = depth.loc[depth["pos_abb"].astype(str).str.upper().eq("QB")].copy()
        for team, grp in qbs.groupby("team"):
            qb_by_team[str(team)] = grp

    team_qb_cache: dict[str, dict[str, Any]] = {}
    teams = set(depth["team"].tolist()) if not depth.empty else set()
    teams |= {t for t in roster_team.values() if t}
    for team in sorted(teams):
        team_qb_cache[team] = resolve_team_qb_status(
            team=team,
            qb_rows=qb_by_team.get(team, pd.DataFrame()),
            scratched=scratched,
            override=ov_team_qb.get(team),
        )

    # Seed players from depth ∪ roster skill ids
    rows_src: list[dict[str, Any]] = []
    seen: set[str] = set()
    if not depth.empty:
        for _, row in depth.iterrows():
            pid = str(row["player_id"])
            seen.add(pid)
            rows_src.append(
                {
                    "player_id": pid,
                    "team": norm_team(row.get("team")) or roster_team.get(pid),
                    "pos_abb": str(row.get("pos_abb") or "").upper(),
                    "listed_rank": row.get("listed_rank"),
                    "player_name": row.get("player_name") or row.get("display_name_raw"),
                }
            )
    if active_roster is not None and not active_roster.empty:
        for _, row in active_roster.iterrows():
            pid = str(row.get("player_id") or "")
            if not pid or pid in seen:
                continue
            pos = str(row.get("position") or "").upper()
            if pos not in {"QB", "RB", "WR", "TE", "K", "FB", "HB"}:
                continue
            seen.add(pid)
            rows_src.append(
                {
                    "player_id": pid,
                    "team": roster_team.get(pid) or norm_team(row.get("team")),
                    "pos_abb": "RB" if pos in {"FB", "HB"} else pos,
                    "listed_rank": None,
                    "player_name": row.get("display_name"),
                }
            )

    as_of = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
    out_rows: list[dict[str, Any]] = []
    for base in rows_src:
        pid = base["player_id"]
        team = base["team"] or ""
        flags: list[str] = []
        status = "UNKNOWN"
        source = None
        status_as_of = None

        if pid in ov_players:
            ov = ov_players[pid]
            st = str(ov.get("status") or "OUT").upper()
            if st in {"OUT", "INACTIVE", "IR", "SCRATCH"}:
                status = "INJURY_SCRATCH" if st in {"OUT", "IR", "SCRATCH"} else "INACTIVE"
            else:
                status = "EXPECTED_ACTIVE"
            source = "operator_override"
            status_as_of = ov.get("as_of") or overrides.get("as_of_utc") or as_of
            flags.append("operator_override")
            if ov.get("note"):
                flags.append(f"override_note:{ov['note']}")
        elif pid in ina:
            status = "INACTIVE"
            source = "nfl_com_inactives"
            status_as_of = ina[pid].get("as_of")
            flags.append("listed_inactive")
        elif pid in inj:
            status = "INJURY_SCRATCH"
            source = "espn_injuries"
            status_as_of = inj[pid].get("as_of")
            flags.append(f"injury_{inj[pid]['status'].replace(' ', '_')}")
        elif roster_on53.get(pid) is True:
            status = "EXPECTED_ACTIVE"
            source = "active_roster"
            status_as_of = as_of
        elif roster_on53.get(pid) is False:
            status = "UNKNOWN"
            source = "active_roster"
            flags.append("not_on_53")
        else:
            status = "UNKNOWN"
            source = "unknown"
            flags.append("roster_unknown")

        on_53 = roster_on53.get(pid)
        tqb = team_qb_cache.get(team) or {
            "team_qb_starter_id": None,
            "team_qb_listed_rank": None,
            "team_qb_status": "UNKNOWN",
            "team_qb_source": "none",
            "team_qb_note": None,
        }
        qb_status = str(tqb.get("team_qb_status") or "UNKNOWN")
        pos = base["pos_abb"]
        pass_risk = bool(
            pos in PASS_CATCHER_POS
            and qb_status in {"BACKUP", "THIRD_PLUS", "UNKNOWN"}
            and status not in {"INACTIVE", "INJURY_SCRATCH"}
        )
        if pass_risk:
            flags.append("pass_catcher_qb_risk")
        if qb_status == "BACKUP":
            flags.append("team_qb_backup")
        elif qb_status == "THIRD_PLUS":
            flags.append("team_qb_third_plus")
        elif qb_status == "UNKNOWN":
            flags.append("team_qb_unknown")

        out_rows.append(
            {
                "player_id": pid,
                "player_name": base.get("player_name"),
                "team": team,
                "pos_abb": pos,
                "listed_rank": base.get("listed_rank"),
                "on_53": on_53,
                "participation_status_pregame": status,
                "participation_status_source": source,
                "participation_status_as_of_utc": status_as_of,
                "team_qb_starter_id": tqb.get("team_qb_starter_id"),
                "team_qb_listed_rank": tqb.get("team_qb_listed_rank"),
                "team_qb_status": qb_status,
                "team_qb_source": tqb.get("team_qb_source"),
                "team_qb_note": tqb.get("team_qb_note"),
                "pass_catcher_qb_risk": pass_risk,
                "availability_flags": _flags_join(*flags),
                "usable_as_pregame_starter": False,
                "training_feature": False,
                "retrieved_at_utc": as_of,
            }
        )
    return pd.DataFrame(out_rows)


def availability_index(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if frame is None or frame.empty:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        out[str(row["player_id"])] = row.to_dict()
    return out


def family_receives_qb_down(family: object, pos_abb: object) -> bool:
    fam = str(family or "").strip()
    if fam not in RECEIVING_FAMILIES:
        return False
    pos = str(pos_abb or "").strip().upper()
    if fam == "scrimmage_yards" and pos not in PASS_CATCHER_POS:
        return False
    if fam in {"anytime_td", "first_td", "team_first_td"} and pos not in PASS_CATCHER_POS | {"RB"}:
        # RB TD props less about QB quality; only WR/TE for TD binaries here.
        return pos in PASS_CATCHER_POS
    return True


def family_gets_opp_pass_boost(family: object, pos_abb: object) -> bool:
    fam = str(family or "").strip()
    pos = str(pos_abb or "").strip().upper()
    if fam in PASSING_FAMILIES:
        return True
    if fam in RECEIVING_FAMILIES:
        if fam == "scrimmage_yards":
            return pos in PASS_CATCHER_POS
        if fam in {"anytime_td", "first_td", "team_first_td"}:
            return pos in PASS_CATCHER_POS
        if fam == "fantasy_points_ppr":
            return pos in PASS_CATCHER_POS | {"QB"}
        return True
    return False


def family_gets_opp_rush_boost(family: object, pos_abb: object) -> bool:
    fam = str(family or "").strip()
    pos = str(pos_abb or "").strip().upper()
    if fam not in RUSHING_FAMILIES:
        return False
    if fam == "scrimmage_yards":
        return pos in {"RB", "FB", "HB", "QB"}
    if fam == "fantasy_points_ppr":
        return pos in {"RB", "FB", "HB", "QB"}
    if fam in {"anytime_td", "first_td", "team_first_td"}:
        return pos in {"RB", "FB", "HB", "QB"}
    return True


def apply_availability_to_game_preds(
    preds: pd.DataFrame,
    availability: pd.DataFrame,
    team_defense: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Void scratches; haircut pass-catcher means when team QB is down; boost vs soft D."""
    if preds is None or preds.empty:
        return preds
    work = preds.copy()
    idx = availability_index(availability)
    def_idx = team_defense_index(team_defense if team_defense is not None else pd.DataFrame())
    if not idx and not def_idx:
        return work

    means = []
    role_oks = []
    flag_cols = []
    uncertain = []
    opp_pass_boosts = []
    opp_rush_boosts = []
    for _, row in work.iterrows():
        pid = str(row.get("player_id") or "")
        av = idx.get(pid) or {}
        flags = str(row.get("role_flags") or "")
        mean = row.get("model_mean")
        role_ok = bool(row.get("role_ok"))
        role_uncertain = bool(row.get("role_uncertain"))
        pos = av.get("pos_abb") or row.get("pos_abb")
        fam = row.get("prop_family")
        opp = norm_team(row.get("opponent") or row.get("opp_team"))
        def_row = def_idx.get(opp) or {}
        pass_b = float(def_row.get("pass_game_boost") or 1.0)
        rush_b = float(def_row.get("rush_game_boost") or 1.0)

        status = str(av.get("participation_status_pregame") or "")
        if status in {"INACTIVE", "INJURY_SCRATCH"}:
            role_ok = False
            flags = _flags_join(flags, "listed_inactive" if status == "INACTIVE" else "injury_scratch")
            mean = None
        elif bool(av.get("pass_catcher_qb_risk")) and family_receives_qb_down(fam, pos):
            if mean is not None and not (isinstance(mean, float) and pd.isna(mean)):
                mean = float(mean) * QB_DOWN_HAIRCUT
            flags = _flags_join(flags, "qb_down_haircut", av.get("availability_flags"))
            role_uncertain = True
        elif av.get("availability_flags"):
            flags = _flags_join(flags, av.get("availability_flags"))

        # Opp defensive injuries: boost after QB haircut (still paper gate, not a feature).
        if mean is not None and not (isinstance(mean, float) and pd.isna(mean)):
            applied = 1.0
            if pass_b > 1.0 and family_gets_opp_pass_boost(fam, pos):
                mean = float(mean) * pass_b
                applied = pass_b
                flags = _flags_join(
                    flags,
                    "opp_pass_def_injury_boost",
                    def_row.get("def_injury_flags"),
                )
            if rush_b > 1.0 and family_gets_opp_rush_boost(fam, pos):
                # Avoid double-counting scrimmage/fantasy if both apply — take max bump.
                if applied > 1.0 and fam in {"scrimmage_yards", "fantasy_points_ppr", "anytime_td", "first_td", "team_first_td"}:
                    if rush_b > applied:
                        mean = float(mean) / applied * rush_b
                        flags = _flags_join(flags, "opp_rush_def_injury_boost")
                else:
                    mean = float(mean) * rush_b
                    flags = _flags_join(
                        flags,
                        "opp_rush_def_injury_boost",
                        def_row.get("def_injury_flags"),
                    )

        means.append(mean)
        role_oks.append(role_ok)
        flag_cols.append(flags)
        uncertain.append(role_uncertain)
        opp_pass_boosts.append(pass_b if pass_b > 1.0 else None)
        opp_rush_boosts.append(rush_b if rush_b > 1.0 else None)

    work["model_mean"] = means
    work["role_ok"] = role_oks
    work["role_flags"] = flag_cols
    work["role_uncertain"] = uncertain
    work["pass_catcher_qb_risk"] = [
        bool((idx.get(str(r.get("player_id") or "")) or {}).get("pass_catcher_qb_risk"))
        for _, r in work.iterrows()
    ]
    work["team_qb_status"] = [
        (idx.get(str(r.get("player_id") or "")) or {}).get("team_qb_status") for _, r in work.iterrows()
    ]
    work["participation_status_pregame"] = [
        (idx.get(str(r.get("player_id") or "")) or {}).get("participation_status_pregame")
        for _, r in work.iterrows()
    ]
    work["opp_pass_game_boost"] = opp_pass_boosts
    work["opp_rush_game_boost"] = opp_rush_boosts
    return work
