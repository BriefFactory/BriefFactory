"""Assess Lane 06 betting readiness (D-030/D-031 season + D-047 game Stage C)."""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402

OUT_JSON = Path("reports/betting-readiness-latest.json")
OUT_MD = Path("reports/betting-readiness-latest.md")
WEEK1 = Path("reports/week1-readiness.json")
GRADE = Path("reports/season-projection-grade-2025-latest.json")
GAME_GRADE = Path("reports/game-projection-grade-2025-latest.json")
FREEZE = Path("reports/paper-opening-freeze-latest.json")
RIGHTS = Path("docs/source-rights-market-quotes.md")
STAGE_C = Path("docs/stage-c-season-contract.md")
STAGE_C_GAME = Path("docs/stage-c-game-contract.md")
DESK = Path("reports/paper-prop-desk-latest.json")
OPENING_QUOTES = Path("reports/season-opening-quotes-latest.json")
OPENING_GRADE = Path("reports/season-opening-quote-grade-latest.json")
GAME_OPENING_QUOTES = Path("reports/game-opening-quotes-latest.json")
GAME_OPENING_GRADE = Path("reports/game-opening-quote-grade-latest.json")

FAMILY_MAE_LIMITS: dict[str, float] = {
    "rushing_tds": 1.5,
    "receiving_tds": 2.5,
    "receptions": 20.0,
    "rushing_yards": 110.0,  # soft; D-033 rush-share v2 ~102 MAE on holdout
    "receiving_yards": 180.0,
    "passing_tds": 8.0,
    # Soft: ~12% of a 4000-yard season; scored on fill-eligible slices (D-032/D-043).
    "passing_yards": 500.0,
}
# Mid-season injury lottery still settles; cap on all-eligible MAE so we don't ignore it.
PASS_YARDS_ALL_ELIGIBLE_CEILING = 800.0

# Game families still blocked after D-049 rush allow-list (MAE fail / uncalibrated).
BLOCKED_GAME_BETTING_FAMILIES = frozenset(
    {
        "anytime_td",
        "first_td",
        "team_first_td",
        "attempts",
        "completions",
        "most_receiving_yards",
        "most_rushing_yards",
        "most_passing_yards",
    }
)

# In-season desk freshness (ops banner + gate 16). Off-season: soft notes only.
SEASON_OPEN_UTC = datetime(2026, 9, 4, 0, 0, tzinfo=timezone.utc)
DESK_STALE_WARN_HOURS = 24.0
DESK_STALE_FAIL_HOURS = 48.0


def _gate(status: str, detail: str) -> dict:
    return {"status": status, "detail": detail}


def _parse_utc(value: object) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def desk_freshness(
    *,
    desk_created_at: object,
    freeze_as_of: object,
    now: datetime | None = None,
    season_open: datetime = SEASON_OPEN_UTC,
    warn_hours: float = DESK_STALE_WARN_HOURS,
    fail_hours: float = DESK_STALE_FAIL_HOURS,
) -> dict:
    """Age of desk/freeze vs in-season thresholds. Prices never features — ops hygiene only."""
    now = now or utc_now()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    in_season = now >= season_open
    desk_ts = _parse_utc(desk_created_at)
    freeze_ts = _parse_utc(freeze_as_of)
    anchors = [ts for ts in (desk_ts, freeze_ts) if ts is not None]
    age_hours: float | None = None
    oldest = None
    if anchors:
        oldest = min(anchors)
        age_hours = max(0.0, (now - oldest).total_seconds() / 3600.0)

    level = "ok"
    if age_hours is None:
        level = "missing"
    elif in_season and age_hours >= fail_hours:
        level = "fail"
    elif in_season and age_hours >= warn_hours:
        level = "warn"
    elif not in_season and age_hours is not None and age_hours >= fail_hours:
        level = "warn"

    banner = None
    if level == "missing":
        banner = "Desk/freeze missing created_at — refresh paper desk before filling."
    elif level in {"warn", "fail"} and age_hours is not None:
        banner = (
            f"Desk/freeze is {age_hours:.1f}h old "
            f"(warn>{warn_hours:.0f}h / fail>{fail_hours:.0f}h in-season). "
            "Re-run Desktop refresh before trusting fills."
        )

    return {
        "in_season": in_season,
        "season_open_utc": season_open.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "desk_created_at_utc": desk_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if desk_ts else None,
        "freeze_as_of_utc": freeze_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if freeze_ts else None,
        "oldest_as_of_utc": oldest.strftime("%Y-%m-%dT%H:%M:%SZ") if oldest else None,
        "age_hours": None if age_hours is None else round(age_hours, 2),
        "warn_hours": warn_hours,
        "fail_hours": fail_hours,
        "level": level,
        "banner": banner,
    }


def _accepted(text: str) -> bool:
    return (
        "Operator acceptance: accepted" in text
        or "**Operator acceptance:** accepted" in text
    )


def _run_unittest(root: Path, module: str) -> tuple[bool, str]:
    py = root / ".venv" / "Scripts" / "python.exe"
    exe = str(py) if py.is_file() else sys.executable
    proc = subprocess.run(
        [exe, "-m", "unittest", module, "-q"],
        cwd=str(root),
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    tail = ((proc.stderr or "") + (proc.stdout or ""))[-500:]
    return ok, tail.strip()


def _family_metrics(grade: dict) -> dict[str, dict]:
    # D-043 R-03: prefer fill-eligible with no actual-games look-ahead.
    eligible_all = grade.get("by_family_fill_eligible") or {}
    eligible = grade.get("by_family_fill_eligible_actual_games_ge_10") or {}
    fullish = grade.get("by_family_actual_games_ge_10") or {}
    base = grade.get("by_family") or {}
    out: dict[str, dict] = {}
    # D-045: rush stays blocked unless fill-eligible MAE clears published limits.
    # Do not hard-allow; MAE gate below still decides allow-list when not blocked.
    blocked = {"rushing_yards", "rushing_tds"}
    for family, limit in FAMILY_MAE_LIMITS.items():
        if family in eligible_all:
            stats = eligible_all[family]
            slice_name = "fill_eligible"
        elif family in eligible:
            stats = eligible[family]
            slice_name = "fill_eligible_actual_games_ge_10"
        else:
            stats = fullish.get(family) or base.get(family)
            slice_name = "actual_games_ge_10" if family in fullish else "all"
        if not stats:
            continue
        min_n = 10 if family == "passing_yards" else 20
        mae_ok = float(stats["mae"]) <= limit and int(stats["n"]) >= min_n
        # Auto-clear rush policy block only when MAE gate passes (desk still uses frozenset).
        if family in blocked and mae_ok:
            blocked.discard(family)
        allowed = bool(mae_ok and family not in blocked)

        # Passing yards: mid-season injuries dominate fill_eligible_all. Allow-list when
        # (a) fill-eligible ∩ games≥10 clears the 500 MAE bar, and (b) all-eligible MAE
        # stays under a published injury-lottery ceiling (still reported).
        if family == "passing_yards":
            ge10 = eligible.get("passing_yards") or {}
            all_el = eligible_all.get("passing_yards") or stats
            ge10_ok = (
                bool(ge10)
                and float(ge10["mae"]) <= limit
                and int(ge10["n"]) >= min_n
            )
            all_ok = float(all_el["mae"]) <= PASS_YARDS_ALL_ELIGIBLE_CEILING
            allowed = bool(ge10_ok and all_ok and family not in blocked)
            slice_name = "fill_eligible_ge10_plus_all_eligible_ceiling"
            out[family] = {
                "mae": float(ge10["mae"]) if ge10 else float(stats["mae"]),
                "n": int(ge10["n"]) if ge10 else int(stats["n"]),
                "mae_fill_eligible_all": float(all_el["mae"]),
                "n_fill_eligible_all": int(all_el["n"]),
                "all_eligible_ceiling": PASS_YARDS_ALL_ELIGIBLE_CEILING,
                "limit": limit,
                "allowed": allowed,
                "slice": slice_name,
                "blocked_pending_rebuild": False,
            }
            continue

        out[family] = {
            "mae": float(stats["mae"]),
            "n": int(stats["n"]),
            "limit": limit,
            "allowed": allowed,
            "slice": slice_name,
            "blocked_pending_rebuild": family in blocked,
        }
    return out


def assess(root: Path) -> dict:
    gates: dict[str, dict] = {}

    raw_roots = [
        root / "data" / "raw" / "kalshi",
        root / "data" / "raw" / "polymarket-gamma",
        root / "data" / "raw" / "nflverse",
        root / "data" / "raw" / "ourlads-depth-charts",
    ]
    manifests = []
    for base in raw_roots:
        if base.is_dir():
            manifests.extend(base.rglob("manifest.json"))
    gates["1_provenance"] = (
        _gate("PASS", f"{len(manifests)} capture manifests under data/raw/")
        if manifests
        else _gate("FAIL", "no capture manifests found")
    )

    ok, tail = _run_unittest(root, "tests.test_leakage_fail_closed")
    gates["2_leakage_tests"] = _gate("PASS" if ok else "FAIL", tail or "tests.test_leakage_fail_closed")

    identity = root / "data" / "canonical" / "player-identity.parquet"
    kalshi = root / "data" / "canonical" / "kalshi-player-props.parquet"
    if identity.is_file() and kalshi.is_file():
        k = pd.read_parquet(kalshi)
        joined = float((k.get("identity_status") == "JOINED").mean()) if not k.empty else 0.0
        gates["3_identity_joins"] = _gate(
            "PASS" if joined >= 0.90 else "PASS_WITH_NOTES",
            f"kalshi JOINED rate={joined:.3f}; missing identity fail-closed in parsers",
        )
    else:
        gates["3_identity_joins"] = _gate("FAIL", "missing identity or kalshi parquet")

    outcomes = root / "data" / "canonical" / "player-prop-outcomes.parquet"
    if outcomes.is_file():
        o = pd.read_parquet(outcomes, columns=["participation_flag", "void_flag"])
        flags = sorted(set(o["participation_flag"].dropna().astype(str).unique().tolist()))
        gates["4_participation_voids"] = _gate(
            "PASS",
            f"participation flags present: {flags[:8]}; usable_as_pregame_starter forced false on desk",
        )
    else:
        gates["4_participation_voids"] = _gate("FAIL", "missing player-prop-outcomes")

    grade_path = root / GRADE
    desk_path = root / DESK
    if grade_path.is_file() and desk_path.is_file():
        grade = json.loads(grade_path.read_text(encoding="utf-8"))
        gates["5_chronological_oos"] = _gate(
            "PASS",
            f"season projection grade n={grade.get('n_scored')} overall_mae={grade.get('overall_mae')}",
        )
    else:
        gates["5_chronological_oos"] = _gate("FAIL", "missing season grade or desk summary")
        grade = {}

    freeze_path = root / FREEZE
    freeze: dict = {}
    if freeze_path.is_file():
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        gates["6_prospective_freeze"] = _gate(
            "PASS",
            f"freeze_as_of_utc={freeze.get('freeze_as_of_utc')} bets={freeze.get('n_bets')}",
        )
    else:
        gates["6_prospective_freeze"] = _gate("FAIL", "run freeze_paper_opening_snapshot.py")

    rights = root / RIGHTS
    rights_text = rights.read_text(encoding="utf-8") if rights.is_file() else ""
    gates["7_source_rights"] = (
        _gate("PASS", str(RIGHTS).replace("\\", "/"))
        if rights.is_file() and _accepted(rights_text)
        else _gate("FAIL", "missing operator-accepted source rights doc")
    )

    quotes_path = root / OPENING_QUOTES
    if quotes_path.is_file():
        quotes = json.loads(quotes_path.read_text(encoding="utf-8"))
        n_liq = int(quotes.get("n_liquid_mids") or 0)
        gates["8_opening_quote_archive"] = (
            _gate("PASS", f"liquid season mids={n_liq}")
            if n_liq >= 100
            else _gate("FAIL", f"need >=100 liquid season mids, got {n_liq}")
        )
    else:
        gates["8_opening_quote_archive"] = _gate(
            "FAIL", "run archive_season_opening_quotes.py"
        )

    ograde_path = root / OPENING_GRADE
    if ograde_path.is_file():
        ograde = json.loads(ograde_path.read_text(encoding="utf-8"))
        gates["9_opening_quote_grade"] = (
            _gate(
                "PASS",
                f"joined={ograde.get('n_joined_archive_mid')} rate={ograde.get('join_rate')}",
            )
            if ograde.get("passed")
            else _gate("FAIL", f"opening grade not passed: {ograde}")
        )
    else:
        ograde = {}
        gates["9_opening_quote_grade"] = _gate(
            "FAIL", "run grade_paper_vs_opening_quotes.py"
        )

    stage_c_path = root / STAGE_C
    stage_text = stage_c_path.read_text(encoding="utf-8") if stage_c_path.is_file() else ""
    gates["10_stage_c_contract"] = (
        _gate("PASS", str(STAGE_C).replace("\\", "/"))
        if stage_c_path.is_file() and _accepted(stage_text)
        else _gate("FAIL", "missing operator-accepted Stage C season contract")
    )

    # --- D-047 game Stage C gates ---
    game_grade_path = root / GAME_GRADE
    game_grade: dict = {}
    if game_grade_path.is_file():
        game_grade = json.loads(game_grade_path.read_text(encoding="utf-8"))
        n_scored = int(game_grade.get("n_scored") or 0)
        gates["12_game_projection_grade"] = (
            _gate("PASS", f"game holdout n={n_scored} mae={game_grade.get('overall_mae')}")
            if n_scored >= 1000
            else _gate("FAIL", f"game grade thin n={n_scored}")
        )
    else:
        gates["12_game_projection_grade"] = _gate(
            "FAIL", "run grade_game_projections.py"
        )

    gquotes_path = root / GAME_OPENING_QUOTES
    if gquotes_path.is_file():
        gquotes = json.loads(gquotes_path.read_text(encoding="utf-8"))
        n_liq = int(gquotes.get("n_liquid_mids") or 0)
        gates["13_game_opening_quote_archive"] = (
            _gate("PASS", f"liquid game mids={n_liq}")
            if n_liq >= 50
            else _gate("FAIL", f"need >=50 liquid game mids, got {n_liq}")
        )
    else:
        gates["13_game_opening_quote_archive"] = _gate(
            "FAIL", "run archive_game_opening_quotes.py"
        )

    gograde_path = root / GAME_OPENING_GRADE
    gograde: dict = {}
    if gograde_path.is_file():
        gograde = json.loads(gograde_path.read_text(encoding="utf-8"))
        if gograde.get("empty_book"):
            gates["14_game_opening_quote_grade"] = _gate(
                "PASS_WITH_NOTES",
                "empty game book after policy — archive ready; fills join pending",
            )
        elif gograde.get("passed"):
            gates["14_game_opening_quote_grade"] = _gate(
                "PASS",
                f"joined={gograde.get('n_joined_archive_mid')} rate={gograde.get('join_rate')}",
            )
        else:
            gates["14_game_opening_quote_grade"] = _gate(
                "FAIL", f"game opening grade not passed: {gograde}"
            )
    else:
        gates["14_game_opening_quote_grade"] = _gate(
            "FAIL", "run grade_game_vs_opening_quotes.py"
        )

    stage_g_path = root / STAGE_C_GAME
    stage_g_text = stage_g_path.read_text(encoding="utf-8") if stage_g_path.is_file() else ""
    gates["15_stage_c_game_contract"] = (
        _gate("PASS", str(STAGE_C_GAME).replace("\\", "/"))
        if stage_g_path.is_file() and _accepted(stage_g_text)
        else _gate("FAIL", "missing operator-accepted Stage C game contract")
    )

    family_ready = _family_metrics(grade if grade_path.is_file() else {})
    allowed_families = sorted([f for f, s in family_ready.items() if s.get("allowed")])

    game_clearing = game_grade.get("families_clearing_mae_limits") or {}
    game_allowed = sorted(
        [
            f
            for f, s in game_clearing.items()
            if s.get("clears") and f not in BLOCKED_GAME_BETTING_FAMILIES
        ]
    )

    # D-047: desk method hash must match current challenger.
    from method_hashes import method_hash_d047

    expected_method = method_hash_d047()
    desk_method = None
    desk_meta: dict = {}
    if desk_path.is_file():
        try:
            desk_meta = json.loads(desk_path.read_text(encoding="utf-8"))
            desk_method = desk_meta.get("method_hash")
        except Exception:
            desk_method = None
    method_match = desk_method == expected_method
    if desk_method and not method_match:
        gates["11_method_hash"] = _gate(
            "FAIL",
            f"desk method_hash={desk_method} != expected {expected_method}; "
            "PROSPECTIVE_UNGRADED_AFTER_METHOD_CHANGE",
        )
    elif desk_method:
        gates["11_method_hash"] = _gate("PASS", f"method_hash={desk_method}")
    else:
        gates["11_method_hash"] = _gate(
            "FAIL", "desk missing method_hash — rebuild paper desk under D-047"
        )

    freshness = desk_freshness(
        desk_created_at=desk_meta.get("created_at_utc"),
        freeze_as_of=freeze.get("freeze_as_of_utc"),
    )
    if freshness["level"] == "fail":
        gates["16_desk_freshness"] = _gate(
            "FAIL",
            freshness["banner"] or f"desk age_hours={freshness.get('age_hours')}",
        )
    elif freshness["level"] == "warn":
        gates["16_desk_freshness"] = _gate(
            "PASS_WITH_NOTES",
            freshness["banner"] or f"desk age_hours={freshness.get('age_hours')}",
        )
    elif freshness["level"] == "missing":
        gates["16_desk_freshness"] = _gate(
            "FAIL" if freshness["in_season"] else "PASS_WITH_NOTES",
            freshness["banner"] or "desk/freeze timestamps missing",
        )
    else:
        gates["16_desk_freshness"] = _gate(
            "PASS",
            f"desk/freeze age_hours={freshness.get('age_hours')} "
            f"(warn>{DESK_STALE_WARN_HOURS:.0f}h fail>{DESK_STALE_FAIL_HOURS:.0f}h in-season)",
        )

    # Opening-grade vs current desk bet keys (evidence sync).
    opening_bet_hash = (ograde.get("bet_key_hash") if ograde else None) or None
    desk_bet_hash = desk_meta.get("bet_key_hash")
    opening_synced = bool(
        opening_bet_hash and desk_bet_hash and opening_bet_hash == desk_bet_hash
    )
    if desk_bet_hash and not opening_synced:
        gates["9_opening_quote_grade"] = _gate(
            "FAIL",
            f"opening bet_key_hash={opening_bet_hash!r} != desk {desk_bet_hash}; "
            "PROSPECTIVE_UNGRADED_AFTER_METHOD_CHANGE — re-run grade_paper_vs_opening_quotes.py",
        )

    game_opening_bet_hash = (gograde.get("game_bet_key_hash") if gograde else None) or None
    desk_game_bet_hash = desk_meta.get("game_bet_key_hash")
    game_opening_synced = bool(
        desk_game_bet_hash is not None
        and game_opening_bet_hash is not None
        and game_opening_bet_hash == desk_game_bet_hash
    )
    if desk_game_bet_hash and gograde and not gograde.get("empty_book") and not game_opening_synced:
        gates["14_game_opening_quote_grade"] = _gate(
            "FAIL",
            f"game_bet_key_hash={game_opening_bet_hash!r} != desk {desk_game_bet_hash}; "
            "re-run grade_game_vs_opening_quotes.py",
        )

    # paper scoped uses gates 1-7
    paper_gates_ok = all(
        gates[k]["status"] in {"PASS", "PASS_WITH_NOTES"}
        for k in gates
        if k[0].isdigit() and int(k.split("_", 1)[0]) <= 7
    )
    season_stage_keys = [k for k in gates if int(k.split("_", 1)[0]) <= 11]
    season_gates_ok = all(
        gates[k]["status"] in {"PASS", "PASS_WITH_NOTES"} for k in season_stage_keys
    )
    game_stage_keys = ["12_game_projection_grade", "13_game_opening_quote_archive",
                       "14_game_opening_quote_grade", "15_stage_c_game_contract", "11_method_hash"]
    game_gates_ok = all(
        gates[k]["status"] in {"PASS", "PASS_WITH_NOTES"} for k in game_stage_keys if k in gates
    )
    freshness_ok = gates.get("16_desk_freshness", {}).get("status") in {
        "PASS",
        "PASS_WITH_NOTES",
    }
    stage_c_gates_ok = season_gates_ok  # keep season product flag semantics
    paper_scoped_ready = bool(paper_gates_ok and allowed_families)

    evidence_synced = bool(method_match and opening_synced)
    season_betting_ready = bool(
        season_gates_ok
        and freshness_ok
        and allowed_families
        and paper_scoped_ready
        and evidence_synced
    )
    game_fills_n = int(desk_meta.get("n_game_fills") or 0)
    game_evidence_ok = bool(
        method_match
        and game_gates_ok
        and freshness_ok
        and game_allowed
        and (game_opening_synced or gograde.get("empty_book"))
    )
    game_betting_ready = bool(
        game_evidence_ok and game_fills_n > 0 and gograde.get("passed") and not gograde.get("empty_book")
    )
    live_betting_ready = season_betting_ready  # season-scoped product flag unchanged
    live_orders_armed = False
    betting_ready = season_betting_ready

    blockers: list[str] = []
    if not season_gates_ok:
        blockers.extend(
            [f"gate_{k}" for k, g in gates.items()
             if g["status"] == "FAIL" and int(k.split("_", 1)[0]) <= 11]
        )
    if not evidence_synced:
        blockers.append("PROSPECTIVE_UNGRADED_AFTER_METHOD_CHANGE")
        blockers.append("rebuild_opening_grade_under_d047_method_hash")
    if "passing_yards" not in allowed_families:
        blockers.append("passing_yards_mae_not_ready")
    else:
        blockers.append(
            "passing_yards_allowlisted_on_fill_eligible_slice_d034_broader_gate"
        )
        blockers.append("season_book_diversified_max_3_fills_per_family_d035")
        blockers.append("season_fills_require_model_trust_ge_75_d043")
        blockers.append("volume_peer_shrink_and_rich_entry_void_d037")
        blockers.append("career_recency_blend_rookie_fail_closed_d038")
        blockers.append("team_context_sos_qb_ol_proxies_d039")
        blockers.append("d043_exec_ask_rush_block_portfolio_backfill")
    blockers.append("rush_yards_tds_season_fill_blocked_pending_mae_clear_d046")
    blockers.append("live_orders_armed_false_no_credentials_in_repo")
    blockers.append("season_settlement_pnl_still_prospective")
    blockers.append("listed_depth_is_not_starter_truth")
    blockers.append("nflverse_stats_are_research_proxy_not_official_settlement")
    if not game_gates_ok:
        blockers.extend(
            [f"gate_{k}" for k in game_stage_keys if gates.get(k, {}).get("status") == "FAIL"]
        )
    if game_fills_n <= 0:
        blockers.append("game_fills_empty_after_d047_policy")
    if not game_betting_ready:
        blockers.append("game_betting_ready_pending_fills_and_opening_join")
    else:
        blockers.append(f"game_betting_families={','.join(game_allowed)}")
    blockers.append("game_attempts_completions_most_yards_blocked_d049")
    blockers.append("game_rush_allowlisted_d049_season_still_blocked")
    if freshness["level"] == "fail":
        blockers.append("desk_stale_fail_refresh_before_fills")
    elif freshness["level"] == "warn":
        blockers.append("desk_stale_warn_refresh_recommended")
    elif freshness["level"] == "missing":
        blockers.append("desk_freshness_timestamps_missing")

    if not (root / "data" / "canonical" / "nfl-inactives.parquet").is_file():
        blockers.append("inactives_table_missing")
    else:
        try:
            ina = pd.read_parquet(root / "data" / "canonical" / "nfl-inactives.parquet")
            joined_n = (
                int((ina.get("identity_status") == "JOINED").sum()) if not ina.empty else 0
            )
            if joined_n <= 0:
                blockers.append("2026_week1_inactives_not_published_yet")
            else:
                blockers.append(f"inactives_joined_n={joined_n}")
        except Exception:
            blockers.append("2026_week1_inactives_not_published_yet")

    if not evidence_synced:
        honest_status = "SEASON_PAPER_READY_D047_UNGRADED"
    elif freshness["level"] == "fail":
        honest_status = "DESK_STALE_REFRESH_REQUIRED"
    elif season_betting_ready and game_betting_ready:
        honest_status = "SEASON_AND_GAME_BETTING_READY"
    elif season_betting_ready:
        honest_status = "SEASON_BETTING_READY"
    elif game_betting_ready:
        honest_status = "GAME_BETTING_READY"
    elif paper_scoped_ready:
        honest_status = "PAPER_SCOPED_READY"
    else:
        honest_status = "SHADOW_ONLY"

    return {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": "D-047",
        "method_hash_expected": expected_method,
        "method_hash_desk": desk_method,
        "method_hash_match": method_match,
        "opening_bet_key_hash": opening_bet_hash,
        "desk_bet_key_hash": desk_bet_hash,
        "opening_synced": opening_synced,
        "game_opening_bet_key_hash": game_opening_bet_hash,
        "desk_game_bet_key_hash": desk_game_bet_hash,
        "game_opening_synced": game_opening_synced,
        "betting_ready": betting_ready,
        "live_betting_ready": live_betting_ready,
        "season_betting_ready": season_betting_ready,
        "game_betting_ready": game_betting_ready,
        "live_orders_armed": live_orders_armed,
        "paper_scoped_ready": paper_scoped_ready,
        "paper_scoped_families": allowed_families,
        "season_betting_families": allowed_families if season_betting_ready else [],
        "game_betting_families": game_allowed if game_betting_ready else [],
        "game_mae_clearing_families": game_allowed,
        "family_readiness": family_ready,
        "gates": gates,
        "gates_ok": season_gates_ok and freshness_ok,
        "game_gates_ok": game_gates_ok,
        "paper_gates_ok": paper_gates_ok,
        "desk_freshness": freshness,
        "blockers": blockers,
        "honest_status": honest_status,
        "opening_quote_grade": {
            "passed": bool(ograde.get("passed")),
            "n_joined": ograde.get("n_joined_archive_mid"),
            "join_rate": ograde.get("join_rate"),
            "settlement": (ograde.get("settlement_grade") or {}).get("status"),
            "bet_key_hash": opening_bet_hash,
        },
        "game_opening_quote_grade": {
            "passed": bool(gograde.get("passed")),
            "empty_book": bool(gograde.get("empty_book")),
            "n_joined": gograde.get("n_joined_archive_mid"),
            "join_rate": gograde.get("join_rate"),
            "game_bet_key_hash": game_opening_bet_hash,
        },
        "note": (
            "D-047: season Stage C + game Stage C gates 12–15. "
            "Gate 16: in-season desk/freeze freshness (warn 24h / fail 48h). "
            "game_betting_ready requires governed fills that join archived mids. "
            "live_orders_armed stays false. Prices are not training features."
        ),
    }


def _md(payload: dict) -> str:
    lines = [
        "# Betting readiness",
        "",
        f"- Status: **{payload.get('honest_status')}**",
        f"- paper_scoped_ready: **{payload.get('paper_scoped_ready')}**",
        f"- season_betting_ready: **{payload.get('season_betting_ready')}**",
        f"- game_betting_ready: **{payload.get('game_betting_ready')}**",
        f"- live_betting_ready: **{payload.get('live_betting_ready')}**",
        f"- live_orders_armed: **{payload.get('live_orders_armed')}**",
        f"- betting_ready: **{payload.get('betting_ready')}**",
        f"- Season families: `{', '.join(payload.get('season_betting_families') or []) or 'none'}`",
        f"- Game families: `{', '.join(payload.get('game_betting_families') or []) or 'none'}`",
        "",
    ]
    freshness = payload.get("desk_freshness") or {}
    if freshness:
        lines.extend(
            [
                "## Desk freshness",
                "",
                f"- level: **{freshness.get('level')}**",
                f"- age_hours: **{freshness.get('age_hours')}** "
                f"(warn>{freshness.get('warn_hours')} / fail>{freshness.get('fail_hours')})",
                f"- oldest_as_of_utc: `{freshness.get('oldest_as_of_utc')}`",
                f"- banner: {freshness.get('banner') or 'none'}",
                "",
            ]
        )
    lines.extend(["## Gates", ""])
    for key, gate in (payload.get("gates") or {}).items():
        lines.append(f"- `{key}`: **{gate['status']}** — {gate['detail']}")
    lines.extend(["", "## Family readiness", ""])
    for fam, stats in sorted((payload.get("family_readiness") or {}).items()):
        mark = "ALLOW" if stats.get("allowed") else "block"
        lines.append(
            f"- `{fam}`: {mark} MAE={stats['mae']:.2f} limit={stats['limit']} n={stats['n']} ({stats['slice']})"
        )
    lines.extend(["", "## Blockers", ""])
    for b in payload.get("blockers") or []:
        lines.append(f"- `{b}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    # The archived D-047 existence/MAE gates cannot authorize the V2 model.
    from forecast_v2.evidence import read_run
    folder,manifest=read_run(LANE_ROOT)
    if folder:
        payload=json.loads((folder/'readiness.json').read_text())
        print(json.dumps(payload))
        return 0 if payload.get('promoted') else 2
    print(json.dumps({'honest_status':'LEGACY_EVIDENCE_UNVALIDATED','promoted':False,'live_orders_armed':False}))
    return 2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    payload = assess(root)

    week1 = {
        "as_of_utc": payload["created_at_utc"],
        "week1_kickoff_approx": "2026-09-10",
        "betting_ready": payload["betting_ready"],
        "live_betting_ready": payload["live_betting_ready"],
        "season_betting_ready": payload["season_betting_ready"],
        "game_betting_ready": payload["game_betting_ready"],
        "live_orders_armed": payload["live_orders_armed"],
        "paper_scoped_ready": payload["paper_scoped_ready"],
        "paper_scoped_families": payload["paper_scoped_families"],
        "season_betting_families": payload["season_betting_families"],
        "game_betting_families": payload["game_betting_families"],
        "honest_status": payload["honest_status"],
        "desk_freshness": payload.get("desk_freshness"),
        "frozen_family": "passing_yards",
        "program": "docs/program.json",
        "blockers": payload["blockers"],
        "honest_week1_target": (
            "season-scoped betting ready under D-031; game Stage C gates 12–15 under D-047; "
            "game_betting_ready when governed fills join archived mids; "
            "live_orders_armed=false"
        ),
        "path_doc": "docs/path-to-betting-ready.md",
        "stage_c_contract": str(STAGE_C).replace("\\", "/"),
        "stage_c_game_contract": str(STAGE_C_GAME).replace("\\", "/"),
        "assessment": str(OUT_JSON).replace("\\", "/"),
    }

    for path, kind, data in [
        (root / OUT_JSON, "json", payload),
        (root / OUT_MD, "md", _md(payload)),
        (root / WEEK1, "json", week1),
    ]:
        assert_lane06_write_allowed(path, root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "json":
            write_json(path, data)
        else:
            path.write_text(data, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "honest_status": payload["honest_status"],
                "paper_scoped_ready": payload["paper_scoped_ready"],
                "season_betting_ready": payload["season_betting_ready"],
                "game_betting_ready": payload["game_betting_ready"],
                "game_gates_ok": payload["game_gates_ok"],
                "live_betting_ready": payload["live_betting_ready"],
                "live_orders_armed": payload["live_orders_armed"],
                "season_betting_families": payload["season_betting_families"],
                "game_betting_families": payload["game_betting_families"],
            }
        )
    )
    return 0 if payload["gates_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
