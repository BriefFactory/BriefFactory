"""Forward game-week player-prop projections (D-047 Phase 1).

Uses chronological box-score baselines through the prior season, then applies
matchup context for the target week. No market prices as features.
"""



from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from box_score_baseline import (  # noqa: E402
    ATTEMPT_BINS,
    FORECAST_POSITIONS,
    PASS_VOLUME_PRIOR_GAMES,
    PRIOR_GAMES,
    SHRINK_K,
    attach_attempts,
    chronological_baseline,
    error_slices,
    volume_ypa_passing,
)
from build_passing_yards_outcomes import latest_capture, load_games  # noqa: E402
from common import utc_now, write_json  # noqa: E402
from lane06_paths import LANE_ROOT, assert_lane06_write_allowed, assert_not_lane05_path  # noqa: E402
from season_projections import (  # noqa: E402
    BINARY_GAME_FAMILIES,
    COUNT_FAMILIES,
    FAMILY_POS,
    _norm_pos,
    _norm_team,
)

GAME_PROJECTION_FAMILIES = tuple(sorted(COUNT_FAMILIES | BINARY_GAME_FAMILIES))
GAME_PROJ_PARQUET = Path("data/processed/game-projections.parquet")
GAME_PROJ_CSV = Path("reports/game-projections-latest.csv")
ACTIVE_ROSTER = Path("data/canonical/active-roster-latest.parquet")
MIN_PRIOR_GAMES = 1
FILL_ELIGIBLE_MIN_PRIOR_GAMES = PRIOR_GAMES
GAME_CAL_JSON = Path("reports/game-projection-calibration-latest.json")

# D-052: pass volume families require listed QB1; clear means when role fails.
PASS_STARTER_FAMILIES = frozenset(
    {
        "passing_yards",
        "passing_tds",
        "completions",
        "attempts",
        "interceptions",
    }
)

# D-047: per-game MAE caps (~ season limits / sqrt(17)), rounded for readability.
GAME_FAMILY_MAE_LIMITS: dict[str, float] = {
    "passing_yards": 121.0,
    "rushing_yards": 27.0,
    "receiving_yards": 44.0,
    "receptions": 5.0,
    "passing_tds": 2.0,
    "rushing_tds": 0.55,
    "receiving_tds": 0.65,
    "completions": 5.0,
    "attempts": 7.0,
    "field_goals": 1.5,
    "fantasy_points_ppr": 8.0,
    "rushing_attempts": 5.0,
    "scrimmage_yards": 35.0,
    "interceptions": 0.75,
    "longest_reception": 18.0,
    "longest_rush": 12.0,
    # Binary families graded on Brier; MAE limits unused for fill-clearing.
    "anytime_td": 0.35,
    "first_td": 0.20,
    "team_first_td": 0.25,
}


def played_through_prior(outcomes: pd.DataFrame, prior_season: int) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame()
    return outcomes.loc[
        (pd.to_numeric(outcomes["season"], errors="coerce") <= int(prior_season))
        & (outcomes["season_type"].astype(str).str.upper() == "REG")
        & (outcomes["participation_flag"].astype(str).str.upper() == "PLAYED")
        & outcomes["player_id"].notna()
        & outcomes["official_outcome"].notna()
    ].copy()


def week_team_schedule(
    games: pd.DataFrame,
    *,
    schedule_season: int,
    week: int,
) -> pd.DataFrame:
    if games.empty:
        return pd.DataFrame(
            columns=["team", "opponent", "kickoff_utc", "game_id", "season", "week"]
        )
    work = games.copy()
    work["season"] = pd.to_numeric(work["season"], errors="coerce")
    work["week"] = pd.to_numeric(work["week"], errors="coerce")
    hit = work.loc[
        (work["season"] == int(schedule_season))
        & (work["week"] == int(week))
        & (work["season_type"].astype(str).str.upper() == "REG")
    ].copy()
    if hit.empty:
        return pd.DataFrame(
            columns=["team", "opponent", "kickoff_utc", "game_id", "season", "week"]
        )
    hit["team"] = hit["team"].map(_norm_team)
    hit["opponent"] = hit["opponent"].map(_norm_team)
    return hit[
        ["team", "opponent", "kickoff_utc", "game_id", "season", "week"]
    ].drop_duplicates(subset=["team"], keep="first")


def _family_rows(outcomes: pd.DataFrame, family: str, prior_season: int) -> pd.DataFrame:
    work = played_through_prior(outcomes, prior_season)
    if work.empty:
        return work
    work = work.loc[work["prop_family"].astype(str) == family].copy()
    allowed = FAMILY_POS.get(family) or FORECAST_POSITIONS.get(family)
    if allowed is not None and "position" in work.columns:
        work = work.loc[work["position"].astype(str).str.upper().isin(allowed)].copy()
    return work


def last_forward_forecast(
    outcomes: pd.DataFrame,
    family: str,
    *,
    prior_season: int,
) -> pd.DataFrame:
    """A genuine next-game row including the latest completed historical outcome."""
    rows = _family_rows(outcomes, family, prior_season)
    if rows.empty:
        return pd.DataFrame()
    from forecast_v2.features import transform
    future = rows.sort_values('kickoff_utc').groupby('player_id',as_index=False).tail(1).copy()
    future['kickoff_utc'] = (pd.to_datetime(rows.kickoff_utc,utc=True).max()+pd.Timedelta(days=1)).isoformat()
    future['game_id'] = 'FORWARD_' + future.player_id.astype(str)
    for col, default in [('team','UNK'),('opponent','UNK'),('position','UNK'),('week',1)]:
        if col not in rows: rows[col] = default
        if col not in future: future[col] = default
    features = transform(rows,future)
    last = features.loc[features.is_future].copy()
    last['predicted_mean'] = last['baseline']
    last['baseline_status'] = 'OK'
    last['prediction_basis'] = 'genuine_next_game_shared_engine_v2'
    return last


def _roster_index(active_roster: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if active_roster is None or active_roster.empty:
        return {}
    out: dict[str, dict[str, object]] = {}
    for row in active_roster.to_dict(orient="records"):
        pid = str(row.get("player_id") or "")
        if not pid:
            continue
        out[pid] = {
            "team": _norm_team(row.get("team")),
            "position": _norm_pos(row.get("position")),
            "on_53": bool(row.get("on_53", True)),
            "display_name": row.get("display_name"),
        }
    return out


def _role_map(roles: pd.DataFrame) -> dict[str, dict[str, object]]:
    if roles is None or roles.empty:
        return {}
    out: dict[str, dict[str, object]] = {}
    for row in roles.to_dict(orient="records"):
        pid = str(row.get("player_id") or "")
        if not pid:
            continue
        out[pid] = row
    return out


def _season_per_game(season_preds: pd.DataFrame | None) -> dict[tuple[str, str], float]:
    if season_preds is None or season_preds.empty:
        return {}
    out: dict[tuple[str, str], float] = {}
    for row in season_preds.to_dict(orient="records"):
        rate = row.get("per_game_rate")
        if rate is None or pd.isna(rate):
            continue
        out[(str(row["player_id"]), str(row["prop_family"]))] = float(rate)
    return out


def _candidate_keys(
    roles: pd.DataFrame,
    roster_idx: dict[str, dict[str, object]],
    market_targets: pd.DataFrame | None,
) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    if market_targets is not None and not market_targets.empty:
        for row in market_targets.to_dict(orient="records"):
            fam = str(row.get("prop_family") or "")
            if fam in COUNT_FAMILIES or fam in BINARY_GAME_FAMILIES:
                keys.add((str(row["player_id"]), fam))
    if roles is not None and not roles.empty:
        for row in roles.to_dict(orient="records"):
            pid = str(row.get("player_id") or "")
            pos = _norm_pos(row.get("pos_abb"))
            if not pid:
                continue
            for family, allowed in FAMILY_POS.items():
                if family not in COUNT_FAMILIES and family not in BINARY_GAME_FAMILIES:
                    continue
                if pos and pos in allowed:
                    keys.add((pid, family))
    for pid in roster_idx:
        pos = roster_idx[pid].get("position")
        for family, allowed in FAMILY_POS.items():
            if family not in COUNT_FAMILIES and family not in BINARY_GAME_FAMILIES:
                continue
            if pos and str(pos) in allowed:
                keys.add((pid, family))
    return keys


def _assess_role(
    *,
    family: str,
    role: dict[str, object] | None,
    roster: dict[str, object] | None,
    position: str | None,
    roster_gate_active: bool,
) -> tuple[bool, bool, float | None, list[str]]:
    flags: list[str] = []
    pos = _norm_pos((role or {}).get("pos_abb") or (roster or {}).get("position") or position)
    allowed = FAMILY_POS.get(family)
    pos_ok = bool(pos and allowed and pos in allowed)
    if not pos_ok:
        flags.append("position_mismatch")

    listed_rank = None if role is None else role.get("listed_rank")
    listed_rank_f = None if listed_rank is None or pd.isna(listed_rank) else float(listed_rank)

    if roster_gate_active:
        on_53 = bool(roster and roster.get("on_53", False))
        if not on_53:
            flags.append("not_on_53")
    else:
        on_53 = True

    if family in PASS_STARTER_FAMILIES or family == "field_goals":
        rank_ok = listed_rank_f is not None and listed_rank_f <= 1.0
    else:
        rank_ok = listed_rank_f is not None and listed_rank_f <= 2.0

    if listed_rank_f is None:
        flags.append("listed_rank_missing")
    elif listed_rank_f > 1.0:
        flags.append("listed_rank_gt_1")
        if family in PASS_STARTER_FAMILIES:
            flags.append("pass_requires_qb1_d052")

    role_ok = bool(on_53 and pos_ok and rank_ok)
    role_uncertain = bool(
        listed_rank_f is None or listed_rank_f > 1.0 or not pos_ok or (roster is None and role is None)
    )
    return role_ok, role_uncertain, listed_rank_f, flags


def project_game_week(
    outcomes: pd.DataFrame,
    *,
    schedule_season: int,
    week: int,
    prior_season: int,
    roles: pd.DataFrame,
    games: pd.DataFrame | None = None,
    active_roster: pd.DataFrame | None = None,
    context_bundle: dict[str, Any] | None = None,
    season_preds: pd.DataFrame | None = None,
    market_targets: pd.DataFrame | None = None,
    inactives: pd.DataFrame | None = None,
    availability: pd.DataFrame | None = None,
    team_defense: pd.DataFrame | None = None,
    game_calibration: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Project forward means for one REG week."""
    schedule = week_team_schedule(
        games if games is not None else pd.DataFrame(),
        schedule_season=schedule_season,
        week=week,
    )
    roster_idx = _roster_index(active_roster)
    roster_gate_active = bool(roster_idx)
    role_map = _role_map(roles)
    season_pg = _season_per_game(season_preds)
    candidates = _candidate_keys(roles, roster_idx, market_targets)

    forecast_by_family: dict[str, pd.DataFrame] = {}
    for family in GAME_PROJECTION_FAMILIES:
        fwd = last_forward_forecast(outcomes, family, prior_season=prior_season)
        if not fwd.empty:
            forecast_by_family[family] = fwd.set_index("player_id", drop=False)

    rows: list[dict[str, object]] = []
    for player_id, family in sorted(candidates):
        role = role_map.get(player_id)
        roster = roster_idx.get(player_id)
        fwd = forecast_by_family.get(family)
        fwd_row = None if fwd is None or player_id not in fwd.index else fwd.loc[player_id]
        if isinstance(fwd_row, pd.DataFrame):
            fwd_row = fwd_row.iloc[0]

        # Prefer JOINED listed team, else current active-roster team (not prior-season club).
        team = _norm_team((role or {}).get("team") or (roster or {}).get("team"))
        if fwd_row is not None and not team:
            team = _norm_team(fwd_row.get("team"))
        sched = schedule.loc[schedule["team"] == team].head(1) if team else pd.DataFrame()
        opponent = None if sched.empty else sched.iloc[0]["opponent"]
        kickoff = None if sched.empty else sched.iloc[0]["kickoff_utc"]
        game_id = None if sched.empty else sched.iloc[0]["game_id"]

        role_ok, role_uncertain, listed_rank_f, role_flags = _assess_role(
            family=family,
            role=role,
            roster=roster,
            position=None if fwd_row is None else fwd_row.get("position"),
            roster_gate_active=roster_gate_active,
        )

        model_mean = None
        prior_n = 0.0
        basis = "no_model"
        no_model_reason = None

        if fwd_row is not None:
            prior_n = float(fwd_row.get("prior_n") or 0.0)
            status = str(fwd_row.get("baseline_status") or "OK")
            if status == "OK" and fwd_row.get("predicted_mean") is not None and not pd.isna(
                fwd_row["predicted_mean"]
            ):
                model_mean = float(fwd_row["predicted_mean"])
                basis = str(fwd_row.get("prediction_basis") or "forward_prior5_league_shrink")
                if prior_n < 3:
                    basis = "forward_thin_history"
                    role_flags.append("thin_prior_games")
            else:
                no_model_reason = "insufficient_history"
                role_flags.append("insufficient_history")
        else:
            no_model_reason = "no_family_history"

        if model_mean is not None and (player_id, family) in season_pg and family not in BINARY_GAME_FAMILIES:
            blended = 0.75 * model_mean + 0.25 * season_pg[(player_id, family)]
            model_mean = float(blended)
            basis = f"{basis}_blend_season_pg"

        if model_mean is not None and family in BINARY_GAME_FAMILIES:
            model_mean = float(min(1.0, max(0.0, model_mean)))
            role_flags.append("binary_probability")

        context_mult = 1.0
        opp_flags: list[str] = []
        if (
            model_mean is not None
            and context_bundle
            and team
            and family not in BINARY_GAME_FAMILIES
        ):
            from team_context_features import apply_bundle_to_projection

            model_mean, ctx_flags, detail = apply_bundle_to_projection(
                float(model_mean),
                family=family,
                team=team,
                bundle=context_bundle,
                scope="game",
                opponent=opponent,
            )
            opp_flags.extend(ctx_flags)
            context_mult = float(detail.get("context_mult") or 1.0)
            # Do not overwrite schedule opponent with stale Week-1 context map.
            basis = f"{basis}_plus_team_context"

        # D-052: apply half-step residual bias to game means (mirrors season).
        if model_mean is not None and game_calibration and family not in BINARY_GAME_FAMILIES:
            from season_rec_upgrades import apply_family_bias_correction

            model_mean, bias_flag = apply_family_bias_correction(
                float(model_mean), family, game_calibration, strength=0.50
            )
            if bias_flag:
                role_flags.append("game_bias_corrected_d052")
                role_flags.append(bias_flag)
                basis = f"{basis}_game_bias_d052"

        # D-052: no ghost means for non-QB1 / failed pass role.
        if not role_ok and family in PASS_STARTER_FAMILIES:
            model_mean = None
            basis = "void_pass_role_not_ok_d052"
            no_model_reason = "pass_starter_gate"
            role_flags.append("mean_cleared_role_gate_d052")

        player_name = None
        if role:
            player_name = role.get("player_name")
        if not player_name and roster:
            player_name = roster.get("display_name")
        if not player_name and fwd_row is not None:
            player_name = fwd_row.get("display_name")

        row = {
            "player_id": player_id,
            "prop_family": family,
            "market_scope": "game",
            "model_mean": model_mean,
            "prediction_basis": basis,
            "no_model_reason": no_model_reason,
            "prior_n": prior_n,
            "team": team,
            "opponent": opponent,
            "week": int(week),
            "schedule_season": int(schedule_season),
            "kickoff_utc": kickoff,
            "game_id": game_id,
            "role_ok": bool(role_ok),
            "role_uncertain": bool(role_uncertain),
            "listed_rank": listed_rank_f,
            "pos_abb": _norm_pos((role or {}).get("pos_abb") or (roster or {}).get("position")),
            "player_name": player_name,
            "role_flags": ",".join(role_flags) if role_flags else "",
            "opp_flags": ",".join(opp_flags) if opp_flags else "",
            "context_mult": context_mult,
            "on_53": bool(roster.get("on_53")) if roster else None,
            "training_feature": False,
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    if not out.empty and inactives is not None and not inactives.empty and "kickoff_utc" in out.columns:
        try:
            from nfl_inactives import apply_pregame_inactives

            voided = apply_pregame_inactives(out.assign(baseline_status="OK"), inactives)
            inactive_mask = voided.get("baseline_status", pd.Series(dtype=str)).astype(str).eq("INACTIVE")
            if inactive_mask.any():
                out.loc[inactive_mask.values, "role_ok"] = False
                out.loc[inactive_mask.values, "model_mean"] = None
                out.loc[inactive_mask.values, "role_flags"] = (
                    out.loc[inactive_mask.values, "role_flags"].astype(str) + ",listed_inactive"
                )
                out.loc[inactive_mask.values, "prediction_basis"] = "void_listed_inactive"
        except Exception:
            pass
    if not out.empty and (
        (availability is not None and not availability.empty)
        or (team_defense is not None and not team_defense.empty)
    ):
        try:
            from player_availability import apply_availability_to_game_preds

            out = apply_availability_to_game_preds(
                out,
                availability if availability is not None else pd.DataFrame(),
                team_defense=team_defense,
            )
        except Exception:
            pass
    return out


def _family_played_rows(outcomes: pd.DataFrame, family: str) -> pd.DataFrame:
    if outcomes.empty:
        return pd.DataFrame()
    work = outcomes.loc[
        (outcomes["season_type"].astype(str).str.upper() == "REG")
        & (outcomes["participation_flag"].astype(str).str.upper() == "PLAYED")
        & (outcomes["prop_family"].astype(str) == family)
        & outcomes["player_id"].notna()
        & outcomes["official_outcome"].notna()
    ].copy()
    allowed = FAMILY_POS.get(family) or FORECAST_POSITIONS.get(family)
    if allowed is not None and "position" in work.columns:
        work = work.loc[work["position"].astype(str).str.upper().isin(allowed)].copy()
    return work


def _passing_chronological_forecast(
    rows: pd.DataFrame, outcomes: pd.DataFrame
) -> pd.DataFrame:
    with_att = attach_attempts(rows, outcomes)
    last5 = chronological_baseline(with_att, prop_family="passing_yards")
    volume = volume_ypa_passing(
        with_att, shrink_k=SHRINK_K, prior_games=PASS_VOLUME_PRIOR_GAMES
    )
    compare = last5[["game_id", "player_id", "predicted_mean"]].rename(
        columns={"predicted_mean": "predicted_mean_last5"}
    )
    return volume.merge(compare, on=["game_id", "player_id"], how="left")


def build_chronological_game_forecasts(
    outcomes: pd.DataFrame,
    *,
    families: tuple[str, ...] | None = None,
    inactives: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per-game chronological baselines for calibration and holdout grade."""
    fams = families or GAME_PROJECTION_FAMILIES
    frames: list[pd.DataFrame] = []
    for family in fams:
        rows = _family_played_rows(outcomes, family)
        if rows.empty:
            continue
        if family == "passing_yards":
            forecast = _passing_chronological_forecast(rows, outcomes)
        else:
            forecast = chronological_baseline(
                rows, shrink_k=SHRINK_K, prior_games=PRIOR_GAMES, prop_family=family
            )
            forecast["predicted_mean_last5"] = forecast["predicted_mean"]
        forecast = forecast.reset_index(drop=True)
        if inactives is not None and not inactives.empty:
            try:
                from nfl_inactives import apply_pregame_inactives

                forecast = apply_pregame_inactives(forecast, inactives)
            except Exception:
                pass
        frames.append(forecast)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def fit_game_calibration(
    outcomes: pd.DataFrame,
    *,
    train_seasons: tuple[int, ...] = (2022, 2023, 2024),
    inactives: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit per-family residual scales from chronological game forecasts."""
    forecasts = build_chronological_game_forecasts(outcomes, inactives=inactives)
    if forecasts.empty:
        return {"method": "game_chrono_residual_fit_d047", "family_sigma": {}, "family_mae": {}}

    scored = forecasts.loc[
        forecasts["season"].isin(list(train_seasons))
        & (forecasts["baseline_status"].astype(str) == "OK")
        & forecasts["predicted_mean"].notna()
        & forecasts["official_outcome"].notna()
    ].copy()
    scored["error"] = pd.to_numeric(scored["official_outcome"], errors="coerce") - pd.to_numeric(
        scored["predicted_mean"], errors="coerce"
    )
    scored = scored.loc[scored["error"].notna()].copy()

    family_sigma: dict[str, float] = {}
    family_mae: dict[str, float] = {}
    family_bias: dict[str, float] = {}
    family_n: dict[str, int] = {}
    for family, chunk in scored.groupby("prop_family"):
        fam = str(family)
        errs = chunk["error"].astype(float)
        if errs.empty:
            continue
        family_n[fam] = int(len(errs))
        family_mae[fam] = float(errs.abs().mean())
        family_bias[fam] = float(errs.mean())
        rmse = float((errs.pow(2).mean()) ** 0.5)
        family_sigma[fam] = float(max(rmse, family_mae[fam] * 1.25, 1.0))

    return {
        "method": "game_chrono_residual_fit_d047",
        "train_seasons": list(train_seasons),
        "family_sigma": family_sigma,
        "family_mae": family_mae,
        "family_bias": family_bias,
        "family_n": family_n,
        "n_scored_rows": int(sum(family_n.values())),
        "mae_limits": GAME_FAMILY_MAE_LIMITS,
        "note": (
            "Residuals from chronological per-game baselines (passing=attempts×YPA) "
            "on train seasons. No market prices. Inactive voids applied when canonical "
            "inactives are available."
        ),
    }


def calibrated_game_sigma(
    family: str,
    mean: float,
    calibration: dict[str, Any] | None,
    *,
    role_uncertain: bool = False,
) -> float:
    from paper_prop_diagnostics import game_sigma

    sigmas = (calibration or {}).get("family_sigma") or {}
    if family in sigmas:
        base = float(sigmas[family])
    else:
        base = game_sigma(family, mean)
    if role_uncertain:
        base *= 1.20
    floor = abs(float(mean)) * 0.12
    return float(max(base, floor, 1.0))


def load_games_for_root(root: Path) -> pd.DataFrame:
    capture = latest_capture(root)
    path = capture / "schedules" / "games.csv"
    if not path.is_file():
        return pd.DataFrame()
    return load_games(path, season_types=("REG",))


def write_game_projection_artifacts(root: Path, frame: pd.DataFrame) -> dict[str, str]:
    parquet_path = root / GAME_PROJ_PARQUET
    csv_path = root / GAME_PROJ_CSV
    assert_lane06_write_allowed(parquet_path, root=root)
    assert_lane06_write_allowed(csv_path, root=root)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(parquet_path, index=False)
    frame.to_csv(csv_path, index=False)
    report = {
        "created_at_utc": utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_rows": int(len(frame)),
        "n_with_model_mean": int(frame["model_mean"].notna().sum()) if not frame.empty else 0,
        "n_role_ok": int(frame["role_ok"].sum()) if not frame.empty and "role_ok" in frame.columns else 0,
        "parquet": str(GAME_PROJ_PARQUET).replace("\\", "/"),
        "csv": str(GAME_PROJ_CSV).replace("\\", "/"),
    }
    report_path = root / "reports" / "game-projections-build-latest.json"
    assert_lane06_write_allowed(report_path, root=root)
    write_json(report_path, report)
    return {"parquet": str(parquet_path), "csv": str(csv_path), "report": str(report_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LANE_ROOT)
    parser.add_argument("--prior-season", type=int, default=2025)
    parser.add_argument("--schedule-season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    assert_not_lane05_path(root)

    schedule_season = int(args.schedule_season or (args.prior_season + 1))
    from schedule_kickoffs import infer_current_reg_week

    week = int(args.week) if args.week is not None else infer_current_reg_week(
        root, schedule_season=schedule_season
    )
    outcomes_path = root / "data" / "canonical" / "player-prop-outcomes.parquet"
    if not outcomes_path.is_file():
        raise FileNotFoundError(f"missing {outcomes_path}")
    outcomes = pd.read_parquet(outcomes_path)

    ourlads_path = root / "data" / "canonical" / "ourlads-depth-chart-latest.parquet"
    ourlads = pd.read_parquet(ourlads_path) if ourlads_path.is_file() else pd.DataFrame()
    watch_path = root / "data" / "processed" / "named-watch-list.parquet"
    watch = pd.read_parquet(watch_path) if watch_path.is_file() else pd.DataFrame()
    from season_projections import listed_role_index

    roles = listed_role_index(watch, ourlads)

    active_roster = None
    roster_path = root / ACTIVE_ROSTER
    if roster_path.is_file():
        active_roster = pd.read_parquet(roster_path)

    context_bundle = None
    try:
        from team_context_features import build_context_bundle

        context_bundle = build_context_bundle(
            root,
            prior_season=args.prior_season,
            schedule_season=schedule_season,
            week=week,
        )
    except Exception:
        context_bundle = None

    season_preds = None
    season_path = root / "data" / "processed" / "season-projections.parquet"
    if season_path.is_file():
        season_preds = pd.read_parquet(season_path)

    inactives = pd.DataFrame()
    for rel in ("data/canonical/nfl-inactives.parquet", "data/canonical/nfl-inactives-latest.parquet"):
        path = root / rel
        if path.is_file():
            try:
                inactives = pd.read_parquet(path)
                break
            except Exception:
                inactives = pd.DataFrame()

    preds = project_game_week(
        outcomes,
        schedule_season=schedule_season,
        week=week,
        prior_season=args.prior_season,
        roles=roles,
        games=load_games_for_root(root),
        active_roster=active_roster,
        context_bundle=context_bundle,
        season_preds=season_preds,
        inactives=inactives,
    )
    artifacts = write_game_projection_artifacts(root, preds)
    print(
        json.dumps(
            {
                "ok": True,
                "n_rows": int(len(preds)),
                "n_with_model_mean": int(preds["model_mean"].notna().sum()) if not preds.empty else 0,
                **artifacts,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
