"""Naive chronological box-score forecasts. No market features. Not a bet."""

from __future__ import annotations

import pandas as pd

SHRINK_K = 5
PRIOR_GAMES = 5
HOLDOUT_SEASON = 2025

# Who we even try to guess for. Depth-chart rank is not used here.
# Inactives are applied after the guess, as a void, not as a training feature.
FORECAST_POSITIONS: dict[str, frozenset[str]] = {
    "passing_yards": frozenset({"QB"}),
    "passing_tds": frozenset({"QB"}),
    "completions": frozenset({"QB"}),
    "attempts": frozenset({"QB"}),
    "interceptions": frozenset({"QB"}),
    "rushing_yards": frozenset({"RB", "FB", "HB", "QB"}),
    "rushing_tds": frozenset({"RB", "FB", "HB", "QB"}),
    "rushing_attempts": frozenset({"RB", "FB", "HB", "QB"}),
    "receiving_yards": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receptions": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "receiving_tds": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "field_goals": frozenset({"K"}),
    "fantasy_points_ppr": frozenset({"QB", "RB", "WR", "TE", "FB", "HB"}),
    "scrimmage_yards": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
    "longest_reception": frozenset({"WR", "TE", "RB", "FB", "HB"}),
    "longest_rush": frozenset({"RB", "FB", "HB", "QB", "WR"}),
    "anytime_td": frozenset({"RB", "WR", "TE", "FB", "HB"}),
    "first_td": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
    "team_first_td": frozenset({"RB", "WR", "TE", "FB", "HB", "QB"}),
}

BINARY_FAMILIES = frozenset({"anytime_td", "first_td", "team_first_td"})
# Cap how hard career binary rates pull vs league (role changes still matter).
BINARY_RATE_SHRINK_CAP = 32.0
FULL_GAME_ATTEMPTS = 15
# D-055: pass yards attempts×YPA use a longer window so late-season script
# cold streaks (Allen W13–W16) do not pin QB1 means near 190.
PASS_VOLUME_PRIOR_GAMES = 10
# D-052: cameo/backup attempt histories must not shrink toward full-game league mean.
BACKUP_ATTEMPTS_PRIOR = 5.0
BACKUP_ATTEMPTS_THRESHOLD = 10.0


ATTEMPT_BINS = (
    ("att_0_9", 0, 10),
    ("att_10_19", 10, 20),
    ("att_20_29", 20, 30),
    ("att_30_39", 30, 40),
    ("att_40_plus", 40, 200),
    ("att_15_plus", 15, 200),
)


def apply_backup_attempts_shrink(
    predicted_attempts: pd.Series,
    prior_5_attempts: pd.Series,
    prior_n: pd.Series,
    *,
    shrink_k: int = SHRINK_K,
    backup_prior: float = BACKUP_ATTEMPTS_PRIOR,
    threshold: float = BACKUP_ATTEMPTS_THRESHOLD,
) -> pd.Series:
    """Re-shrink low-volume attempt histories toward a backup prior (D-052)."""
    out = pd.to_numeric(predicted_attempts, errors="coerce").astype(float).copy()
    prior5 = pd.to_numeric(prior_5_attempts, errors="coerce")
    n = pd.to_numeric(prior_n, errors="coerce").fillna(0.0).astype(float)
    mask = prior5.notna() & (prior5 < float(threshold))
    if not mask.any():
        return out
    weight = n / (n + float(shrink_k))
    shrunk = weight * prior5 + (1.0 - weight) * float(backup_prior)
    # No history → backup prior, not full-game league.
    shrunk = shrunk.where(n > 0, float(backup_prior))
    out.loc[mask] = shrunk.loc[mask]
    return out


def chronological_baseline(
    played: pd.DataFrame,
    shrink_k: int = SHRINK_K,
    prior_games: int = PRIOR_GAMES,
    prop_family: str | None = None,
) -> pd.DataFrame:
    work = played.loc[played["participation_flag"] == "PLAYED"].copy()
    if work.empty:
        raise ValueError("no PLAYED rows")
    if prop_family is not None:
        work["prop_family"] = prop_family
    elif "prop_family" not in work.columns:
        work["prop_family"] = "passing_yards"
    work["kickoff_utc"] = work["kickoff_utc"].astype("string")
    work = work.sort_values(["kickoff_utc", "game_id", "player_id"]).reset_index(drop=True)
    work["official_outcome"] = pd.to_numeric(work["official_outcome"], errors="coerce")
    work = work.loc[work["official_outcome"].notna()].copy()
    if work.empty:
        raise ValueError("no numeric outcomes")

    family = str(prop_family or work["prop_family"].iloc[0] if len(work) else "")
    grouped = work.groupby("player_id", sort=False)["official_outcome"]
    work["prior_n"] = work.groupby("player_id", sort=False).cumcount()
    work["prior_5_mean"] = grouped.transform(
        lambda series: series.shift(1).rolling(prior_games, min_periods=1).mean()
    )

    league_mean: list[float] = []
    running_sum = 0.0
    running_n = 0
    last_kickoff = None
    pending_sum = 0.0
    pending_n = 0
    for row in work.itertuples(index=False):
        kickoff = row.kickoff_utc
        if last_kickoff is not None and kickoff != last_kickoff:
            running_sum += pending_sum
            running_n += pending_n
            pending_sum = 0.0
            pending_n = 0
        if running_n == 0:
            league_mean.append(float("nan"))
        else:
            league_mean.append(running_sum / running_n)
        pending_sum += float(row.official_outcome)
        pending_n += 1
        last_kickoff = kickoff
    work["league_mean_prior"] = league_mean

    prior_n = work["prior_n"].astype(float)
    league = work["league_mean_prior"]
    # Shrink weight must match the sample behind player_mean. Career n + 5-game
    # mean zeros out stars after a cold streak (Allen team_first_td → 0.6%).
    if family in BINARY_FAMILIES:
        # Rare binary events: career-to-date rate, not a 5-game window (D-054).
        work["prior_rate_mean"] = grouped.transform(
            lambda series: series.shift(1).expanding(min_periods=1).mean()
        )
        player_mean = work["prior_rate_mean"]
        window_n = prior_n.clip(upper=BINARY_RATE_SHRINK_CAP)
        method = "prior_career_rate_shrunk_to_league_d054"
    else:
        player_mean = work["prior_5_mean"]
        window_n = prior_n.clip(upper=float(prior_games))
        method = "prior_5_shrunk_to_league_mean"
    weight = window_n / (window_n + float(shrink_k))
    shrunk = weight * player_mean + (1.0 - weight) * league
    work["predicted_mean"] = shrunk
    work.loc[prior_n == 0, "predicted_mean"] = league
    if family == "attempts":
        work["predicted_mean"] = apply_backup_attempts_shrink(
            work["predicted_mean"],
            work["prior_5_mean"],
            work["prior_n"],
            shrink_k=shrink_k,
        )
        work["method"] = "prior_5_shrunk_backup_aware_attempts_d052"
    else:
        work["method"] = method
    work["baseline_status"] = "OK"
    work.loc[work["predicted_mean"].isna(), "baseline_status"] = "INSUFFICIENT_HISTORY"
    work["market_line"] = pd.NA
    work["predicted_p_over"] = pd.NA
    return work


def metrics(frame: pd.DataFrame, kind: str = "count") -> dict[str, object]:
    scored = frame.loc[frame["baseline_status"] == "OK"].copy()
    if scored.empty:
        return {"n": 0, "kind": kind}
    err = scored["predicted_mean"] - scored["official_outcome"]
    out: dict[str, object] = {
        "n": int(len(scored)),
        "kind": kind,
        "mae": round(float(err.abs().mean()), 4),
        "rmse": round(float((err.pow(2).mean()) ** 0.5), 4),
        "predicted_mean_avg": round(float(scored["predicted_mean"].mean()), 4),
        "actual_mean": round(float(scored["official_outcome"].mean()), 4),
    }
    if kind == "binary":
        p = scored["predicted_mean"].clip(0.0, 1.0)
        y = scored["official_outcome"].clip(0.0, 1.0)
        out["brier"] = round(float(((p - y) ** 2).mean()), 4)
        out["actual_rate"] = out.pop("actual_mean")
        out["predicted_rate"] = out.pop("predicted_mean_avg")
    return out


def error_slices(
    frame: pd.DataFrame,
    usage: pd.Series,
    bins: tuple[tuple[str, float, float], ...] = ATTEMPT_BINS,
) -> dict[str, object]:
    """MAE on PLAYED/OK rows split by a usage column (e.g. pass attempts)."""
    scored = frame.loc[frame["baseline_status"] == "OK"].copy()
    if scored.empty:
        return {}
    scored = scored.copy()
    scored["_usage"] = pd.to_numeric(usage.reindex(scored.index), errors="coerce")
    out: dict[str, object] = {}
    err = (scored["predicted_mean"] - scored["official_outcome"]).abs()
    for name, lo, hi in bins:
        mask = scored["_usage"].ge(lo) & scored["_usage"].lt(hi)
        hit = err.loc[mask]
        out[name] = {
            "n": int(mask.sum()),
            "mae": None if hit.empty else round(float(hit.mean()), 4),
        }
    return out


def attach_attempts(passing: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    work = passing.copy()
    if "attempts" in work.columns and pd.to_numeric(work["attempts"], errors="coerce").notna().any():
        work["attempts"] = pd.to_numeric(work["attempts"], errors="coerce")
        return work
    att = outcomes.loc[
        outcomes["prop_family"] == "attempts",
        ["game_id", "player_id", "official_outcome"],
    ].rename(columns={"official_outcome": "attempts"})
    return work.merge(att, on=["game_id", "player_id"], how="left")


def volume_ypa_passing(
    played: pd.DataFrame,
    shrink_k: int = SHRINK_K,
    prior_games: int = PASS_VOLUME_PRIOR_GAMES,
) -> pd.DataFrame:
    """Guess yards as predicted attempts × predicted YPA.

    YPA history uses only prior games with attempts >= 15. 15+ is also the
    primary scoring slice; it is not known before kickoff.
    D-052: low prior attempts shrink toward backup prior, not full-game league.
    D-055: default window is PASS_VOLUME_PRIOR_GAMES (10), not 5.
    """
    work = played.loc[played["participation_flag"] == "PLAYED"].copy()
    if "attempts" not in work.columns:
        raise ValueError("passing rows missing attempts")
    work["attempts"] = pd.to_numeric(work["attempts"], errors="coerce")
    work["official_outcome"] = pd.to_numeric(work["official_outcome"], errors="coerce")
    work = work.loc[work["attempts"].notna() & work["official_outcome"].notna()].copy()
    if work.empty:
        raise ValueError("no passing rows with attempts")
    work["ypa"] = work["official_outcome"] / work["attempts"].where(work["attempts"] > 0)
    work["full_game"] = work["attempts"] >= FULL_GAME_ATTEMPTS

    att_src = work.copy()
    att_src["official_outcome"] = work["attempts"]
    att_pred = chronological_baseline(
        att_src, shrink_k=shrink_k, prior_games=prior_games, prop_family="attempts"
    )
    att_keep = att_pred.rename(
        columns={
            "predicted_mean": "predicted_attempts",
            "prior_5_mean": "prior_5_attempts",
            "baseline_status": "attempts_status",
            "league_mean_prior": "league_attempts_prior",
        }
    )[
        [
            "game_id",
            "player_id",
            "predicted_attempts",
            "prior_5_attempts",
            "prior_n",
            "attempts_status",
            "league_attempts_prior",
        ]
    ]

    # Chronological by kickoff so league YPA cannot see later games.
    work = work.sort_values(["kickoff_utc", "game_id", "player_id"]).reset_index(drop=True)
    pred_ypa: list[float] = []
    league_ypa: list[float] = []
    prior_full_n: list[int] = []
    hist: dict[str, list[float]] = {}
    running_sum = 0.0
    running_n = 0
    last_kickoff = None
    pending_sum = 0.0
    pending_n = 0
    for row in work.itertuples(index=False):
        kickoff = str(row.kickoff_utc)
        if last_kickoff is not None and kickoff != last_kickoff:
            running_sum += pending_sum
            running_n += pending_n
            pending_sum = 0.0
            pending_n = 0
        player = str(row.player_id)
        prior = hist.get(player, [])
        prior_full_n.append(len(prior))
        if prior:
            window = prior[-prior_games:]
            pred_ypa.append(sum(window) / len(window))
        else:
            pred_ypa.append(float("nan"))
        if running_n == 0:
            league_ypa.append(float("nan"))
        else:
            league_ypa.append(running_sum / running_n)
        ypa_value = row.ypa
        if bool(row.full_game) and pd.notna(ypa_value):
            hist.setdefault(player, []).append(float(ypa_value))
            pending_sum += float(ypa_value)
            pending_n += 1
        last_kickoff = kickoff

    work["prior_full_n"] = prior_full_n
    work["prior_5_ypa"] = pred_ypa
    work["league_ypa_prior"] = league_ypa
    n = work["prior_full_n"].astype(float)
    # Weight by window sample, not career full-game count (D-054 / D-055).
    window_n = n.clip(upper=float(prior_games))
    weight = window_n / (window_n + float(shrink_k))
    shrunk = weight * work["prior_5_ypa"] + (1.0 - weight) * work["league_ypa_prior"]
    work["predicted_ypa"] = shrunk
    work.loc[n == 0, "predicted_ypa"] = work["league_ypa_prior"]

    merged = work.merge(att_keep, on=["game_id", "player_id"], how="left")
    # chronological_baseline(attempts) already applied backup shrink; keep explicit stamp.
    merged["predicted_attempts"] = apply_backup_attempts_shrink(
        merged["predicted_attempts"],
        merged["prior_5_attempts"],
        merged["prior_n"],
        shrink_k=shrink_k,
    )
    merged["predicted_mean"] = merged["predicted_attempts"] * merged["predicted_ypa"]
    merged["prop_family"] = "passing_yards"
    merged["method"] = "attempts_x_ypa_pass_volume_window_d055"
    merged["market_line"] = pd.NA
    merged["predicted_p_over"] = pd.NA
    merged["baseline_status"] = "OK"
    merged.loc[merged["predicted_mean"].isna(), "baseline_status"] = "INSUFFICIENT_HISTORY"
    return merged
