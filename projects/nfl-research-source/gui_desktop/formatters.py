"""Display helpers for the native NFL props desk (Lane 07-style plain English)."""

from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

EASTERN = ZoneInfo("America/New_York")

FAMILY_LABEL = {
    "passing_yards": "Passing yards",
    "rushing_yards": "Rushing yards",
    "receiving_yards": "Receiving yards",
    "receptions": "Receptions",
    "passing_tds": "Passing TDs",
    "rushing_tds": "Rushing TDs",
    "receiving_tds": "Receiving TDs",
    "field_goals": "Field goals",
    "completions": "Completions",
    "attempts": "Pass attempts",
    "fantasy_points_ppr": "Fantasy points (PPR)",
    "rushing_attempts": "Rushing attempts",
    "scrimmage_yards": "Scrimmage yards",
    "interceptions": "Interceptions",
    "anytime_td": "Anytime TD",
    "first_td": "First TD scorer",
    "team_first_td": "Team first TD",
    "longest_reception": "Longest reception",
    "longest_rush": "Longest rush",
    "most_receiving_yards": "Most receiving yards",
    "most_rushing_yards": "Most rushing yards",
    "most_passing_yards": "Most passing yards",
}

FAMILY_UNIT = {
    "passing_yards": "yds",
    "rushing_yards": "yds",
    "receiving_yards": "yds",
    "receptions": "rec",
    "passing_tds": "TDs",
    "rushing_tds": "TDs",
    "receiving_tds": "TDs",
    "field_goals": "FGs",
    "completions": "comp",
    "attempts": "att",
    "fantasy_points_ppr": "pts",
    "rushing_attempts": "att",
    "scrimmage_yards": "yds",
    "interceptions": "INT",
    "anytime_td": "",
    "first_td": "",
    "team_first_td": "",
    "longest_reception": "yds",
    "longest_rush": "yds",
}

# Game binaries: model_mean is P(event) in [0, 1], not a count/yards total.
BINARY_PROB_FAMILIES = frozenset({"anytime_td", "first_td", "team_first_td"})


def _num(val: object, digits: int = 1) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _pct(val: object, digits: int = 1) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        return f"{100.0 * float(val):.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def kick_local(kickoff_utc: object) -> str:
    if kickoff_utc is None or (isinstance(kickoff_utc, float) and pd.isna(kickoff_utc)):
        return "—"
    try:
        moment = pd.Timestamp(kickoff_utc)
        if moment.tzinfo is None:
            moment = moment.tz_localize("UTC")
        else:
            moment = moment.tz_convert("UTC")
        return moment.tz_convert(EASTERN).strftime("%a %m/%d %I:%M %p ET")
    except (TypeError, ValueError):
        return "—"


def prop_label(family: object) -> str:
    key = str(family or "").strip()
    return FAMILY_LABEL.get(key, key.replace("_", " ").title() or "—")


def _unit(family: object) -> str:
    return FAMILY_UNIT.get(str(family or "").strip(), "")


def fmt_total(val: object, family: object, *, signed: bool = False) -> str:
    """Plain predicted / market total with unit (Lane 07 'Predicted yards' style)."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "—"
    unit = _unit(family)
    digits = 0 if unit in {"yds", "rec", "comp", "att", "TDs", "FGs"} and abs(num) >= 10 else 1
    if unit in {"TDs", "FGs", "rec", "comp", "att"} and abs(num) < 10:
        digits = 1
    if signed:
        body = f"{num:+.{digits}f}"
    else:
        body = f"{num:.{digits}f}"
    return f"{body} {unit}".strip() if unit else body


def fmt_guess(val: object, family: object) -> str:
    """Our model guess: percent for binary TD props, count/yards total otherwise."""
    if str(family or "").strip() in BINARY_PROB_FAMILIES:
        return _pct(val, 1)
    return fmt_total(val, family)


def fmt_actual(val: object, family: object) -> str:
    """Settled box-score actual for the prop family."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    fam = str(family or "").strip()
    if fam in BINARY_PROB_FAMILIES | {"anytime_td"}:
        try:
            return "Yes" if float(val) >= 1.0 else "No"
        except (TypeError, ValueError):
            return "—"
    return fmt_total(val, family)


def play_was_correct(side: object, yes_won: object, pnl_usd: object = None) -> bool | None:
    """Whether the paper play matched the settled Yes/No outcome."""
    side_s = str(side or "")
    if side_s not in {"BUY_YES", "BUY_NO"}:
        return None
    if yes_won is not None and not (isinstance(yes_won, float) and pd.isna(yes_won)):
        won_yes = bool(yes_won) if not isinstance(yes_won, str) else str(yes_won).strip().lower() in {
            "1",
            "true",
            "yes",
        }
        return won_yes if side_s == "BUY_YES" else (not won_yes)
    if pnl_usd is None or (isinstance(pnl_usd, float) and pd.isna(pnl_usd)):
        return None
    try:
        return float(pnl_usd) > 0.0
    except (TypeError, ValueError):
        return None


def result_mark(side: object, yes_won: object, pnl_usd: object = None, status: object = None) -> str:
    """Simple check / x for settled rows; dash if still open."""
    st = str(status or "").upper()
    if st == "VOID":
        return "—"
    if st and st not in {"SETTLED", ""}:
        # OPEN / other
        if st == "OPEN":
            return "—"
    hit = play_was_correct(side, yes_won, pnl_usd)
    if hit is None:
        return "—"
    return "✓" if hit else "✗"


def fmt_gap(val: object, family: object) -> str:
    """Model vs market-line gap. Binary means aren't comparable to ladder lines — hide."""
    if str(family or "").strip() in BINARY_PROB_FAMILIES:
        return "—"
    return fmt_total(val, family, signed=True)


def play_label(side: object, family: object = None) -> str:
    text = str(side or "")
    binary = str(family or "").strip() in BINARY_PROB_FAMILIES
    if text == "BUY_YES":
        return "Buy Yes" if binary else "Buy over"
    if text == "BUY_NO":
        return "Buy No" if binary else "Buy under"
    if text == "NO_TRADE_QB_DOWN":
        return "Skip: QB down"
    if text.startswith("NO_TRADE"):
        return "—"
    if text in {"NO_MODEL", "NO_MARKET"}:
        return "—"
    return "—"


def play_label_verbose(side: object, family: object = None) -> str:
    text = str(side or "")
    if text in {"BUY_YES", "BUY_NO"}:
        return play_label(text, family)
    if not text or text == "nan":
        return "—"
    return text.replace("NO_TRADE_", "Skip: ").replace("_", " ").title()


def dedupe_ladder_rows(frame: pd.DataFrame, *, mode: str = "One line per player") -> pd.DataFrame:
    """Kalshi ladders list many lines for the same player — collapse by default.

    mode:
      - All ladder lines: no change
      - One line per player: keep the market line closest to our guess
      - Plays only best: among BUY_* keep highest |edge| per player×prop×game
    """
    if frame.empty or mode == "All ladder lines":
        return frame
    out = frame.copy()
    keys = [
        c
        for c in ("player_id", "prop_family", "market_scope", "kickoff_utc", "matchup")
        if c in out.columns
    ]
    if not keys:
        keys = [c for c in ("player_name", "prop_family", "market_scope") if c in out.columns]
    if not keys:
        return out

    if mode == "Plays only best" and "paper_side" in out.columns:
        plays = out.loc[out["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
        if plays.empty:
            return plays
        plays["_score"] = plays["paper_edge_yes"].abs() if "paper_edge_yes" in plays.columns else 0.0
        plays = plays.sort_values("_score", ascending=False)
        return plays.groupby(keys, sort=False, dropna=False).head(1).drop(columns=["_score"], errors="ignore")

    # One line per player: closest line to model_mean
    if "market_line" in out.columns and "model_mean" in out.columns:
        out["_dist"] = (pd.to_numeric(out["market_line"], errors="coerce") - pd.to_numeric(out["model_mean"], errors="coerce")).abs()
    else:
        out["_dist"] = 0.0
    # Prefer a paper play when distances tie
    if "paper_side" in out.columns:
        out["_play_rank"] = out["paper_side"].isin(["BUY_YES", "BUY_NO"]).astype(int)
    else:
        out["_play_rank"] = 0
    out = out.sort_values(["_dist", "_play_rank"], ascending=[True, False], na_position="last")
    return out.groupby(keys, sort=False, dropna=False).head(1).drop(
        columns=["_dist", "_play_rank"], errors="ignore"
    )


def apply_horizon(frame: pd.DataFrame, horizon: str) -> tuple[pd.DataFrame, str]:
    """Filter by kickoff window. Returns (frame, note). Past games excluded (Lane 07 style)."""
    if frame.empty or horizon == "Everything":
        return frame, ""
    work = frame.copy()
    if "_kick_dt" not in work.columns:
        if "kickoff_utc" not in work.columns:
            return work, ""
        work["_kick_dt"] = pd.to_datetime(work["kickoff_utc"], utc=True, errors="coerce")
    now = pd.Timestamp.now(tz="UTC")
    lower = now - pd.Timedelta(hours=6)
    note = ""
    if horizon == "Tonight / soon":
        soon = work.loc[
            work["_kick_dt"].notna()
            & (work["_kick_dt"] >= lower)
            & (work["_kick_dt"] <= now + pd.Timedelta(hours=36))
        ].copy()
        if soon.empty:
            work = work.loc[
                work["_kick_dt"].notna()
                & (work["_kick_dt"] >= lower)
                & (work["_kick_dt"] <= now + pd.Timedelta(days=7))
            ].copy()
            note = "No kickoffs in the next 36 hours — showing the next 7 days."
        else:
            work = soon
    elif horizon == "Next 7 days":
        work = work.loc[
            work["_kick_dt"].notna()
            & (work["_kick_dt"] >= lower)
            & (work["_kick_dt"] <= now + pd.Timedelta(days=7))
        ].copy()
    return work, note


def apply_min_edge(frame: pd.DataFrame, min_edge_pp: float) -> pd.DataFrame:
    """min_edge_pp is in percentage points (8 = 8pp = 0.08)."""
    if frame.empty or min_edge_pp <= 0 or "paper_edge_yes" not in frame.columns:
        return frame
    thresh = float(min_edge_pp) / 100.0
    return frame.loc[frame["paper_edge_yes"].abs() >= thresh].copy()


def desk_pretty(frame: pd.DataFrame, *, compact: bool = True) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    family = frame["prop_family"] if "prop_family" in frame.columns else pd.Series([""] * len(frame))
    line = frame["market_line"] if "market_line" in frame.columns else pd.Series([None] * len(frame))
    mean = frame["model_mean"] if "model_mean" in frame.columns else pd.Series([None] * len(frame))
    gap = pd.to_numeric(mean, errors="coerce") - pd.to_numeric(line, errors="coerce")

    cols: dict[str, object] = {
        "When (ET)": frame["kickoff_utc"].map(kick_local) if "kickoff_utc" in frame.columns else "—",
        "Game": frame["matchup"] if "matchup" in frame.columns else "—",
        "Player": frame.get("player_name"),
        "Team": frame.get("team"),
        "Prop": family.map(prop_label),
        # Lane 07 style: market line beside predicted total
        "Market line": [fmt_total(v, f) for v, f in zip(line.tolist(), family.tolist())],
        "Our guess": [fmt_guess(v, f) for v, f in zip(mean.tolist(), family.tolist())],
        "Gap": [fmt_gap(v, f) for v, f in zip(gap.tolist(), family.tolist())],
        "Yes edge": frame["paper_edge_yes"].map(lambda x: _pct(x, 1)) if "paper_edge_yes" in frame.columns else "—",
        "Play": [
            play_label(s, f)
            for s, f in zip(
                (frame["paper_side"] if "paper_side" in frame.columns else pd.Series([""] * len(frame))).tolist(),
                family.tolist(),
            )
        ],
        "Trust": (
            frame["trust_score"].map(lambda x: _num(x, 0)) if "trust_score" in frame.columns else "—"
        ),
    }
    if not compact:
        cols["Model %"] = (
            frame["model_p_yes"].map(lambda x: _pct(x, 1)) if "model_p_yes" in frame.columns else "—"
        )
        cols["Market %"] = (
            frame["paper_market_p_yes"].map(lambda x: _pct(x, 1))
            if "paper_market_p_yes" in frame.columns
            else "—"
        )
        cols["Venue"] = frame.get("paper_venue")
        cols["Skip reason"] = [
            play_label_verbose(s, f)
            for s, f in zip(
                (frame["paper_side"] if "paper_side" in frame.columns else pd.Series([""] * len(frame))).tolist(),
                family.tolist(),
            )
        ]
        cols["Question"] = frame.get("question")
    return pd.DataFrame(cols)


def bets_pretty(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    family = frame["prop_family"] if "prop_family" in frame.columns else pd.Series([""] * len(frame))
    line = frame["market_line"] if "market_line" in frame.columns else pd.Series([None] * len(frame))
    mean = frame["model_mean"] if "model_mean" in frame.columns else pd.Series([None] * len(frame))
    gap = pd.to_numeric(mean, errors="coerce") - pd.to_numeric(line, errors="coerce")
    return pd.DataFrame(
        {
            "When (ET)": frame["kickoff_utc"].map(kick_local) if "kickoff_utc" in frame.columns else "—",
            "Game": frame.get("scheduled_game", frame.get("matchup")),
            "Player": frame.get("player_name"),
            "Team": frame.get("team"),
            "Prop": family.map(prop_label),
            "Market line": [fmt_total(v, f) for v, f in zip(line.tolist(), family.tolist())],
            "Our guess": [fmt_guess(v, f) for v, f in zip(mean.tolist(), family.tolist())],
            "Gap": [fmt_gap(v, f) for v, f in zip(gap.tolist(), family.tolist())],
            "Play": [
                play_label(s, f)
                for s, f in zip(
                    (frame["paper_side"] if "paper_side" in frame.columns else pd.Series([""] * len(frame))).tolist(),
                    family.tolist(),
                )
            ],
            "Yes edge": frame["paper_edge_yes"].map(lambda x: _pct(x, 1)) if "paper_edge_yes" in frame.columns else "—",
            "Trust": frame["trust_score"].map(lambda x: _num(x, 0)) if "trust_score" in frame.columns else "—",
            "Venue": frame.get("paper_venue"),
            "Why": frame.get("why_bet") if "why_bet" in frame.columns else frame.get("paper_why"),
        }
    )


def ledger_pretty(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    family = frame["prop_family"] if "prop_family" in frame.columns else pd.Series([""] * len(frame))
    line = frame["market_line"] if "market_line" in frame.columns else pd.Series([None] * len(frame))
    mean = frame["model_mean"] if "model_mean" in frame.columns else pd.Series([None] * len(frame))
    actual = (
        frame["actual_outcome"]
        if "actual_outcome" in frame.columns
        else pd.Series([None] * len(frame))
    )
    yes_won = frame["yes_won"] if "yes_won" in frame.columns else pd.Series([None] * len(frame))
    pnl = frame["pnl_usd"] if "pnl_usd" in frame.columns else pd.Series([None] * len(frame))
    status = frame["status"] if "status" in frame.columns else pd.Series([""] * len(frame))
    side = frame["paper_side"] if "paper_side" in frame.columns else pd.Series([""] * len(frame))
    cols = {
        "When (ET)": frame["kickoff_utc"].map(kick_local) if "kickoff_utc" in frame.columns else "—",
        "Status": frame.get("status"),
        "Player": frame.get("player_name"),
        "Team": frame.get("team"),
        "Prop": family.map(prop_label),
        "Market line": [fmt_total(v, f) for v, f in zip(line.tolist(), family.tolist())],
        "Our guess": [fmt_guess(v, f) for v, f in zip(mean.tolist(), family.tolist())],
        "Actual": [fmt_actual(v, f) for v, f in zip(actual.tolist(), family.tolist())],
        "Play": [play_label(s, f) for s, f in zip(side.tolist(), family.tolist())],
        "Result": [
            result_mark(s, y, p, st)
            for s, y, p, st in zip(side.tolist(), yes_won.tolist(), pnl.tolist(), status.tolist())
        ],
        "Edge": frame["paper_edge_yes"].map(lambda x: _pct(x, 1)) if "paper_edge_yes" in frame.columns else "—",
        "Stake": frame.get("stake_usd"),
        "PnL": frame.get("pnl_usd"),
        "Venue": frame.get("paper_venue"),
    }
    return pd.DataFrame(cols)


def row_why_text(row: dict | pd.Series) -> str:
    """Plain-English detail pane (uses lane explain_paper_bet when available)."""
    try:
        from paper_prop_diagnostics import explain_paper_bet  # type: ignore

        side = str(row.get("paper_side") or "")
        if side in {"BUY_YES", "BUY_NO"}:
            return explain_paper_bet(row)
    except Exception:
        pass
    player = row.get("player_name") or "Player"
    prop = prop_label(row.get("prop_family"))
    line = fmt_total(row.get("market_line"), row.get("prop_family"))
    guess = fmt_guess(row.get("model_mean"), row.get("prop_family"))
    play = play_label_verbose(row.get("paper_side"), row.get("prop_family"))
    game = row.get("matchup") or row.get("scheduled_game") or "—"
    when = kick_local(row.get("kickoff_utc"))
    return (
        f"{player} — {prop}\n"
        f"Game: {game}\n"
        f"When: {when}\n"
        f"Market line: {line}\n"
        f"Our guess: {guess}\n"
        f"Play: {play}\n"
        f"Listed depth / inactives are not starter truth. Paper only."
    )
