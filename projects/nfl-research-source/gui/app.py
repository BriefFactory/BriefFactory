"""Lane 06 NFL player-props research GUI — read-only Streamlit desk."""

from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import sys
from pathlib import Path

import pandas as pd
import streamlit as st

GUI_DIR = Path(__file__).resolve().parent
LANE_ROOT = GUI_DIR.parent
sys.path.insert(0, str(GUI_DIR))

from desk_loader import (  # noqa: E402
    filter_paper_bets,
    holdout_family_rows,
    load_betting_readiness,
    load_forecast_report,
    load_kalshi_report,
    load_named_watch,
    load_ourlads_report,
    load_paper_bets,
    load_paper_bets_summary,
    load_paper_catalog,
    load_paper_desk,
    load_paper_desk_summary,
    load_paper_freeze_summary,
    load_paper_ledger,
    load_paper_ledger_summary,
    load_polymarket_report,
    load_qb_watch_table,
    load_week1_readiness,
    missing_core_artifacts,
    missing_paper_desk_artifacts,
)

st.set_page_config(page_title="NFL Props Research Desk", layout="wide", initial_sidebar_state="expanded")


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


def _bool_mark(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "—"
    return "yes" if bool(val) else "no"


def _render_paper_desk() -> None:
    with st.sidebar:
        st.header("Paper desk")
        st.markdown(
            """
**D-028 / D-047** paper diagnostics. Model vs Kalshi/Polymarket mid.

Season mean = projection stack (D-043). Game mean = forward chrono Week projection.  
Listed / 53-man is **not** starter truth. **No live orders.**
"""
        )
        family = st.selectbox(
            "Family",
            [
                "All",
                "passing_yards",
                "rushing_yards",
                "receiving_yards",
                "receptions",
                "passing_tds",
                "rushing_tds",
                "receiving_tds",
                "field_goals",
                "completions",
                "attempts",
            ],
            index=0,
            key="desk_family",
        )
        scope = st.selectbox("Scope", ["All", "game", "season"], index=0, key="desk_scope")
        only_plays = st.checkbox("Only paper plays (BUY_YES / BUY_NO)", value=False, key="desk_plays")

    missing = missing_paper_desk_artifacts(LANE_ROOT)
    if missing:
        st.warning("Paper desk not built yet.")
        st.code("python scripts/build_paper_prop_desk.py")
        st.code("\n".join(missing))
        return

    summary = load_paper_desk_summary(LANE_ROOT)
    frame = load_paper_desk(LANE_ROOT, family=family, scope=scope)
    if only_plays and not frame.empty:
        frame = frame.loc[frame["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Desk rows", summary.get("n_desk_rows", len(frame)))
    c2.metric("Season fills", summary.get("n_season_fills", summary.get("n_paper_fills", "—")))
    c3.metric("Game fills", summary.get("n_game_fills", 0))
    c4.metric("Edge threshold", _pct(summary.get("paper_edge_threshold"), 0))
    c5.metric("Live order", _bool_mark(summary.get("live_order", False)))

    if frame.empty:
        st.info("No rows for this filter.")
        return

    pretty = pd.DataFrame(
        {
            "Player": frame.get("player_name"),
            "Family": frame.get("prop_family"),
            "Scope": frame.get("market_scope"),
            "Line": frame.get("market_line").map(lambda x: _num(x, 1)),
            "Model μ": frame.get("model_mean").map(lambda x: _num(x, 1)),
            "Basis": frame.get("prediction_basis"),
            "Model p": frame.get("model_p_yes").map(lambda x: _pct(x, 1)),
            "Market p": frame.get("paper_market_p_yes").map(lambda x: _pct(x, 1)),
            "Edge": frame.get("paper_edge_yes").map(lambda x: _pct(x, 1)),
            "Play": frame.get("paper_side"),
            "Venue": frame.get("paper_venue"),
        }
    )
    st.dataframe(pretty, width="stretch", hide_index=True, height=560)

    with st.expander("Policy"):
        st.markdown(
            """
- D-028 / D-047: paper edge/EV only — not live betting.  
- D-003: prices are **not** training features.  
- Game fills: roster / inactive / kickoff / freshness / ladder / portfolio (D-047).  
- Listed depth / 53-man is not starter truth.  
- Prefer Kalshi when both venues match the same line.
"""
        )


def _render_bets_to_place() -> None:
    missing = missing_paper_desk_artifacts(LANE_ROOT)
    if missing:
        with st.sidebar:
            st.header("Bets to place")
        st.warning("Run `scripts/build_paper_prop_desk.py` first.")
        return

    raw = load_paper_bets(LANE_ROOT)
    if raw.empty:
        with st.sidebar:
            st.header("Bets to place")
        st.info("No paper fills above the edge threshold.")
        return

    positions = ["All"] + sorted(
        {str(p) for p in raw.get("position", pd.Series(dtype=str)).dropna().unique()}
    )
    scopes = ["All", "season", "game"]
    teams = ["All"] + sorted(
        {
            str(t).upper()
            for t in raw.get("team", pd.Series(dtype=str)).dropna().unique()
            if str(t).strip() and str(t).lower() != "nan"
        }
    )
    # Prefer game kickoffs first, then season window labels.
    schedule_vals = list(raw.get("scheduled_game", pd.Series(dtype=str)).dropna().unique())
    game_labels = sorted(v for v in schedule_vals if not str(v).startswith("Season"))
    season_labels = sorted(v for v in schedule_vals if str(v).startswith("Season"))
    other_labels = sorted(
        v for v in schedule_vals if v not in game_labels and v not in season_labels
    )
    schedules = ["All"] + game_labels + season_labels + other_labels

    ready = load_betting_readiness(LANE_ROOT)
    scoped_families = list(ready.get("paper_scoped_families") or [])

    with st.sidebar:
        st.header("Bets to place")
        st.markdown(
            "Simulated paper fills (|edge| ≥ 0.08). Each row has a **Why this bet** note. "
            "**No orders sent.**"
        )
        scoped_only = st.checkbox(
            "Paper-scoped families only (D-030)",
            value=bool(scoped_families),
            key="bets_scoped_only",
            help="Families that passed MAE gates + promotion assess",
        )
        position = st.selectbox("Position", positions, index=0, key="bets_position")
        scope = st.selectbox(
            "Seasons / games",
            scopes,
            index=0,
            key="bets_scope",
            help="season = season-long props; game = single-game props",
        )
        team = st.selectbox("Team", teams, index=0, key="bets_team")
        scheduled = st.selectbox(
            "Scheduled games",
            schedules,
            index=0,
            key="bets_schedule",
            help="Kickoff window for game props, or season settlement window",
        )

    summary = load_paper_bets_summary(LANE_ROOT)
    frame = filter_paper_bets(
        raw,
        position=position,
        scope=scope,
        team=team,
        scheduled_game=scheduled,
    )
    if scoped_only and scoped_families and not frame.empty and "prop_family" in frame.columns:
        frame = frame.loc[frame["prop_family"].astype(str).isin(scoped_families)].copy()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Shown", len(frame))
    c2.metric("All fills", summary.get("n_paper_fills", summary.get("n_rows", len(raw))))
    c3.metric("Stake each", f"${summary.get('stake_usd', 1.0):.2f}")
    c4.metric("Status", "OPEN (paper)")

    if frame.empty:
        st.warning("No paper fills match these filters.")
        return

    pretty = pd.DataFrame(
        {
            "Player": frame.get("player_name"),
            "Team": frame.get("team").fillna("—") if "team" in frame.columns else "—",
            "Pos": frame.get("position") if "position" in frame.columns else "—",
            "Family": frame.get("prop_family"),
            "Scope": frame.get("market_scope"),
            "Scheduled": frame.get("scheduled_game") if "scheduled_game" in frame.columns else "—",
            "Line": frame.get("market_line").map(lambda x: _num(x, 1)),
            "Model μ": frame.get("model_mean").map(lambda x: _num(x, 1)),
            "Side": frame.get("paper_side"),
            "Edge": frame.get("paper_edge_yes").map(lambda x: _pct(x, 1)),
            "$EV": frame.get("paper_dollar_ev").map(lambda x: _num(x, 3))
            if "paper_dollar_ev" in frame.columns
            else "—",
            "Trust": frame.get("trust_score") if "trust_score" in frame.columns else "—",
            "Prior": frame.get("prior_season_total").map(lambda x: _num(x, 0))
            if "prior_season_total" in frame.columns
            else "—",
            "Age": frame.get("player_age").map(lambda x: _num(x, 1))
            if "player_age" in frame.columns
            else "—",
            "Tgt%": frame.get("target_share").map(lambda x: _pct(x, 0))
            if "target_share" in frame.columns
            else "—",
            "Entry": frame.get("paper_entry_price").map(lambda x: _pct(x, 1)),
            "Model p": frame.get("model_p_yes").map(lambda x: _pct(x, 1)),
            "Market p": frame.get("paper_market_p_yes").map(lambda x: _pct(x, 1)),
            "Why this bet": frame.get("why_bet")
            if "why_bet" in frame.columns
            else "Rebuild desk for why_bet",
            "Opp": frame.get("opp_flags") if "opp_flags" in frame.columns else "—",
            "Basis": frame.get("prediction_basis"),
            "Venue": frame.get("paper_venue"),
            "Ticker": frame.get("market_ticker") if "market_ticker" in frame.columns else "—",
            "Question": frame.get("question") if "question" in frame.columns else "—",
        }
    )
    st.caption(
        "Why this bet includes an Audit line (prior total / career / age / share). "
        "Match Venue + Ticker/Question on the exchange — Kalshi (US) primary; "
        "Polymarket US only when captured (D-051; not polymarket.com). "
        "Trust = research 0–100 (not ROI). $EV = P(win)−entry. Paper only. No live orders."
    )
    st.dataframe(pretty, width="stretch", hide_index=True, height=560)


def _render_paper_tracker() -> None:
    with st.sidebar:
        st.header("Paper tracker")
        st.markdown("Open paper prop fills awaiting official box settlement.")
        status = st.selectbox("Status", ["All", "OPEN"], index=1, key="ledger_status")

    missing = missing_paper_desk_artifacts(LANE_ROOT)
    if missing:
        st.warning("Run `scripts/build_paper_prop_desk.py` first.")
        return

    summary = load_paper_ledger_summary(LANE_ROOT)
    frame = load_paper_ledger(LANE_ROOT, status=status)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ledger rows", summary.get("n_rows", len(frame)))
    open_n = int((frame["status"] == "OPEN").sum()) if not frame.empty and "status" in frame.columns else 0
    c2.metric("Open", open_n)
    c3.metric("Stake each", f"${summary.get('stake_usd', 1.0):.2f}")
    c4.metric("Graded PnL", "—")

    if frame.empty:
        st.info("No ledger rows.")
        return

    from gui_desktop.formatters import fmt_actual, result_mark

    pretty = pd.DataFrame(
        {
            "Player": frame.get("player_name"),
            "Family": frame.get("prop_family"),
            "Scope": frame.get("market_scope"),
            "Line": frame.get("market_line").map(lambda x: _num(x, 1)),
            "Our guess": frame.get("model_mean").map(lambda x: _num(x, 1))
            if "model_mean" in frame.columns
            else "—",
            "Actual": [
                fmt_actual(a, f)
                for a, f in zip(
                    (
                        frame["actual_outcome"]
                        if "actual_outcome" in frame.columns
                        else pd.Series([None] * len(frame))
                    ).tolist(),
                    frame.get("prop_family", pd.Series([""] * len(frame))).tolist(),
                )
            ],
            "Side": frame.get("paper_side"),
            "Result": [
                result_mark(s, y, p, st)
                for s, y, p, st in zip(
                    frame.get("paper_side", pd.Series([None] * len(frame))).tolist(),
                    (
                        frame["yes_won"]
                        if "yes_won" in frame.columns
                        else pd.Series([None] * len(frame))
                    ).tolist(),
                    (
                        frame["pnl_usd"]
                        if "pnl_usd" in frame.columns
                        else pd.Series([None] * len(frame))
                    ).tolist(),
                    frame.get("status", pd.Series([""] * len(frame))).tolist(),
                )
            ],
            "Entry": frame.get("paper_entry_price").map(lambda x: _pct(x, 1)),
            "Edge": frame.get("paper_edge_yes").map(lambda x: _pct(x, 1)),
            "Why this bet": frame.get("why_bet") if "why_bet" in frame.columns else "—",
            "Status": frame.get("status"),
            "PnL": frame.get("pnl_usd").map(lambda x: _num(x, 2)),
            "Kickoff": frame.get("kickoff_utc").fillna("—") if "kickoff_utc" in frame.columns else "—",
        }
    )
    st.dataframe(pretty, width="stretch", hide_index=True, height=560)


def _render_qb_watch() -> None:
    with st.sidebar:
        st.header("QB watch")
        st.markdown(
            """
Listed **OurLads QB1 / QB2** with the last 2025 passing-yards guess for that named player.

Listed is **not** will-start. Not a card. Not ROI.
"""
        )
        only_disagree = st.checkbox("Only nflverse QB1 disagreements", value=False)
        team_q = st.text_input("Search team / player", placeholder="e.g. BUF or Allen", key="qb_q")

    frame = load_qb_watch_table(LANE_ROOT)
    ourlads = load_ourlads_report(LANE_ROOT)
    if frame.empty:
        st.info("No QB watch sheet. Run `python scripts/build_ourlads_depth_snapshot.py`.")
        return

    if only_disagree:
        disagree_teams = set(
            frame.loc[
                (frame["slot"] == "QB1") & (frame["nflverse_listed_qb1_agrees"] == False)  # noqa: E712
            ]["team"].astype(str)
        )
        frame = frame.loc[frame["team"].astype(str).isin(disagree_teams)].copy()

    q = team_q.strip().lower()
    if q:
        frame = frame.loc[
            frame["team"].astype(str).str.lower().str.contains(q, regex=False)
            | frame["player_name"].astype(str).str.lower().str.contains(q, regex=False)
        ].copy()

    c1, c2, c3, c4 = st.columns(4)
    qb1 = frame.loc[frame["slot"] == "QB1"]
    c1.metric("QB1 rows shown", len(qb1))
    c2.metric("Joined QB1", int((qb1["identity_status"] == "JOINED").sum()) if not qb1.empty else 0)
    c3.metric("OurLads rows", ourlads.get("rows", "—"))
    c4.metric("vs nflverse QB1 fights", len(ourlads.get("vs_nflverse_rank1_disagreements") or []) if ourlads else "—")

    st.subheader("Listed QB1 / QB2")
    pretty = pd.DataFrame(
        {
            "Team": frame["team"],
            "Slot": frame["slot"],
            "Player": frame["player_name"],
            "gsis_id": frame["player_id"],
            "Identity": frame["identity_status"],
            "Last guess (yds)": frame["predicted_mean"].map(lambda x: _num(x, 1)),
            "Last actual (yds)": frame["last_official_outcome"].map(lambda x: _num(x, 0)),
            "Last kickoff": frame["last_forecast_kickoff_utc"].fillna("—"),
            "nflverse agrees (QB1)": frame["nflverse_listed_qb1_agrees"].map(_bool_mark),
            "Starter truth": "no",
        }
    )
    st.dataframe(pretty, width="stretch", hide_index=True, height=560)


def _render_named_watch() -> None:
    with st.sidebar:
        st.header("Named watch list")
        st.markdown("OurLads **rank-1** skill / kicker names. Listed only.")
        positions = st.multiselect(
            "Positions",
            ["QB", "RB", "WR", "TE", "K"],
            default=["QB", "RB", "WR", "TE", "K"],
        )
        team_q = st.text_input("Search", placeholder="team or player", key="watch_q")

    frame = load_named_watch(LANE_ROOT, positions=positions, team_q=team_q)
    if frame.empty:
        st.info("No named watch list parquet. Run the OurLads snapshot builder.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(frame))
    c2.metric("Joined", int((frame.get("identity_status") == "JOINED").sum()) if "identity_status" in frame.columns else 0)
    c3.metric("Starter truth", "false")

    pretty = pd.DataFrame(
        {
            "Team": frame["team"],
            "Pos": frame["pos_abb"],
            "Slot": frame.get("pos_slot", frame["pos_abb"]),
            "Player": frame["player_name"],
            "gsis_id": frame["player_id"],
            "Identity": frame.get("identity_status", "—"),
            "Family": frame.get("prop_family", "—"),
            "Last guess": frame.get("predicted_mean", pd.Series([None] * len(frame))).map(lambda x: _num(x, 1)),
            "Last actual": frame.get("last_official_outcome", pd.Series([None] * len(frame))).map(
                lambda x: _num(x, 0)
            ),
        }
    )
    st.dataframe(pretty.sort_values(["Team", "Pos"]), width="stretch", hide_index=True, height=560)


def _render_forecasts() -> None:
    with st.sidebar:
        st.header("Forecast holdout")
        st.markdown("2025 research MAE / Brier. Not ROI. Not a card.")

    report = load_forecast_report(LANE_ROOT)
    if not report:
        st.info("Missing `reports/box-score-forecasts-latest.json`.")
        return

    st.subheader("Box-score forecast holdout (2025)")
    st.caption(
        f"Passing method: `{report.get('passing_yards_method', '—')}`. "
        f"Inactives as void: `{report.get('inactives_used_as_pregame_void', False)}`. "
        "Prices not used as features."
    )

    rows = holdout_family_rows(report)
    if rows.empty:
        st.warning("No family metrics in the report.")
        return

    c1, c2, c3 = st.columns(3)
    pass_row = rows.loc[rows["family"] == "passing_yards"]
    if not pass_row.empty:
        c1.metric("Passing MAE (overall)", _num(pass_row.iloc[0]["mae"], 1))
        c2.metric("Passing MAE (15+ att)", _num(pass_row.iloc[0].get("mae_att_15_plus"), 1))
        c3.metric("Passing n (15+)", pass_row.iloc[0].get("n_att_15_plus") or "—")

    pretty = pd.DataFrame(
        {
            "Family": rows["plain_name"],
            "n": rows["n"],
            "MAE": rows["mae"].map(lambda x: _num(x, 2)),
            "Brier": rows["brier"].map(lambda x: _num(x, 3)),
            "MAE att≥15": rows.get("mae_att_15_plus", pd.Series([None] * len(rows))).map(
                lambda x: _num(x, 1)
            ),
        }
    )
    st.dataframe(pretty, width="stretch", hide_index=True, height=420)


def _render_paper_markets() -> None:
    with st.sidebar:
        st.header("Paper markets")
        st.markdown(
            """
Public **Kalshi** + **Polymarket** catalogs.

Lines/prices are taxonomy / paper only.  
**Not** training features. **No** orders.
"""
        )
        source = st.radio("Source", ["Kalshi", "Polymarket"], index=0)
        family = st.selectbox(
            "Family",
            [
                "All",
                "passing_yards",
                "rushing_yards",
                "receiving_yards",
                "receptions",
                "passing_tds",
                "rushing_tds",
                "receiving_tds",
                "anytime_td",
                "attempts",
                "completions",
                "field_goals",
            ],
            index=0,
            key="mkt_family",
        )
        scope = st.selectbox("Scope", ["All", "game", "season"], index=0, key="mkt_scope")
        joined_only = st.checkbox("Joined identity only", value=True)
        query = st.text_input("Search name / question", placeholder="e.g. Mahomes", key="mkt_q")

    src_key = "kalshi" if source == "Kalshi" else "polymarket"
    frame = load_paper_catalog(
        src_key,
        LANE_ROOT,
        family=family,
        scope=scope,
        query=query,
        joined_only=joined_only,
    )
    meta = load_kalshi_report(LANE_ROOT) if src_key == "kalshi" else load_polymarket_report(LANE_ROOT)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows shown", len(frame))
    c2.metric("Catalog parsed", meta.get("parsed_player_prop_rows", "—"))
    joined = (meta.get("identity_status") or {}).get("JOINED", "—")
    c3.metric("Joined (report)", joined)
    c4.metric("Training feature", "false")

    if frame.empty:
        st.warning("No rows for this filter. Recapture the catalog if needed.")
        return

    cols = {
        "Player": frame.get("display_name_raw"),
        "Family": frame.get("prop_family"),
        "Scope": frame.get("market_scope", "—"),
        "Line": frame.get("market_line"),
        "Question": frame.get("question"),
        "Identity": frame.get("identity_status"),
        "gsis_id": frame.get("player_id"),
        "Status": frame.get("status", frame.get("closed", "—")),
    }
    if "yes_bid" in frame.columns:
        cols["Yes bid"] = frame["yes_bid"]
    if "yes_price" in frame.columns:
        cols["Yes"] = frame["yes_price"]
    if "over_price" in frame.columns:
        cols["Over"] = frame["over_price"]
    pretty = pd.DataFrame(cols)
    if "Line" in pretty.columns:
        pretty["Line"] = pretty["Line"].map(lambda x: _num(x, 1))
    st.dataframe(pretty, width="stretch", hide_index=True, height=560)


missing = missing_core_artifacts(LANE_ROOT)
week1 = load_week1_readiness(LANE_ROOT)
ready = load_betting_readiness(LANE_ROOT)
freeze = load_paper_freeze_summary(LANE_ROOT)

st.title("NFL player props — research desk")
st.caption(
    "Lane 06 local GUI. Listed depth is not starter truth. "
    "US venues only (Kalshi + Polymarket US). "
    "Season Stage C (D-031) + game Stage C gates (D-047); "
    "live_orders_armed=false (no order client in-repo)."
)
status = (ready or week1 or {}).get("honest_status") or "SHADOW_ONLY"
payload = ready or week1 or {}
scoped = payload.get("season_betting_families") or payload.get("paper_scoped_families") or []
game_fams = payload.get("game_betting_families") or []
st.caption(
    f"Status: `{status}` · "
    f"season_betting_ready=`{payload.get('season_betting_ready')}` · "
    f"game_betting_ready=`{payload.get('game_betting_ready')}` · "
    f"live_orders_armed=`{payload.get('live_orders_armed')}` · "
    f"season families=`{', '.join(scoped) if scoped else 'none'}` · "
    f"game families=`{', '.join(game_fams) if game_fams else 'none'}`"
)
if freeze:
    st.caption(f"Opening freeze as_of=`{freeze.get('freeze_as_of_utc')}` · bets=`{freeze.get('n_bets')}`")

freshness = payload.get("desk_freshness") or {}
fresh_level = str(freshness.get("level") or "")
fresh_banner = freshness.get("banner")
if fresh_level == "fail" and fresh_banner:
    st.error(fresh_banner)
elif fresh_level in {"warn", "missing"} and fresh_banner:
    st.warning(fresh_banner)
elif freshness.get("age_hours") is not None:
    st.caption(
        f"Desk freshness: `{fresh_level or 'ok'}` · age_hours=`{freshness.get('age_hours')}` · "
        f"oldest=`{freshness.get('oldest_as_of_utc')}`"
    )

if missing:
    st.error("Missing core artifacts. Rebuild the watch list / forecasts first.")
    st.code("\n".join(missing))
    st.stop()

view_mode = st.radio(
    "Go to section",
    [
        "Paper desk",
        "Bets to place",
        "Paper tracker",
        "QB watch",
        "Named watch list",
        "Forecast holdout",
        "Paper markets",
    ],
    horizontal=True,
    index=0,
)

if view_mode == "Paper desk":
    _render_paper_desk()
elif view_mode == "Bets to place":
    _render_bets_to_place()
elif view_mode == "Paper tracker":
    _render_paper_tracker()
elif view_mode == "QB watch":
    _render_qb_watch()
elif view_mode == "Named watch list":
    _render_named_watch()
elif view_mode == "Forecast holdout":
    _render_forecasts()
else:
    _render_paper_markets()

st.caption("Launch: ops/run_research_gui.ps1 → http://localhost:8506")
