"""Full paper desk — filter / sort by game kickoff (Lane 07 QoL)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from gui_desktop.export_csv import export_csv
from gui_desktop.formatters import (
    FAMILY_LABEL,
    apply_horizon,
    apply_min_edge,
    dedupe_ladder_rows,
    desk_pretty,
    row_why_text,
)
from gui_desktop.paths import LANE_ROOT, ensure_gui_path
from gui_desktop.widgets.dataframe_table import DataFrameTable
from gui_desktop.widgets.filter_bar import (
    MetricStrip,
    callout,
    combo,
    filter_rail,
    ghost_button,
    labeled_field,
    min_edge_slider,
    search_box,
    section_header,
)

ensure_gui_path()
SCRIPTS = str(Path(LANE_ROOT) / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from desk_loader import (  # noqa: E402
    filter_paper_desk,
    load_paper_desk,
    load_paper_desk_summary,
    sort_paper_desk,
)


FAMILY_KEYS = [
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
    "fantasy_points_ppr",
    "rushing_attempts",
    "scrimmage_yards",
    "interceptions",
    "anytime_td",
    "first_td",
    "team_first_td",
    "longest_reception",
    "longest_rush",
]
FAMILY_DISPLAY = ["All"] + [FAMILY_LABEL.get(k, k) for k in FAMILY_KEYS if k != "All"]
DISPLAY_TO_KEY = {"All": "All", **{FAMILY_LABEL.get(k, k): k for k in FAMILY_KEYS if k != "All"}}


class DeskPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._raw = pd.DataFrame()
        self._view = pd.DataFrame()
        self._pretty = pd.DataFrame()

        self.horizon = combo(
            ["Tonight / soon", "Next 7 days", "Everything"],
            tip="Kickoff window. Tonight = next ~36 hours (falls back to 7 days).",
        )
        self.scope = combo(["game", "All", "season"], tip="Game props first for tonight’s slate.")
        self.family = combo(FAMILY_DISPLAY)
        self.game = combo(["All"], tip="Filter to one kickoff window.")
        self.matchup = combo(["All"], tip="Away @ home.")
        self.team = combo(["All"])
        self.ladder = combo(
            ["One line per player", "All ladder lines", "Plays only best"],
            tip="Kalshi lists many lines for the same player. Default keeps the line closest to our guess.",
        )
        self.sort = combo(
            ["Earliest kickoff", "Latest kickoff", "|Edge| high → low", "Player A→Z"],
            tip="Default = slate order by kickoff.",
        )
        self.search = search_box("Search player / team…")
        self.plays_only = QCheckBox("Paper plays only (Buy over / under)")
        self.plays_only.setChecked(True)
        self.extra_cols = QCheckBox("Extra columns (probs / ticker)")
        self.extra_cols.setChecked(False)
        self.edge_slider, self.edge_label = min_edge_slider()
        self.edge_slider.setToolTip("Hide rows whose |Yes edge| is below this many percentage points.")

        edge_row = QWidget()
        er = QHBoxLayout(edge_row)
        er.setContentsMargins(0, 0, 0, 0)
        er.addWidget(self.edge_slider, stretch=1)
        er.addWidget(self.edge_label)

        filter_body = QWidget()
        fb = QVBoxLayout(filter_body)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(12)
        fb.addWidget(labeled_field("When", self.horizon))
        fb.addWidget(labeled_field("Scope", self.scope))
        fb.addWidget(labeled_field("Prop", self.family))
        fb.addWidget(labeled_field("Kickoff / game", self.game))
        fb.addWidget(labeled_field("Matchup", self.matchup))
        fb.addWidget(labeled_field("Team", self.team))
        fb.addWidget(
            labeled_field(
                "Ladder lines",
                self.ladder,
                "Duplicates are ladder rungs (3+, 4+, 5+…), not separate players.",
            )
        )
        fb.addWidget(labeled_field("Sort", self.sort))
        fb.addWidget(labeled_field("Min Yes edge (pp)", edge_row))
        fb.addWidget(labeled_field("Search", self.search))
        fb.addWidget(self.plays_only)
        fb.addWidget(self.extra_cols)

        actions = QWidget()
        al = QVBoxLayout(actions)
        al.setContentsMargins(0, 0, 0, 0)
        self.export_btn = ghost_button("Export CSV")
        al.addWidget(self.export_btn)
        rail = filter_rail("Desk filters", filter_body, actions)

        self.metrics = MetricStrip()
        self.note = callout(
            "Market line = book total. Our guess = model predicted total. "
            "Gap = our guess - line. Ladder lines collapsed by default."
        )
        self.table = DataFrameTable()
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setPlaceholderText("Click a row for plain-English why / detail.")

        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(12)
        ml.addWidget(
            section_header(
                "Paper desk",
                "Our guess sits next to the market line. Paper only — no live orders.",
            )
        )
        ml.addWidget(self.metrics)
        ml.addWidget(self.note)

        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(section_header("Why / detail", "Suggested plays update with the filter."))
        bl.addWidget(self.detail)
        split.addWidget(bottom)
        split.setSizes([560, 220])
        ml.addWidget(split, stretch=1)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(16)
        root.addWidget(rail)
        root.addWidget(main, stretch=1)

        for w in (
            self.horizon,
            self.scope,
            self.family,
            self.game,
            self.matchup,
            self.team,
            self.ladder,
            self.sort,
        ):
            w.currentIndexChanged.connect(self.refresh)
        self.plays_only.toggled.connect(self.refresh)
        self.extra_cols.toggled.connect(self.refresh)
        self.edge_slider.valueChanged.connect(self.refresh)
        self.search.returnPressed.connect(self.refresh)
        self.search.textChanged.connect(lambda t: self.refresh() if not t.strip() else None)
        self.export_btn.clicked.connect(lambda: export_csv(self, self._pretty, "nfl-paper-desk.csv"))
        self.table.selectionModel().selectionChanged.connect(self._on_select)

    def _refill_combo(self, box, values: list[str], keep: str) -> None:
        box.blockSignals(True)
        box.clear()
        box.addItems(values)
        if keep in values:
            box.setCurrentText(keep)
        else:
            box.setCurrentIndex(0)
        box.blockSignals(False)

    def _ensure_kick(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        out = frame
        if "_kick_dt" not in out.columns:
            out = out.copy()
            if "kickoff_utc" in out.columns:
                out["_kick_dt"] = pd.to_datetime(out["kickoff_utc"], utc=True, errors="coerce")
            else:
                out["_kick_dt"] = pd.NaT
        return out

    def refresh(self) -> None:
        self._raw = self._ensure_kick(load_paper_desk(LANE_ROOT, enrich=True))
        summary = load_paper_desk_summary(LANE_ROOT)
        family_key = DISPLAY_TO_KEY.get(self.family.currentText(), "All")

        scoped, horizon_note = apply_horizon(self._raw, self.horizon.currentText())
        scoped = self._ensure_kick(scoped)
        if self.scope.currentText() != "All" and not scoped.empty:
            scoped = scoped.loc[
                scoped["market_scope"].astype(str).str.lower() == self.scope.currentText().lower()
            ]

        games = ["All"]
        if not scoped.empty and "scheduled_game" in scoped.columns:
            labels = [str(x) for x in scoped["scheduled_game"].dropna().unique()]
            game_labels = [v for v in labels if not v.startswith("Season")]
            season_labels = sorted(v for v in labels if v.startswith("Season"))
            order = (
                scoped.loc[scoped["scheduled_game"].isin(game_labels)]
                .groupby("scheduled_game")["_kick_dt"]
                .min()
                .sort_values()
            )
            game_labels = [str(x) for x in order.index.tolist()]
            games = ["All"] + game_labels + season_labels

        matchups = ["All"]
        if not scoped.empty and "matchup" in scoped.columns:
            # Prefer kickoff order for matchup list
            if "_kick_dt" in scoped.columns:
                m_order = (
                    scoped.loc[scoped["matchup"].notna()]
                    .groupby("matchup")["_kick_dt"]
                    .min()
                    .sort_values()
                )
                matchups = ["All"] + [
                    str(m)
                    for m in m_order.index.tolist()
                    if str(m) not in {"", "—", "Season", "nan"}
                ]
            else:
                matchups = ["All"] + sorted(
                    {
                        str(m)
                        for m in scoped["matchup"].dropna().unique()
                        if str(m) not in {"", "—", "Season", "nan"}
                    }
                )

        teams = ["All"]
        if not scoped.empty and "team" in scoped.columns:
            teams = ["All"] + sorted(
                {
                    str(t).upper()
                    for t in scoped["team"].dropna().unique()
                    if str(t).strip() and str(t).lower() != "nan"
                }
            )

        self._refill_combo(self.game, games, self.game.currentText())
        self._refill_combo(self.matchup, matchups, self.matchup.currentText())
        self._refill_combo(self.team, teams, self.team.currentText())

        filtered, _ = apply_horizon(self._raw, self.horizon.currentText())
        filtered = filter_paper_desk(
            filtered,
            family=family_key,
            scope=self.scope.currentText(),
            team=self.team.currentText(),
            scheduled_game=self.game.currentText(),
            matchup=self.matchup.currentText(),
            plays_only=self.plays_only.isChecked(),
            search=self.search.text(),
        )
        filtered = apply_min_edge(filtered, float(self.edge_slider.value()))
        before_dedupe = len(filtered)
        filtered = dedupe_ladder_rows(filtered, mode=self.ladder.currentText())
        filtered = sort_paper_desk(filtered, mode=self.sort.currentText())
        self._view = filtered.reset_index(drop=True)
        self._pretty = desk_pretty(self._view, compact=not self.extra_cols.isChecked())
        self.table.set_frame(self._pretty)

        plays_n = 0
        if not self._view.empty and "paper_side" in self._view.columns:
            plays_n = int(self._view["paper_side"].isin(["BUY_YES", "BUY_NO"]).sum())
        self.metrics.set_metrics(
            [
                ("Rows shown", str(len(self._view))),
                ("Before dedupe", str(before_dedupe)),
                ("Game fills", str(summary.get("n_game_fills", "—"))),
                ("Season fills", str(summary.get("n_season_fills", "—"))),
                ("Plays in view", str(plays_n)),
            ]
        )
        notes = [
            "Market line = book. Our guess = predicted prop total. Gap = our guess - line.",
            f"Ladder: {self.ladder.currentText()}.",
        ]
        if horizon_note:
            notes.append(horizon_note)
        if before_dedupe > len(self._view) and self.ladder.currentText() != "All ladder lines":
            notes.append(f"Hid {before_dedupe - len(self._view)} duplicate ladder rungs.")
        if self._view.empty:
            notes.append("Nothing matches — try When → Everything, or uncheck Paper plays only.")
        self.note.setText(" | ".join(notes))

        tips: list[str] = []
        if not self._view.empty and "paper_side" in self._view.columns:
            plays = self._view.loc[self._view["paper_side"].isin(["BUY_YES", "BUY_NO"])].copy()
            if not plays.empty and "paper_edge_yes" in plays.columns:
                plays = plays.assign(_abs=plays["paper_edge_yes"].abs()).sort_values(
                    "_abs", ascending=False
                )
                for _, row in plays.head(5).iterrows():
                    tips.append(row_why_text(row))
        if tips:
            self.detail.setPlainText("Suggested plays in this filter:\n\n" + "\n\n".join(tips))
        elif self._view.empty:
            self.detail.setPlainText("No rows in this filter.")
        else:
            self.detail.setPlainText("Click a row for detail. No Buy over/under plays in this filter.")

    def _on_select(self, *_args) -> None:
        indexes = self.table.selectionModel().selectedRows()
        if not indexes:
            return
        row_i = indexes[0].row()
        if row_i < 0 or row_i >= len(self._view):
            return
        self.detail.setPlainText(row_why_text(self._view.iloc[row_i]))
