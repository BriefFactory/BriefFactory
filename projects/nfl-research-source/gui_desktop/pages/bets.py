"""Bets to place — paper fills with kickoff filter (Lane 07 QoL)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import QHBoxLayout, QTextEdit, QVBoxLayout, QWidget

from gui_desktop.export_csv import export_csv
from gui_desktop.formatters import apply_horizon, bets_pretty, row_why_text
from gui_desktop.paths import LANE_ROOT, ensure_gui_path
from gui_desktop.widgets.dataframe_table import DataFrameTable
from gui_desktop.widgets.filter_bar import (
    MetricStrip,
    callout,
    combo,
    filter_rail,
    ghost_button,
    labeled_field,
    search_box,
    section_header,
)

ensure_gui_path()
SCRIPTS = str(Path(LANE_ROOT) / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from desk_loader import filter_paper_bets, load_paper_bets, load_paper_bets_summary  # noqa: E402


class BetsPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._raw = pd.DataFrame()
        self._view = pd.DataFrame()
        self._pretty = pd.DataFrame()

        self.horizon = combo(["Tonight / soon", "Next 7 days", "Everything"])
        self.scope = combo(["game", "All", "season"])
        self.position = combo(["All"])
        self.team = combo(["All"])
        self.game = combo(["All"], tip="Scheduled kickoff label.")
        self.search = search_box("Search player…")

        filter_body = QWidget()
        fb = QVBoxLayout(filter_body)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.setSpacing(12)
        fb.addWidget(labeled_field("When", self.horizon))
        fb.addWidget(labeled_field("Scope", self.scope))
        fb.addWidget(labeled_field("Position", self.position))
        fb.addWidget(labeled_field("Team", self.team))
        fb.addWidget(labeled_field("Scheduled game", self.game))
        fb.addWidget(labeled_field("Search", self.search))
        actions = QWidget()
        al = QVBoxLayout(actions)
        al.setContentsMargins(0, 0, 0, 0)
        self.export_btn = ghost_button("Export CSV")
        al.addWidget(self.export_btn)
        rail = filter_rail("Bets filters", filter_body, actions)

        self.metrics = MetricStrip()
        self.note = callout(
            "Governed paper fills only. Market line next to Our guess. Not live orders."
        )
        self.table = DataFrameTable()
        self.detail = QTextEdit()
        self.detail.setReadOnly(True)

        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(12)
        ml.addWidget(section_header("Bets to place", "Buy over / Buy under with predicted totals."))
        ml.addWidget(self.metrics)
        ml.addWidget(self.note)
        ml.addWidget(self.table, stretch=3)
        ml.addWidget(section_header("Why this bet", ""))
        ml.addWidget(self.detail, stretch=1)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(16)
        root.addWidget(rail)
        root.addWidget(main, stretch=1)

        for w in (self.horizon, self.scope, self.position, self.team, self.game):
            w.currentIndexChanged.connect(self.refresh)
        self.search.returnPressed.connect(self.refresh)
        self.search.textChanged.connect(lambda t: self.refresh() if not t.strip() else None)
        self.export_btn.clicked.connect(lambda: export_csv(self, self._pretty, "nfl-bets-to-place.csv"))
        self.table.selectionModel().selectionChanged.connect(self._on_select)

    def _refill(self, box, values: list[str], keep: str) -> None:
        box.blockSignals(True)
        box.clear()
        box.addItems(values)
        if keep in values:
            box.setCurrentText(keep)
        else:
            box.setCurrentIndex(0)
        box.blockSignals(False)

    def refresh(self) -> None:
        self._raw = load_paper_bets(LANE_ROOT, enrich=True)
        summary = load_paper_bets_summary(LANE_ROOT)
        if "kickoff_utc" in self._raw.columns and "_kick_dt" not in self._raw.columns:
            self._raw = self._raw.copy()
            self._raw["_kick_dt"] = pd.to_datetime(self._raw["kickoff_utc"], utc=True, errors="coerce")

        positions = ["All"]
        teams = ["All"]
        games = ["All"]
        if not self._raw.empty:
            if "position" in self._raw.columns:
                positions = ["All"] + sorted(
                    {str(p) for p in self._raw["position"].dropna().unique() if str(p).strip()}
                )
            if "team" in self._raw.columns:
                teams = ["All"] + sorted(
                    {
                        str(t).upper()
                        for t in self._raw["team"].dropna().unique()
                        if str(t).strip() and str(t).lower() != "nan"
                    }
                )
            if "scheduled_game" in self._raw.columns:
                labels = [str(x) for x in self._raw["scheduled_game"].dropna().unique()]
                game_labels = sorted(v for v in labels if not v.startswith("Season"))
                season_labels = sorted(v for v in labels if v.startswith("Season"))
                games = ["All"] + game_labels + season_labels

        self._refill(self.position, positions, self.position.currentText())
        self._refill(self.team, teams, self.team.currentText())
        self._refill(self.game, games, self.game.currentText())

        filtered, horizon_note = apply_horizon(self._raw, self.horizon.currentText())
        filtered = filter_paper_bets(
            filtered,
            position=self.position.currentText(),
            scope=self.scope.currentText(),
            team=self.team.currentText(),
            scheduled_game=self.game.currentText(),
        )
        q = self.search.text().strip().lower()
        if q and not filtered.empty and "player_name" in filtered.columns:
            filtered = filtered.loc[
                filtered["player_name"].astype(str).str.lower().str.contains(q, regex=False)
            ].copy()
        if "kickoff_utc" in filtered.columns:
            filtered = filtered.sort_values("kickoff_utc", ascending=True, na_position="last")

        self._view = filtered.reset_index(drop=True)
        self._pretty = bets_pretty(self._view)
        self.table.set_frame(self._pretty)
        self.metrics.set_metrics(
            [
                ("Shown", str(len(self._view))),
                ("Total fills", str(summary.get("n_bets", summary.get("n_paper_fills", len(self._raw))))),
                ("Game", str(summary.get("n_game", summary.get("n_game_fills", "—")))),
                ("Season", str(summary.get("n_season", summary.get("n_season_fills", "—")))),
            ]
        )
        note = "Governed paper fills only. Market line next to Our guess. Not live orders."
        if horizon_note:
            note = f"{note} {horizon_note}"
        self.note.setText(note)
        if self._view.empty:
            self.detail.setPlainText("No fills in this filter.")
        else:
            tips = [row_why_text(self._view.iloc[i]) for i in range(min(5, len(self._view)))]
            self.detail.setPlainText("Top fills in this filter:\n\n" + "\n\n".join(tips))

    def _on_select(self, *_args) -> None:
        indexes = self.table.selectionModel().selectedRows()
        if not indexes:
            return
        row_i = indexes[0].row()
        if row_i < 0 or row_i >= len(self._view):
            return
        self.detail.setPlainText(row_why_text(self._view.iloc[row_i]))
