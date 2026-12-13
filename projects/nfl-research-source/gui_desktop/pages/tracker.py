"""Paper tracker / ledger."""

from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from gui_desktop.export_csv import export_csv
from gui_desktop.formatters import ledger_pretty
from gui_desktop.paths import LANE_ROOT, ensure_gui_path
from gui_desktop.widgets.dataframe_table import DataFrameTable
from gui_desktop.widgets.filter_bar import (
    MetricStrip,
    callout,
    combo,
    filter_rail,
    ghost_button,
    labeled_field,
    section_header,
)

ensure_gui_path()

from desk_loader import load_paper_ledger, load_paper_ledger_summary  # noqa: E402


class TrackerPage(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pretty = pd.DataFrame()
        self.status = combo(["OPEN", "All", "SETTLED", "VOID"], tip="Ledger status filter.")

        filter_body = QWidget()
        fb = QVBoxLayout(filter_body)
        fb.setContentsMargins(0, 0, 0, 0)
        fb.addWidget(labeled_field("Status", self.status))
        actions = QWidget()
        al = QVBoxLayout(actions)
        al.setContentsMargins(0, 0, 0, 0)
        self.export_btn = ghost_button("Export CSV")
        al.addWidget(self.export_btn)
        rail = filter_rail("Tracker", filter_body, actions)

        self.metrics = MetricStrip()
        self.note = callout(
            "Paper ledger persists across Refresh. Game fills settle from ESPN finals; season stays OPEN."
        )
        self.table = DataFrameTable()

        main = QWidget()
        ml = QVBoxLayout(main)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(12)
        ml.addWidget(section_header("Paper tracker", "Open and settled simulated fills."))
        ml.addWidget(self.metrics)
        ml.addWidget(self.note)
        ml.addWidget(self.table, stretch=1)

        root = QHBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(16)
        root.addWidget(rail)
        root.addWidget(main, stretch=1)

        self.status.currentIndexChanged.connect(self.refresh)
        self.export_btn.clicked.connect(lambda: export_csv(self, self._pretty, "nfl-paper-ledger.csv"))

    def refresh(self) -> None:
        status = self.status.currentText()
        frame = load_paper_ledger(LANE_ROOT, status=None if status == "All" else status)
        summary = load_paper_ledger_summary(LANE_ROOT)
        if "kickoff_utc" in frame.columns:
            frame = frame.sort_values("kickoff_utc", ascending=True, na_position="last")
        self._pretty = ledger_pretty(frame)
        self.table.set_frame(self._pretty)
        self.metrics.set_metrics(
            [
                ("Rows", str(len(frame))),
                ("Open", str(summary.get("n_open", "—"))),
                ("Settled", str(summary.get("n_settled", "—"))),
                ("PnL", str(summary.get("pnl_usd", summary.get("total_pnl_usd", "—")))),
            ]
        )
