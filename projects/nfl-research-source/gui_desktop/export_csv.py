"""Export CSV via file dialog."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget


def export_csv(parent: QWidget, frame: pd.DataFrame, default_name: str) -> None:
    if frame is None or frame.empty:
        QMessageBox.information(parent, "Export", "Nothing to export for the current filter.")
        return
    path, _ = QFileDialog.getSaveFileName(
        parent,
        "Export CSV",
        default_name,
        "CSV files (*.csv)",
    )
    if not path:
        return
    out = Path(path)
    frame.to_csv(out, index=False, encoding="utf-8")
    QMessageBox.information(parent, "Export", f"Wrote {out}")
