"""Qt table backed by a pandas DataFrame."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView


class PandasTableModel(QAbstractTableModel):
    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        super().__init__()
        self._frame = frame if frame is not None else pd.DataFrame()

    def set_frame(self, frame: pd.DataFrame) -> None:
        self.beginResetModel()
        self._frame = frame if frame is not None else pd.DataFrame()
        self.endResetModel()

    def frame(self) -> pd.DataFrame:
        return self._frame

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return int(len(self._frame))

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return int(len(self._frame.columns))

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):  # noqa: ANN201
        if not index.isValid():
            return None
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        if role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        val = self._frame.iat[index.row(), index.column()]
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return "—"
        text = str(val)
        if role == Qt.ToolTipRole and len(text) > 40:
            return text
        return text

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole
    ):
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._frame.columns[section])
        return str(section + 1)


class DataFrameTable(QTableView):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._model = PandasTableModel()
        self.setModel(self._model)
        self.setSortingEnabled(False)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(36)
        header = self.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

    def set_frame(self, frame: pd.DataFrame) -> None:
        self._model.set_frame(frame)
        self.resizeColumnsToContents()
        # Cap very wide first columns; leave room for matchup / why text.
        for col in range(min(4, self._model.columnCount())):
            if self.columnWidth(col) > 220:
                self.setColumnWidth(col, 220)

    def current_frame(self) -> pd.DataFrame:
        return self._model.frame()

    def selected_row_dict(self) -> dict | None:
        indexes = self.selectionModel().selectedRows()
        if not indexes:
            return None
        row = indexes[0].row()
        frame = self._model.frame()
        if row < 0 or row >= len(frame):
            return None
        return frame.iloc[row].to_dict()
