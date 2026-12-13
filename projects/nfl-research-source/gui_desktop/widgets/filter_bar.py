"""Shared filter-bar helpers, metric cards, and page chrome."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class MetricStrip(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(10)

    def set_metrics(self, items: list[tuple[str, str]]) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for title, value in items:
            card = QFrame()
            card.setObjectName("MetricCard")
            box = QVBoxLayout(card)
            box.setContentsMargins(14, 10, 14, 10)
            box.setSpacing(2)
            t = QLabel(title)
            t.setObjectName("MetricLabel")
            v = QLabel(value)
            v.setObjectName("MetricValue")
            box.addWidget(t)
            box.addWidget(v)
            self._layout.addWidget(card)
        self._layout.addStretch(1)


def combo(items: list[str], *, current: int = 0, tip: str = "") -> QComboBox:
    box = QComboBox()
    box.addItems(items)
    box.setCurrentIndex(current)
    box.setMinimumWidth(160)
    if tip:
        box.setToolTip(tip)
    return box


def search_box(placeholder: str = "Search team or player…") -> QLineEdit:
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setClearButtonEnabled(True)
    edit.setMinimumWidth(180)
    return edit


def min_edge_slider() -> tuple[QSlider, QLabel]:
    slider = QSlider()
    slider.setOrientation(Qt.Orientation.Horizontal)
    slider.setMinimum(0)
    slider.setMaximum(20)
    slider.setValue(0)
    slider.setTickInterval(1)
    slider.setSingleStep(1)
    slider.setMinimumWidth(120)
    label = QLabel("0")
    label.setMinimumWidth(24)
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    slider.valueChanged.connect(lambda v: label.setText(str(v)))
    return slider, label


def labeled_field(title: str, widget: QWidget, hint: str = "") -> QWidget:
    wrap = QWidget()
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lab = QLabel(title)
    lab.setObjectName("MetricLabel")
    lay.addWidget(lab)
    lay.addWidget(widget)
    if hint:
        h = QLabel(hint)
        h.setObjectName("SectionHint")
        h.setWordWrap(True)
        lay.addWidget(h)
        widget.setToolTip(hint)
    return wrap


def filter_rail(title: str, body: QWidget, actions: QWidget | None = None) -> QFrame:
    rail = QFrame()
    rail.setObjectName("FilterRail")
    rail.setFixedWidth(280)
    lay = QVBoxLayout(rail)
    lay.setContentsMargins(16, 16, 16, 16)
    lay.setSpacing(12)
    head = QLabel(title)
    head.setObjectName("SectionTitle")
    lay.addWidget(head)
    tip = QLabel("Filters update the table as you change them.")
    tip.setObjectName("SectionHint")
    tip.setWordWrap(True)
    lay.addWidget(tip)
    lay.addWidget(body)
    lay.addStretch(1)
    if actions is not None:
        lay.addWidget(actions)
    return rail


def section_header(title: str, hint: str = "") -> QWidget:
    wrap = QWidget()
    lay = QVBoxLayout(wrap)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    t = QLabel(title)
    t.setObjectName("SectionTitle")
    lay.addWidget(t)
    if hint:
        h = QLabel(hint)
        h.setObjectName("SectionHint")
        h.setWordWrap(True)
        lay.addWidget(h)
    return wrap


def callout(text: str) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("Callout")
    lab.setWordWrap(True)
    return lab


def primary_button(text: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName("PrimaryButton")
    return btn


def ghost_button(text: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName("GhostButton")
    return btn


def freshness_pill(age_min: float | None) -> QLabel:
    lab = QLabel()
    if age_min is None:
        lab.setObjectName("PillBad")
        lab.setText("No desk timestamp")
    elif age_min >= 12 * 60:
        lab.setObjectName("PillBad")
        lab.setText(f"Desk {age_min/60:.0f}h stale — run Refresh")
    elif age_min >= 120:
        lab.setObjectName("PillWarn")
        lab.setText(f"Desk {age_min/60:.1f}h old")
    else:
        lab.setObjectName("PillOk")
        if age_min < 90:
            lab.setText(f"Desk fresh · {age_min:.0f} min ago")
        else:
            lab.setText(f"Desk fresh · {age_min/60:.1f}h ago")
    return lab
