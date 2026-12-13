"""Lane 07 desk visual system — NFL props research UI (not browser chrome)."""

from __future__ import annotations

# Palette
BG = "#0e1318"
SURFACE = "#161d26"
SURFACE_2 = "#1c2530"
BORDER = "#2a3544"
BORDER_SOFT = "#233040"
TEXT = "#e8eef4"
MUTED = "#8b9aab"
ACCENT = "#3dd6c6"
ACCENT_DIM = "#1f4f4a"
AMBER = "#f0b429"
GREEN = "#5ecf8a"
RED = "#e86a6a"
ROW_ALT = "#121820"
SELECT = "#243a48"
HEADER_BG = "#121820"


def app_stylesheet() -> str:
    return f"""
    QWidget {{
        background-color: {BG};
        color: {TEXT};
        font-family: "Segoe UI", "Segoe UI Variable", sans-serif;
        font-size: 13px;
    }}
    QMainWindow, QDialog {{
        background-color: {BG};
    }}
    QMenuBar {{
        background-color: {HEADER_BG};
        color: {TEXT};
        border-bottom: 1px solid {BORDER};
        padding: 4px 8px;
    }}
    QMenuBar::item:selected {{
        background-color: {SURFACE_2};
        border-radius: 4px;
    }}
    QMenu {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        padding: 6px;
    }}
    QMenu::item:selected {{
        background-color: {SELECT};
    }}
    QStatusBar {{
        background-color: {HEADER_BG};
        color: {MUTED};
        border-top: 1px solid {BORDER};
        font-size: 12px;
    }}
    QTabWidget::pane {{
        border: none;
        background-color: {BG};
        top: -1px;
    }}
    QTabBar {{
        background-color: {HEADER_BG};
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {MUTED};
        padding: 12px 18px;
        margin-right: 2px;
        border: none;
        border-bottom: 2px solid transparent;
        font-size: 13px;
        font-weight: 600;
        min-width: 120px;
    }}
    QTabBar::tab:selected {{
        color: {TEXT};
        border-bottom: 2px solid {ACCENT};
        background-color: {BG};
    }}
    QTabBar::tab:hover:!selected {{
        color: {TEXT};
        background-color: {SURFACE};
    }}
    QLabel#BrandTitle {{
        font-size: 22px;
        font-weight: 700;
        letter-spacing: 0.5px;
        color: {TEXT};
    }}
    QLabel#BrandSub {{
        font-size: 12px;
        color: {MUTED};
    }}
    QLabel#SectionTitle {{
        font-size: 15px;
        font-weight: 650;
        color: {TEXT};
        padding-top: 2px;
    }}
    QLabel#SectionHint {{
        font-size: 12px;
        color: {MUTED};
    }}
    QLabel#MetricLabel {{
        font-size: 11px;
        color: {MUTED};
        font-weight: 500;
    }}
    QLabel#MetricValue {{
        font-size: 18px;
        font-weight: 700;
        color: {TEXT};
        font-family: "Cascadia Mono", "Consolas", "Segoe UI", monospace;
    }}
    QLabel#PillOk {{
        background-color: {ACCENT_DIM};
        color: {ACCENT};
        border: 1px solid {ACCENT};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PillWarn {{
        background-color: #3a2e12;
        color: {AMBER};
        border: 1px solid {AMBER};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PillBad {{
        background-color: #3a1c1c;
        color: {RED};
        border: 1px solid {RED};
        border-radius: 10px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#Callout {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-left: 3px solid {ACCENT};
        border-radius: 6px;
        padding: 10px 12px;
        color: {MUTED};
        font-size: 12px;
    }}
    QFrame#Card {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}
    QFrame#MetricCard {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 4px;
    }}
    QFrame#FilterRail {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 12px;
    }}
    QLineEdit, QComboBox, QTextEdit, QPlainTextEdit {{
        background-color: {SURFACE_2};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px 10px;
        selection-background-color: {SELECT};
        color: {TEXT};
    }}
    QLineEdit:focus, QComboBox:focus, QTextEdit:focus {{
        border: 1px solid {ACCENT};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 28px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        selection-background-color: {SELECT};
        color: {TEXT};
        outline: none;
    }}
    QCheckBox {{
        spacing: 8px;
        color: {TEXT};
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {BORDER};
        background-color: {SURFACE_2};
    }}
    QCheckBox::indicator:checked {{
        background-color: {ACCENT};
        border-color: {ACCENT};
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background: {BORDER};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {ACCENT};
        width: 16px;
        height: 16px;
        margin: -5px 0;
        border-radius: 8px;
    }}
    QSlider::sub-page:horizontal {{
        background: {ACCENT};
        border-radius: 3px;
    }}
    QPushButton {{
        background-color: {SURFACE_2};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 8px 14px;
        color: {TEXT};
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {SELECT};
        border-color: {ACCENT};
    }}
    QPushButton:pressed {{
        background-color: {ACCENT_DIM};
    }}
    QPushButton:disabled {{
        background-color: {BG};
        color: {MUTED};
        border-color: {BORDER_SOFT};
    }}
    QPushButton#PrimaryButton {{
        background-color: {ACCENT};
        color: #06201e;
        border: none;
        font-weight: 700;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: #5ee6d6;
    }}
    QPushButton#GhostButton {{
        background-color: transparent;
        border: 1px solid {BORDER};
        color: {MUTED};
    }}
    QTableView {{
        background-color: {SURFACE};
        alternate-background-color: {ROW_ALT};
        border: 1px solid {BORDER};
        border-radius: 10px;
        gridline-color: {BORDER_SOFT};
        selection-background-color: {SELECT};
        selection-color: {TEXT};
        outline: none;
    }}
    QHeaderView::section {{
        background-color: {HEADER_BG};
        color: {MUTED};
        padding: 10px 8px;
        border: none;
        border-bottom: 1px solid {BORDER};
        border-right: 1px solid {BORDER_SOFT};
        font-size: 11px;
        font-weight: 650;
        text-transform: uppercase;
    }}
    QScrollBar:vertical {{
        background: {BG};
        width: 10px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background: {BORDER};
        border-radius: 5px;
        min-height: 30px;
    }}
    QScrollBar:horizontal {{
        background: {BG};
        height: 10px;
    }}
    QScrollBar::handle:horizontal {{
        background: {BORDER};
        border-radius: 5px;
        min-width: 30px;
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        height: 0;
        width: 0;
    }}
    QSplitter::handle {{
        background-color: {BORDER};
        height: 2px;
        margin: 4px 0;
    }}
    QToolTip {{
        background-color: {SURFACE_2};
        color: {TEXT};
        border: 1px solid {BORDER};
        padding: 6px;
    }}
    """
