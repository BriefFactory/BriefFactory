"""Ensure gui/ loaders are importable from the desktop package."""

from __future__ import annotations

import sys
from pathlib import Path

LANE_ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = LANE_ROOT / "gui"


def ensure_gui_path() -> Path:
    gui = str(GUI_DIR)
    if gui not in sys.path:
        sys.path.insert(0, gui)
    return LANE_ROOT
