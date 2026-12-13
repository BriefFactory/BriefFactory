"""Native PySide6 NFL props paper desk — no browser, no localhost port."""

from __future__ import annotations

__all__ = ["main"]

def main():
    from gui_desktop.app import main as launch
    return launch()
