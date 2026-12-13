"""Native NFL props desk: everyday views first, detailed evidence on demand."""


from __future__ import annotations

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')


import sys

import pandas as pd
from PySide6.QtCore import Qt, QProcess, QTimer
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QMainWindow, QMessageBox, QStatusBar, QTabWidget,
    QVBoxLayout, QWidget, QComboBox, QStackedWidget, QPushButton, QProgressBar,
)

from gui_desktop.paths import LANE_ROOT, ensure_gui_path
from gui_desktop.theme import app_stylesheet
from gui_desktop.presentation import load_snapshot, local_time
from gui_desktop.pages.daily import OutlookPage, ProjectionsPage, PicksPage, ResultsPage, label
from gui_desktop.pages.experiments import PaperPicksWorkspace
from gui_desktop.widgets.filter_bar import primary_button


class AdvancedPage(QWidget):
    """Lazy-load evidence so old reports cannot prevent the main desk opening."""
    ITEMS = [
        ('Full forecast records', 'forecasts.parquet'),
        ('Saved recommendation records', 'recommendations.csv'),
        ('Remaining-season scenarios', 'remaining-season.parquet'),
        ('Historical evaluation details', 'evaluation.json'),
        ('Data checks', 'data-health.json'),
        ('Settlement review', 'settlement-review.json'),
        ('Future-game evaluation details', 'prospective-evaluation.json'),
        ('Approval requirements', 'readiness.json'),
        ('Pick inclusion / exclusion details', 'decision-review.parquet'),
        ('Frozen pick-selection rules', 'selection-policy.json'),
        ('Selection results by side, prop and price', 'selection-evaluation.json'),
        ('Historical positions', 'historical-positions.parquet'),
        ('Starter roles and excluded QB candidates', 'candidate-role-review.parquet'),
        ('Old market book — unvalidated', 'legacy_desk'),
        ('Old position tracker — unverified', 'legacy_tracker'),
    ]

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.addWidget(label('Advanced evidence', 'BrandTitle'))
        layout.addWidget(label('Detailed research records and preserved history. Old positions are not new picks. '
                               'Remaining-season availability assumptions are scenarios, not learned injury probabilities.', 'Callout'))
        self.selector = QComboBox()
        self.selector.setAccessibleName('Evidence report')
        for title, artifact in self.ITEMS:
            self.selector.addItem(title, artifact)
        layout.addWidget(self.selector)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.pages = {}
        self.selector.currentIndexChanged.connect(self.refresh)

    def refresh(self, *_args):
        artifact = self.selector.currentData()
        if artifact not in self.pages:
            if artifact == 'legacy_desk':
                from gui_desktop.pages.desk import DeskPage
                page = DeskPage()
            elif artifact == 'legacy_tracker':
                from gui_desktop.pages.tracker import TrackerPage
                page = TrackerPage()
            else:
                from gui_desktop.pages.evidence import EvidencePage
                page = EvidencePage(artifact)
            self.pages[artifact] = page
            self.stack.addWidget(page)
        page = self.pages[artifact]
        self.stack.setCurrentWidget(page)
        try:
            page.refresh()
            page.setEnabled(True)
        except Exception:
            if hasattr(page, 'clear_evidence'):
                page.clear_evidence('This evidence could not be verified. Reload or refresh current data.')
            else:
                page.setEnabled(False)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        ensure_gui_path()
        self.setWindowTitle('NFL Game & Player Paper Desk')
        self.resize(1440, 960)
        self.setMinimumSize(1000, 700)
        self.snapshot = None
        self.refresh_cancelled = False
        self.refresh_log = ''
        self.load_error = ''

        header = QWidget()
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(20, 14, 20, 10)
        top = QHBoxLayout()
        title = label('NFL Game & Player Paper Desk', 'BrandTitle')
        title.setWordWrap(False)
        top.addWidget(title)
        top.addStretch()
        self.paper_badge = label('Practice only · real orders disabled', 'PillWarn')
        self.paper_badge.setWordWrap(False)
        top.addWidget(self.paper_badge)
        header_layout.addLayout(top)
        actions = QHBoxLayout()
        self.freshness = label('Reading saved forecasts…')
        actions.addWidget(self.freshness, 1)
        self.run_btn = primary_button('Refresh current data')
        self.run_btn.setToolTip('Collect current information, build forecasts and save a complete update. This can take several minutes.')
        self.run_btn.clicked.connect(self.run_refresh)
        actions.addWidget(self.run_btn)
        self.cancel_btn = QPushButton('Cancel update')
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_refresh)
        actions.addWidget(self.cancel_btn)
        header_layout.addLayout(actions)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumHeight(6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        header_layout.addWidget(self.progress)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.outlook = OutlookPage()
        self.projections = ProjectionsPage()
        self.picks = PaperPicksWorkspace()
        from gui_desktop.pages.football_results import FootballResultsPage
        self.results = FootballResultsPage()
        self.daily_pages = [self.outlook, self.projections, self.picks, self.results]
        self.advanced = AdvancedPage()
        for title, page in zip(["Today's outlook", 'Player projections', 'Paper picks', 'Results'], self.daily_pages):
            self.tabs.addTab(page, title)
        from gui_desktop.pages.research import ResearchPage
        self.research = ResearchPage()
        self.research.pick_saved.connect(self.show_research_pick)
        from gui_desktop.pages.games import GamesPage
        self.games = GamesPage()
        self.games.practice_saved.connect(self.show_research_pick)
        # Five primary destinations; detailed research/history has its own workspace.
        while self.tabs.count():self.tabs.removeTab(0)
        self.more=QTabWidget();self.more.setDocumentMode(True)
        self.more.addTab(self.research,'Player deep dive');self.more.addTab(self.outlook,'Data status');self.more.addTab(self.advanced,'Evidence & history')
        for title,page in [('Paper picks',self.picks),('Players',self.projections),('Games',self.games),('Results',self.results),('Research & history',self.more)]:self.tabs.addTab(page,title)
        self.more.currentChanged.connect(self.on_tab)
        self.picks.create_requested.connect(lambda:self.tabs.setCurrentWidget(self.projections))
        self.projections.research_requested.connect(self.open_player_research)
        self.projections.practice_saved.connect(self.show_research_pick)
        self.outlook.navigate.connect(self.navigate_daily)
        self.tabs.currentChanged.connect(self.on_tab)
        self.projections.source_changed.connect(self.update_freshness)
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(header)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(wrap)
        self.setStatusBar(QStatusBar())

        menu = self.menuBar().addMenu('Desk')
        reload_action = QAction('Reload saved update (no collection)', self)
        reload_action.setShortcut('F5')
        reload_action.triggered.connect(self.refresh_all)
        menu.addAction(reload_action)
        help_action = QAction('How to use', self)
        help_action.triggered.connect(self.show_help)
        menu.addAction(help_action)
        diagnostic_action = QAction('Update diagnostics', self)
        diagnostic_action.triggered.connect(self.show_diagnostics)
        menu.addAction(diagnostic_action)

        self.refresh_process = QProcess(self)
        self.refresh_process.setWorkingDirectory(str(LANE_ROOT))
        self.refresh_process.readyReadStandardOutput.connect(self.refresh_progress)
        self.refresh_process.readyReadStandardError.connect(self.refresh_progress)
        self.refresh_process.finished.connect(self.refresh_finished)
        self.refresh_process.errorOccurred.connect(self.refresh_error)
        self.refresh_all()
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(30_000)

    def navigate_daily(self, index):
        self.tabs.setCurrentWidget({1:self.projections,2:self.projections,3:self.results}.get(index,self.more))

    def open_player_research(self,row):
        self.tabs.setCurrentWidget(self.more);self.more.setCurrentWidget(self.research)
        self.research.reset_player_filters()
        # Carry the exact player/game/model/period into the detailed view.
        for widget,key in [(self.research.team_filter,'team'),(self.research.position_filter,'position'),(self.research.stat,'stat'),(self.research.period,'period'),(self.research.profile,'profile')]:
            value=row.get(key,'enhanced' if row.get('model')=='football_enhanced' else 'core') if key=='profile' else row.get(key)
            ix=widget.findData(value)
            if ix>=0:
                widget.blockSignals(True);widget.setCurrentIndex(ix);widget.blockSignals(False)
        self.research.refresh_player_options()
        for i in range(self.research.player.count()):
            if self.research.player.itemData(i)==row['player_id'] and self.research.player.itemData(i,Qt.UserRole+1)==row['game_id']:
                self.research.player.setCurrentIndex(i);break

    def refresh_all(self):
        try:
            snapshot = load_snapshot(LANE_ROOT)
            for page in self.daily_pages:
                page.update_snapshot(snapshot)
            self.snapshot = snapshot
            self.load_error = ''
            self.update_freshness()
            self.statusBar().showMessage('Saved update loaded. Refresh current data collects new information; F5 only reloads saved files.')
        except Exception as exc:
            self.snapshot = None
            self.load_error = f'{type(exc).__name__}: {exc}'
            for page in self.daily_pages:
                page.unavailable('No verified update is available. Choose Refresh current data. See Desk → Update diagnostics if this persists.')
            self.freshness.setText('Saved update unavailable · no current picks shown')
            self.statusBar().showMessage('Could not verify the saved update. Previous files have not been changed.')
        if self.tabs.currentWidget() is self.more and self.more.currentWidget() is self.advanced:
            self.advanced.refresh()
        elif self.tabs.currentWidget() is self.more and self.more.currentWidget() is self.research:
            self.research.update_snapshot()
        self.update_freshness()

        self.games.update_snapshot()
        try:
            import json
            from game_research.store import read
            p,_=read(LANE_ROOT,'readiness')
            if p:
                r=json.loads((p/'readiness.json').read_text())
                if not hasattr(self,'tomorrow_status'):
                    self.tomorrow_status=label('','Callout')
                    self.outlook.layout.insertWidget(2,self.tomorrow_status)
                self.tomorrow_status.setText(f"Next-day coverage ({r['date']}): {r.get('games',{}).get('games',0)} game matchups · "
                    f"{r.get('players',{}).get('listed_starters',0)} listed player starters.\n"
                    'Use Game projections or Player research to save practice picks. Refresh on game day for current lineups and prices.')
        except (OSError,ValueError,KeyError):pass

    def update_freshness(self):
        if self.tabs.currentWidget() is self.picks and self.picks.tabs.currentWidget() is self.picks.suggestions:
            ctx=self.picks.suggestions.player_context
            player_stamp=local_time(ctx.manifest.get('as_of_utc')) if ctx else 'unavailable'
            game_meta=getattr(self.games,'meta',{})
            game_stamp=local_time(game_meta.get('as_of_utc')) if game_meta else 'unavailable'
            self.freshness.setText(f'Player forecasts: {player_stamp} · Game forecasts: {game_stamp}')
            return
        if self.tabs.currentWidget() is self.games:
            meta=getattr(self.games,'meta',{})
            self.freshness.setText('Game forecasts: '+local_time(meta.get('as_of_utc')) if meta else 'Game forecasts not built yet')
            return
        if self.tabs.currentWidget() is self.projections and self.projections.source.currentData() == 'research':
            manifest = self.projections.research_manifest
            stamp = pd.to_datetime(manifest.get('as_of_utc'), utc=True, errors='coerce')
            if pd.isna(stamp):
                self.freshness.setText('Upgraded forecast information unavailable · refresh current data')
            else:
                minutes = int((pd.Timestamp.now(tz='UTC') - stamp).total_seconds() / 60)
                self.freshness.setText(f'Upgraded forecast inputs: {local_time(stamp)} · {minutes} minutes old')
            return
        research=self.tabs.currentWidget() is self.more and self.more.currentWidget() is self.research and self.research.ctx is not None
        if self.snapshot is None and not research:
            return
        manifest = self.research.ctx.manifest if research else self.snapshot.manifest
        stamp = pd.to_datetime(manifest.get('as_of_utc' if research else 'forecast_as_of_utc'), utc=True, errors='coerce')
        if pd.isna(stamp):
            self.freshness.setText('Information age unknown · refresh before review')
            return
        hours = (pd.Timestamp.now(tz='UTC') - stamp).total_seconds() / 3600
        age = 'Clock needs checking' if hours < 0 else f'{int(hours * 60)} minutes old' if hours < 1 else f'{hours:.1f} hours old'
        prefix='Research inputs' if research else 'Forecast inputs'
        self.freshness.setText(f'{prefix}: {local_time(stamp)} · {age}')
        self.freshness.setToolTip('This is the forecast input time, not a guarantee that market prices or player status are current.')

    def update_clock(self):
        self.update_freshness()
        if self.snapshot is None:
            return
        self.outlook.update_snapshot(self.snapshot)
        self.picks.update_snapshot(self.snapshot)
        if self.tabs.currentWidget() is self.projections:
            self.projections.apply_filters()

    def on_tab(self, _index):
        page = self.tabs.currentWidget()
        if page is self.more:page=self.more.currentWidget()
        if page is self.advanced:
            page.refresh()
        elif page is self.research:
            page.update_snapshot()
        elif self.snapshot is not None or page is self.projections:
            page.update_snapshot(self.snapshot)
        self.update_freshness()

    def show_research_pick(self,entry):
        self.picks.show_saved_pick(entry)
        self.tabs.setCurrentWidget(self.picks)

    def run_refresh(self):
        if self.refresh_process.state() != QProcess.NotRunning:
            return
        self.refresh_cancelled = False
        self.refresh_log = ''
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.show()
        self.statusBar().showMessage('Updating current data and forecasts. This can take several minutes; you can keep browsing the saved update.')
        self.refresh_process.start(str(LANE_ROOT / '.venv/Scripts/python.exe'),
                                   ['-B', '-u', str(LANE_ROOT / 'scripts/refresh_football_desktop.py')])

    def cancel_refresh(self):
        self.refresh_cancelled = True
        self.cancel_btn.setEnabled(False)
        self.statusBar().showMessage('Cancelling the update. The previous complete update is preserved.')
        self.refresh_process.kill()

    def refresh_progress(self):
        output = bytes(self.refresh_process.readAllStandardOutput()).decode('utf-8', errors='replace')
        error = bytes(self.refresh_process.readAllStandardError()).decode('utf-8', errors='replace')
        self.refresh_log = (self.refresh_log + output + error)[-20_000:]
        if 'Future candidates:' in output:
            self.statusBar().showMessage('Upcoming player projections are prepared. Checking markets, results and paper-pick requirements…')

    def reset_refresh_buttons(self):
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.progress.hide()

    def refresh_error(self, error):
        if error == QProcess.FailedToStart:
            self.reset_refresh_buttons()
            self.refresh_log += '\n' + self.refresh_process.errorString()
            self.statusBar().showMessage('The update could not start. Saved data is unchanged. See Desk → Update diagnostics.')

    def refresh_finished(self, code, _status):
        self.reset_refresh_buttons()
        self.refresh_all()
        if self.refresh_cancelled:
            self.statusBar().showMessage('Update cancelled. Showing the last complete saved update.')
        elif code == 75:
            self.statusBar().showMessage('Another update is already running. Showing saved data; press F5 after it finishes to reload.')
        elif code:
            self.statusBar().showMessage('Update did not finish. Showing the last complete saved update. See Desk → Update diagnostics.')
        elif self.snapshot is not None:
            self.statusBar().showMessage('Update complete. Open Today’s outlook to see what changed and what still needs checking.')

    def closeEvent(self, event):
        self.picks.live.stop()
        if self.games.process.state() != QProcess.NotRunning:
            self.games.process.kill()
            self.games.process.waitForFinished(3000)
        if self.refresh_process.state() != QProcess.NotRunning:
            self.refresh_process.blockSignals(True)
            self.refresh_process.kill()
            self.refresh_process.waitForFinished(3000)
        event.accept()

    def show_help(self):
        QMessageBox.information(self, 'How to use NFL Props Paper Desk',
            '1. Paper picks: select an idea and click Add selected paper pick. My paper picks holds your saved selections.\n'
            '2. Players: choose a prop and Core / Enhanced model. Sort by game, estimate, gap or chance. Select a player and click Add paper pick.\n'
            '3. Games: select a game, then a market or enter your own practice line.\n'
            '4. Results: review future-game evidence separately from historical tests.\n'
            '5. Research & history: browse player details, data status and preserved records.\n\n'
            'Expand Selected player details for alternate market lines and model ranges. A sorted projection is not an approved recommendation.\n'
            'Refresh current data collects inputs; Refresh prices collects quotes only; F5 reloads saved files. All times are Eastern.\n\n'
            'Paper only. No real orders are sent.')

    def show_diagnostics(self):
        box = QMessageBox(self)
        box.setWindowTitle('Update diagnostics')
        box.setText('Technical details for troubleshooting. Refresh current data retries collection; F5 only rereads saved files.')
        box.setDetailedText(self.load_error or self.refresh_log or 'No update errors recorded in this session.')
        box.exec()


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName('NFL Game & Player Paper Desk')
    app.setStyle('Fusion')
    app.setStyleSheet(app_stylesheet())
    app.setFont(QFont('Segoe UI', 10))
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
