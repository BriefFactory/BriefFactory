"""Nonblocking price-only capture for research boards and practice tickets."""
from PySide6.QtCore import QProcess, Signal, QCoreApplication
from gui_desktop.paths import LANE_ROOT


class QuoteRefresh(QProcess):
    completed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWorkingDirectory(str(LANE_ROOT))
        self.readyReadStandardOutput.connect(self.readAllStandardOutput)
        self.readyReadStandardError.connect(self.readAllStandardError)
        self.finished.connect(lambda code, status:self.completed.emit(code == 0 and status == QProcess.NormalExit))
        self.errorOccurred.connect(self.on_error)
        QCoreApplication.instance().aboutToQuit.connect(self.stop)

    def on_error(self, error):
        if error == QProcess.FailedToStart:
            self.completed.emit(False)

    def refresh(self):
        if self.state() == QProcess.NotRunning:
            self.start(str(LANE_ROOT/'.venv/Scripts/python.exe'), ['-B','-m','paper_experiments.refresh_prices'])

    def stop(self):
        if self.state() != QProcess.NotRunning:
            self.blockSignals(True)
            self.kill()
            self.waitForFinished(3000)
