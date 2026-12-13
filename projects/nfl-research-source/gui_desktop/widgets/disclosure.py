"""Progressive disclosure for detailed evidence without crowding everyday views."""
from PySide6.QtWidgets import QWidget,QVBoxLayout,QPushButton,QTabWidget,QComboBox


class Disclosure(QWidget):
    def __init__(self,title,parent=None):
        super().__init__(parent)
        layout=QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(4)
        self.toggle=QPushButton(title);self.toggle.setCheckable(True);self.toggle.setAccessibleName(title)
        self.body=QWidget();self.content=QVBoxLayout(self.body);self.content.setContentsMargins(8,4,8,8)
        self.body.hide();self.toggle.toggled.connect(self.body.setVisible)
        layout.addWidget(self.toggle);layout.addWidget(self.body)


class SectionTabs(QTabWidget):
    """Keep tab APIs but browse many research views through one labeled selector."""
    def __init__(self,parent=None):
        super().__init__(parent);self.tabBar().hide()
        self.selector=QComboBox();self.selector.setAccessibleName('Research view')
        self.selector.currentIndexChanged.connect(self.setCurrentIndex)
        self.currentChanged.connect(self.sync)

    def addTab(self,widget,title):
        index=super().addTab(widget,title)
        self.selector.blockSignals(True);self.selector.addItem(title);self.selector.blockSignals(False)
        return index

    def sync(self,index):
        self.selector.blockSignals(True);self.selector.setCurrentIndex(index);self.selector.blockSignals(False)
