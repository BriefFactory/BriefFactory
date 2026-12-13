"""Read the same complete, hash-verified run across native desktop tabs."""
import json
from pathlib import Path
import sys
import pandas as pd
from PySide6.QtCore import QAbstractTableModel,Qt
from PySide6.QtWidgets import QWidget,QVBoxLayout,QLabel,QTableView,QComboBox,QPlainTextEdit,QLineEdit
from gui_desktop.paths import LANE_ROOT
sys.path.insert(0,str(LANE_ROOT/'scripts'))
from forecast_v2.evidence import read_run


class FrameModel(QAbstractTableModel):
    def __init__(self,frame):
        super().__init__(); self.frame=frame
    def rowCount(self,parent=None): return len(self.frame)
    def columnCount(self,parent=None): return len(self.frame.columns)
    def data(self,index,role=Qt.DisplayRole):
        if not index.isValid(): return None
        if role==Qt.DisplayRole:
            value=self.frame.iat[index.row(),index.column()]
            if not pd.api.types.is_scalar(value): return str(value)
            return '' if pd.isna(value) else str(round(value,4) if isinstance(value,float) else value)
    def headerData(self,section,orientation,role=Qt.DisplayRole):
        if role==Qt.DisplayRole:
            return str(self.frame.columns[section]) if orientation==Qt.Horizontal else str(section+1)


class EvidencePage(QWidget):
    def __init__(self,artifact):
        super().__init__(); self.artifact=artifact; self.frame=pd.DataFrame()
        layout=QVBoxLayout(self)
        self.status=QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.selector=QComboBox(); self.selector.addItem('All models'); layout.addWidget(self.selector)
        self.selector.currentTextChanged.connect(self.filter)
        self.family=QComboBox(); self.family.addItem('All prop families'); layout.addWidget(self.family)
        self.family.currentTextChanged.connect(lambda _text:self.filter(self.selector.currentText()))
        self.search=QLineEdit(); self.search.setPlaceholderText('Find a player by name or ID'); layout.addWidget(self.search)
        self.search.textChanged.connect(lambda _text:self.filter(self.selector.currentText()))
        self.table=QTableView(); self.table.setAlternatingRowColors(True); layout.addWidget(self.table)
        self.text=QPlainTextEdit(); self.text.setReadOnly(True); layout.addWidget(self.text)

    def clear_evidence(self,message):
        self.frame=pd.DataFrame()
        self.model=FrameModel(self.frame)
        self.table.setModel(self.model)
        self.text.clear()
        self.status.setText(message)

    def refresh(self):
        folder,manifest=read_run(LANE_ROOT)
        if not folder:
            self.clear_evidence('No complete saved update. Use Refresh current data.'); return
        age=(pd.Timestamp.now(tz='UTC')-pd.Timestamp(manifest['created_at_utc'])).total_seconds()/3600
        state='Validated models available' if manifest.get('promoted') else 'Research only · no model promoted'
        self.status.setText(f"{state} · no live orders · run age {age:.1f} hours · {folder.name}")
        path=folder/self.artifact
        is_evaluation=self.artifact=='evaluation.json'
        is_json=path.suffix=='.json' and not is_evaluation
        self.table.setVisible(not is_json); self.text.setVisible(is_json); self.selector.setVisible(not is_json)
        self.family.setVisible(not is_json); self.search.setVisible(not is_json)
        if not path.exists():
            self.clear_evidence('This report is not available in the saved update.'); return
        if is_json:
            self.text.setPlainText(json.dumps(json.loads(path.read_text()),indent=2)); return
        if is_evaluation:
            report=json.loads(path.read_text()); records=[]
            for family,detail in report.get('families',{}).items():
                for model,score in detail.get('models',{}).items():
                    metric='brier' if 'brier' in score else 'mae'
                    records.append({'prop_family':family,'model':model,'n':score['n'],'metric':metric,
                                    'error':score[metric],'versus_baseline':score.get('vs_baseline',{}).get('mean_loss_delta'),
                                    'validation':'2025 DEVELOPMENTAL; NOT PROMOTION EVIDENCE'})
            self.frame=pd.DataFrame(records)
        else:
            self.frame=pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path)
        selected=self.selector.currentText()
        self.selector.blockSignals(True); self.selector.clear(); self.selector.addItem('All models')
        if 'model' in self.frame:
            self.selector.addItems(sorted(self.frame.model.unique()))
        index=self.selector.findText(selected); self.selector.setCurrentIndex(max(index,0)); self.selector.blockSignals(False)
        family=self.family.currentText(); self.family.blockSignals(True); self.family.clear(); self.family.addItem('All prop families')
        if 'prop_family' in self.frame: self.family.addItems(sorted(self.frame.prop_family.dropna().unique()))
        self.family.setCurrentIndex(max(self.family.findText(family),0)); self.family.blockSignals(False)
        self.filter(self.selector.currentText())

    def filter(self,model):
        frame=self.frame
        if model!='All models' and 'model' in frame:
            frame=frame.loc[frame.model==model]
        if self.family.currentText()!='All prop families' and 'prop_family' in frame:
            frame=frame.loc[frame.prop_family==self.family.currentText()]
        text=self.search.text().strip()
        columns=[c for c in ('display_name','player_id','player_name') if c in frame]
        if text and columns:
            mask=pd.Series(False,index=frame.index)
            for col in columns: mask |= frame[col].astype(str).str.contains(text,case=False,regex=False)
            frame=frame.loc[mask]
        self.model=FrameModel(frame.reset_index(drop=True)); self.table.setModel(self.model)
