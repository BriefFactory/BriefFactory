"""Native game projections and a short explicit paper ticket."""
import json
import numpy as np
import pandas as pd
from PySide6.QtCore import Signal, QDate, QProcess
from PySide6.QtWidgets import QWidget,QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QComboBox,QPushButton,QDoubleSpinBox,QCheckBox,QLineEdit,QTabWidget,QPlainTextEdit
from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import label
from gui_desktop.presentation import local_time
from gui_desktop.widgets.dataframe_table import DataFrameTable
from game_research import journal,store
from game_research.contract_payoffs import probability

CATEGORIES={'winner':'Winner / moneyline','spread':'Winning margin / spread','total':'Total points','team_total':'Team total'}
METHODS={'reference':'Reference model','matchup':'Football matchup model','catboost':'Pattern learning challenger'}


class GameTicket(QDialog):
    def __init__(self,candidate,parent=None):
        super().__init__(parent);self.candidate=candidate;self.saved_entry=None
        self.setWindowTitle('Save game paper pick');self.resize(680,580)
        layout=QVBoxLayout(self);r=candidate
        layout.addWidget(label(f"{r['away_team']} at {r['home_team']} · {local_time(r['kickoff_utc'])}",'BrandTitle'))
        layout.addWidget(label(f"Model score: {r['away_team']} {r['away_estimate']:.1f} — {r['home_team']} {r['home_estimate']:.1f}\n"
            'Experimental practice prediction. No real order is sent.','Callout'))
        form=QFormLayout();self.category=QComboBox()
        for key,name in CATEGORIES.items():self.category.addItem(name,key)
        self.category.setCurrentIndex(max(0,self.category.findData(r.get('category','winner'))))
        self.team=QComboBox();self.team.addItem(r['home_team'],'home');self.team.addItem(r['away_team'],'away')
        self.team.setCurrentIndex(max(0,self.team.findData(r.get('team_side','home'))))
        self.line=QDoubleSpinBox();self.line.setRange(-99,199);self.line.setDecimals(1);self.line.setValue(float(r.get('market_line',0))*(-1 if r.get('category')=='spread' else 1))
        self.side=QComboBox();self.side.addItem('Yes — team covers / over total / wins','yes');self.side.addItem('No — opposite outcome','no');self.side.setCurrentIndex(max(0,self.side.findData(r.get('side','yes'))))
        self.equality=QComboBox();self.equality.addItem('Tie at the line = push (practice spread/total)','push');self.equality.addItem('Tie at the line = No','no');self.equality.addItem('Tie at the line = Yes','yes')
        self.equality.addItem('Tie = 50¢ payout per contract on either side','half')
        self.equality.setCurrentIndex(max(0,self.equality.findData(r.get('equality','push'))))
        self.stake=QDoubleSpinBox();self.stake.setRange(.01,100);self.stake.setValue(1);self.stake.setPrefix('$')
        self.priced=QCheckBox('Use this exact captured contract and price for hypothetical P/L')
        self.priced.setEnabled(bool(r.get('ticker')));self.priced.setChecked(bool(r.get('suggested')))
        self.notes=QLineEdit();self.notes.setPlaceholderText('Optional note')
        for title,widget in [('Market',self.category),('Selected team',self.team),('Spread handicap (e.g. -3.5) / total',self.line),('Your pick',self.side),('Equality rule',self.equality),('Practice amount',self.stake),('',self.priced),('Note',self.notes)]:form.addRow(title,widget)
        layout.addLayout(form);self.summary=label('','Callout');layout.addWidget(self.summary);self.error=label('');layout.addWidget(self.error)
        self.rules=QPlainTextEdit('\n\n'.join(str(r[k]) for k in ['rules_primary','rules_secondary','contract_terms_summary','contract_terms_url'] if r.get(k)) or 'No complete contract terms captured. Outcome-only practice is available.')
        self.rules.setReadOnly(True);self.rules.setMaximumHeight(110);layout.addWidget(self.rules)
        self.rules_confirmed=QCheckBox('I checked the exact game, period, line, tie, overtime and cancellation rules above')
        self.rules_confirmed.setChecked(bool(r.get('contract_verified')));layout.addWidget(self.rules_confirmed)
        buttons=QHBoxLayout();self.save=QPushButton('Save paper pick');self.save.setObjectName('PrimaryButton');self.save.clicked.connect(self.record);buttons.addWidget(self.save)
        close=QPushButton('Cancel');close.clicked.connect(self.reject);buttons.addWidget(close);layout.addLayout(buttons)
        for w in [self.category,self.team,self.side,self.equality]:w.currentIndexChanged.connect(self.preview)
        self.line.valueChanged.connect(self.preview);self.priced.toggled.connect(self.preview);self.preview()

    def threshold(self):
        category=self.category.currentData()
        return 0. if category=='winner' else self.line.value()*(-1 if category=='spread' else 1)

    def preview(self,*_):
        r=self.candidate;priced=self.priced.isChecked()
        for w in [self.category,self.team,self.line,self.equality]:w.setEnabled(not priced)
        if priced:
            for widget,key in [(self.category,'category'),(self.team,'team_side'),(self.equality,'equality')]:
                widget.blockSignals(True);widget.setCurrentIndex(widget.findData(r[key]));widget.blockSignals(False)
            self.line.blockSignals(True);self.line.setValue(r['market_line']*(-1 if r['category']=='spread' else 1));self.line.blockSignals(False)
        if self.category.currentData()=='winner':self.line.setEnabled(False)
        try:
            _,_,f,draws=journal.context(LANE_ROOT);hit=f.loc[f.forecast_id.eq(r['forecast_id'])]
            if len(hit)!=1:raise ValueError('Forecast changed. Reopen this ticket.')
            line=self.threshold()
            chance=probability(draws[int(hit.iloc[0].draw_index)],self.category.currentData(),line,self.team.currentData(),'at_least' if self.equality.currentData()=='yes' else 'over',self.equality.currentData())
            price=r.get(self.side.currentData()+'_ask',r.get('price'))
            price_text=f" · Captured ask {price*100:.1f}¢" if priced and price is not None else ' · Outcome tracking only'
            self.summary.setText(f"{CATEGORIES[self.category.currentData()]} · {self.side.currentText()} · {self.team.currentText()} · Entered line {self.line.value():g}\n"
                f"Model chance {chance[self.side.currentData()]:.1%}; push chance {chance['push']:.1%}; half-payout tie chance {chance['tie']:.1%}{price_text}\n"
                'Save sends you to My paper picks. Priced practice requires reviewed contract rules and captured fee terms.')
        except Exception as exc:self.summary.setText(str(exc))

    def record(self):
        try:
            if self.priced.isChecked():
                from game_research.contract_reviews import record
                record(LANE_ROOT,self.candidate,confirmed=self.rules_confirmed.isChecked())
            self.saved_entry=journal.save(LANE_ROOT,self.candidate['forecast_id'],category=self.category.currentData(),line=self.threshold(),
                team_side=self.team.currentData(),side=self.side.currentData(),comparator='at_least' if self.equality.currentData()=='yes' else 'over',equality=self.equality.currentData(),
                stake=self.stake.value(),quote_ticker=self.candidate.get('ticker') if self.priced.isChecked() else None,notes=self.notes.text())
            self.accept()
        except Exception as exc:self.error.setText('Not saved: '+str(exc))


class GamesPage(QWidget):
    practice_saved=Signal(dict)
    def __init__(self):
        super().__init__();self.rows=[];self.market_rows=[]
        layout=QVBoxLayout(self);layout.addWidget(label('Game projections','BrandTitle'))
        self.notice=label('Experimental forecasts. Winner, margin and total probabilities use the same paired scores.','Callout');layout.addWidget(self.notice)
        row=QHBoxLayout();self.day=QComboBox();self.team=QComboBox();self.method=QComboBox();self.period=QComboBox()
        for k,n in METHODS.items():self.method.addItem(n,k)
        self.period.addItem('Full game','game');self.period.addItem('First half — directly modeled','first_half')
        self.day.setAccessibleName('Game date');self.team.setAccessibleName('Game team');self.method.setAccessibleName('Game model')
        for w in [self.day,self.team,self.method,self.period]:row.addWidget(w)
        self.prices=QPushButton('Refresh game prices');self.prices.clicked.connect(self.refresh_prices);row.addWidget(self.prices);layout.addLayout(row)
        self.table=DataFrameTable();layout.addWidget(self.table,2)
        self.table.selectionModel().selectionChanged.connect(self.select_game)
        self.pick=QPushButton('Add paper pick for selected game');self.pick.setObjectName('PrimaryButton');self.pick.clicked.connect(self.save_game);layout.addWidget(self.pick)
        market_controls=QHBoxLayout();market_controls.addWidget(label('Selected game: market lines','SectionTitle'))
        self.market_category=QComboBox();self.market_category.addItem('All main markets',None)
        for key,title in [('winner','Winner'),('spread','Spread'),('total','Total')]:self.market_category.addItem(title,key)
        self.alternates=QCheckBox('Show alternative lines')
        market_controls.addWidget(self.market_category);market_controls.addWidget(self.alternates);layout.addLayout(market_controls)
        self.market_category.currentIndexChanged.connect(self.select_game);self.alternates.toggled.connect(self.select_game)
        self.markets=DataFrameTable();layout.addWidget(self.markets,2);self.markets.doubleClicked.connect(self.save_market)
        self.market_pick=QPushButton('Add selected market as paper pick');self.market_pick.clicked.connect(self.save_market);layout.addWidget(self.market_pick)
        self.status=label('Select a game above. Missing markets do not hide its projection.','Callout');layout.addWidget(self.status)
        from gui_desktop.widgets.disclosure import Disclosure
        extras=Disclosure('Game model experiments');bridge=QPushButton('Player opportunity experiment');bridge.clicked.connect(self.show_bridge);extras.content.addWidget(bridge)
        season=QPushButton('Remaining-season scenario');season.clicked.connect(self.show_season);extras.content.addWidget(season);layout.addWidget(extras)
        for w in [self.day,self.team,self.method,self.period]:w.currentIndexChanged.connect(self.render)
        self.process=QProcess(self);self.process.setWorkingDirectory(str(LANE_ROOT));self.process.finished.connect(self.prices_done)

    def unavailable(self,message):self.status.setText(message)

    def update_snapshot(self,*_):
        try:
            _,meta,f,_=journal.context(LANE_ROOT);self.frame=f;self.meta=meta
            day=self.day.currentData();team=self.team.currentData()
            self.day.blockSignals(True);self.day.clear()
            dates=sorted(pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).unique())
            today=str(pd.Timestamp.now(tz='America/New_York').date())
            for value in dates:
                if value>=today:self.day.addItem(value,value)
            self.day.setCurrentIndex(max(0,self.day.findData(day)));self.day.blockSignals(False)
            self.team.blockSignals(True);self.team.clear();self.team.addItem('All teams',None)
            for value in sorted(set(f.home_team)|set(f.away_team)):self.team.addItem(value,value)
            self.team.setCurrentIndex(max(0,self.team.findData(team)));self.team.blockSignals(False);self.render()
        except Exception as exc:self.rows=[];self.table.set_frame(pd.DataFrame());self.status.setText(str(exc));self.pick.setEnabled(False)

    def render(self,*_):
        if not hasattr(self,'frame'):return
        f=self.frame;f=f.loc[f.model.eq(self.method.currentData())&f.period.eq(self.period.currentData())&pd.to_datetime(f.kickoff_utc,utc=True).gt(pd.Timestamp.now(tz='UTC'))]
        if self.day.currentData():f=f.loc[pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).eq(self.day.currentData())]
        if self.team.currentData():f=f.loc[f.home_team.eq(self.team.currentData())|f.away_team.eq(self.team.currentData())]
        self.rows=f.to_dict('records');self.table.set_frame(pd.DataFrame([{'Game':r['away_team']+' at '+r['home_team'],'Kickoff':local_time(r['kickoff_utc']),
            'Model score':f"{r['away_team']} {r['away_estimate']:.1f} — {r['home_team']} {r['home_estimate']:.1f}",'Home win chance':f"{r['home_win']:.1%}",
            'Home margin':f"{r['model_margin']:+.1f}",'Total points':f"{r['model_total']:.1f}",'Data':'Current' if r['input_health_valid'] else 'Needs refresh'} for r in self.rows]))
        self.notice.setText(f"{len(f)} games · {METHODS[self.method.currentData()]} · Experimental estimates")
        self.notice.setToolTip('Published '+local_time(self.meta['created_at_utc'])+'. No model is promoted. Future-week scenarios hold current strength fixed.')
        self.pick.setEnabled(bool(self.rows));self.market_rows=[];self.markets.set_frame(pd.DataFrame())
        if self.rows:self.table.selectRow(0)

    def select_game(self,*_):
        from gui_desktop.game_lines import display_line,main_line_distance
        ix=self.table.currentIndex().row()
        if not 0<=ix<len(self.rows):return
        r=self.rows[ix]
        try:
            self.market_rows=journal.comparisons(LANE_ROOT,self.day.currentData(),self.method.currentData(),self.period.currentData(),game_id=r['game_id'])
            if self.market_category.currentData():self.market_rows=[x for x in self.market_rows if x['category']==self.market_category.currentData()]
            if not self.alternates.isChecked():
                main={}
                for x in self.market_rows:
                    if x['side']!='yes':continue
                    key=(x['venue'],x['category'],x['team_side'])
                    if key not in main or main_line_distance(x)<main_line_distance(main[key]):main[key]=x
                self.market_rows=[x for x in self.market_rows if main.get((x['venue'],x['category'],x['team_side']),{}).get('ticker')==x['ticker']]
            self.markets.set_frame(pd.DataFrame([{'Venue':x['venue'],'Market':CATEGORIES[x['category']],'Team':r[x['team_side']+'_team'],'Line':display_line(x),'Side':x['side'].upper(),
                'Model guess':round(r['model_total'] if x['category']=='total' else r['model_margin']*(1 if x['team_side']=='home' else -1),1),
                'Model chance':f"{x['model_probability']:.1%}",'Ask':f"{x['price']*100:g}¢" if x['price'] is not None else 'Unavailable','Status':x['reason']} for x in self.market_rows]))
            self.status.setText('Select a market and click Add selected market as paper pick. You can always choose outcome-only practice.' if self.market_rows else 'No verified market captured for this game/period. Use Add paper pick to enter your own line and track the outcome.')
        except Exception as exc:self.status.setText(str(exc))

    def open_ticket(self,r):
        dialog=GameTicket(r,self);dialog.exec()
        if dialog.saved_entry:self.practice_saved.emit(dialog.saved_entry)

    def save_game(self,*_):
        ix=self.table.currentIndex().row()
        if 0<=ix<len(self.rows):self.open_ticket(self.rows[ix])

    def save_market(self,*_):
        ix=self.markets.currentIndex().row()
        if 0<=ix<len(self.market_rows):self.open_ticket(self.market_rows[ix])

    def refresh_prices(self):
        if self.process.state()!=QProcess.NotRunning:return
        self.prices.setEnabled(False);self.status.setText('Capturing current game market lines…')
        self.process.start(str(LANE_ROOT/'.venv/Scripts/python.exe'),['-B','-u',str(LANE_ROOT/'scripts/run_game_research.py'),'markets'])

    def prices_done(self,code,*_):
        self.prices.setEnabled(True);self.select_game()
        if code:self.status.setText('Game-price refresh failed. Saved projections remain available; check update diagnostics.')

    def show_evidence(self,title,kind,filename,game_only=False):
        p,m=store.read(LANE_ROOT,kind)
        if not p:self.status.setText('This research artifact has not been built yet.');return
        frame=pd.read_parquet(p/filename)
        ix=self.table.currentIndex().row()
        if game_only and 0<=ix<len(self.rows) and 'game_id' in frame:frame=frame.loc[frame.game_id.eq(self.rows[ix]['game_id'])]
        dialog=QDialog(self);dialog.setWindowTitle(title);dialog.resize(1050,620);layout=QVBoxLayout(dialog)
        layout.addWidget(label(title,'BrandTitle'));layout.addWidget(label('Experimental comparison only. This does not change your current player forecasts or approve a paper recommendation.','Callout'))
        table=DataFrameTable();table.set_frame(frame);layout.addWidget(table);close=QPushButton('Close');close.clicked.connect(dialog.accept);layout.addWidget(close);dialog.exec()

    def show_bridge(self):self.show_evidence('Game context → player opportunity experiment','player-ablation','projections.parquet',True)
    def show_season(self):self.show_evidence('Remaining season · current team strength held fixed','season','scenarios.parquet')
