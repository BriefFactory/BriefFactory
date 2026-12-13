"""Minute-by-minute live observations, separate from the final result ledger."""
import os
import time
import pandas as pd
from PySide6.QtCore import QTimer,QProcess,QProcessEnvironment,QCoreApplication
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QPushButton,QCheckBox,QComboBox
from gui_desktop.pages.daily import label
from gui_desktop.paths import LANE_ROOT
from gui_desktop.presentation import plain,local_time
from gui_desktop.widgets.dataframe_table import DataFrameTable
from paper_experiments.live_tracking import load


def age_text(obs,stamp=None):
    stamp=stamp or pd.Timestamp.now(tz='UTC');value=obs.get('observed_at_utc')
    if not value:return 'No observation'
    seconds=max(0,int((stamp-pd.Timestamp(value)).total_seconds()))
    stale=seconds>90 or bool(obs.get('refresh_error'))
    return ('STALE · ' if stale else '')+f'{seconds//60}m {seconds%60}s ago'


def observation_row(obs):
    r=obs['pick'];value=obs.get('value');binary=r['prop_family']=='anytime_td'
    line=r['line'];rule=r.get('comparator','at_least');side=r['side']
    target=('Scores a TD' if side=='yes' else 'No TD') if binary else f"{'>=' if rule=='at_least' and side=='yes' else '>' if side=='yes' else '<' if rule=='at_least' else '<='} {line:g}"
    current='Not reported' if value is None else 'TD reported' if binary and value>=1 else 'No TD reported' if binary else f'{value:g}'
    if r.get('category') in {'winner','spread','total','team_total'}:
        f=r.get('forecast',r);club=f[r['team_side']+'_team'];category=r['category']
        if category in {'winner','spread'}:
            target=(club+' wins' if category=='winner' else f'{club} {-line:+g}')+(' · No' if side=='no' else '')
            if value is not None:current=f'{value:+g} margin'
    gap=''
    if value is not None and not binary and side=='yes' and value<float(line):gap=f' · {float(line)-value:g} to line'
    stale=age_text(obs).startswith('STALE')
    return {'Pick':r['display_name'],'Prop':plain(r['prop_family']),'Target':target,'Live stat':current,
        'Progress':('STALE · ' if stale else '')+obs['progress']+gap,'Score':obs.get('score',''),
        'Game clock':obs.get('clock',''),'Feed checked':age_text(obs)}


class LivePicksPage(QWidget):
    def __init__(self):
        super().__init__();self.snapshot=None;self.failures=0
        layout=QVBoxLayout(self);layout.addWidget(label('Live pick tracker','BrandTitle'))
        layout.addWidget(label('Your saved picks · live stats and game clocks · final results remain in My paper picks.'))
        controls=QHBoxLayout();self.auto=QCheckBox('Update every minute');self.auto.setChecked(True)
        self.refresh_button=QPushButton('Refresh live stats');self.refresh_button.setObjectName('PrimaryButton')
        controls.addWidget(self.auto);controls.addStretch();controls.addWidget(self.refresh_button);layout.addLayout(controls)
        self.status=label('Loading today’s saved picks…','Callout');layout.addWidget(self.status)
        self.table=DataFrameTable();layout.addWidget(self.table,2)
        combo_row=QHBoxLayout();self.combo_label=label('Combo legs','SectionTitle');combo_row.addWidget(self.combo_label)
        self.combo=QComboBox();combo_row.addWidget(self.combo,1);layout.addLayout(combo_row)
        self.legs=DataFrameTable();layout.addWidget(self.legs,2)
        layout.addWidget(label('Live feed can lag or be corrected. “At target” is provisional. Missing stats are not zero; no live P/L or cash-out value is inferred.'))
        self.process=QProcess(self);self.process.setWorkingDirectory(str(LANE_ROOT))
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONPATH',str(LANE_ROOT)+os.pathsep+str(LANE_ROOT/'scripts'));env.insert('OPENBLAS_NUM_THREADS','1');env.insert('OMP_NUM_THREADS','1');self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self.process.readAllStandardOutput)
        self.process.readyReadStandardError.connect(self.process.readAllStandardError)
        self.process.finished.connect(self.finished);self.process.errorOccurred.connect(self.failed_start)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.refresh)
        self.age_timer=QTimer(self);self.age_timer.timeout.connect(self.render);self.age_timer.start(10000)
        self.timeout=QTimer(self);self.timeout.setSingleShot(True);self.timeout.timeout.connect(self.process.kill)
        self.refresh_button.clicked.connect(self.refresh);self.auto.toggled.connect(self.toggle_auto);self.combo.currentIndexChanged.connect(self.render_legs)
        QCoreApplication.instance().aboutToQuit.connect(self.stop)
        self.reload_saved()

    def start(self):
        if self.auto.isChecked() and self.process.state()==QProcess.NotRunning and not self.timer.isActive():self.refresh()

    def toggle_auto(self,enabled):
        if enabled:self.start()
        else:self.timer.stop()

    def refresh(self):
        if self.process.state()!=QProcess.NotRunning:return
        self.refresh_started=time.monotonic()
        self.timer.stop();self.refresh_button.setEnabled(False);self.status.setText('Checking current game clocks and player stats…')
        self.process.start(str(LANE_ROOT/'.venv/Scripts/python.exe'),['-B','-m','paper_experiments.live_tracking'])
        self.timeout.start(55000)

    def failed_start(self,error):
        if error==QProcess.FailedToStart:self.finished(1,QProcess.CrashExit)

    def finished(self,code,*_):
        self.timeout.stop();self.refresh_button.setEnabled(True);self.reload_saved()
        self.last_error='Live refresh failed; showing last observations' if code else ''
        failed=bool(code or (self.snapshot or {}).get('errors'));self.failures=self.failures+1 if failed else 0
        if code:self.status.setText('Live refresh failed. Last observations remain visible with their age; retrying automatically.' if self.auto.isChecked() else 'Live refresh failed. Last observations remain visible with their age.')
        if self.auto.isChecked():
            interval=min(300000,60000*2**min(self.failures,3))
            elapsed=int((time.monotonic()-getattr(self,'refresh_started',time.monotonic()))*1000)
            self.timer.start(max(1000,interval-elapsed))

    def reload_saved(self):
        try:self.snapshot=load(LANE_ROOT)
        except (OSError,ValueError,KeyError) as exc:
            self.snapshot=None;self.status.setText('Live snapshot unavailable: '+str(exc))
        selected=self.combo.currentData();self.combo.blockSignals(True);self.combo.clear()
        for r in (self.snapshot or {}).get('tickets',[]):
            if r.get('legs'):self.combo.addItem(r['display_name']+' · $'+f"{r['stake_usd']:.2f}",r['practice_id'])
        self.combo.setCurrentIndex(max(0,self.combo.findData(selected)));self.combo.blockSignals(False);self.render()

    def render(self):
        if self.snapshot is None:return
        records=[]
        for r in self.snapshot['tickets']:
            obs=r['observations']
            if r.get('legs'):
                hit=sum(o.get('value') is not None and o['value']>=o['pick']['line'] for o in obs)
                missing=sum(o.get('value') is None for o in obs)
                records.append({'Pick':r['display_name'],'Prop':'Combo','Target':f"All {len(obs)} legs",'Live stat':f'{hit}/{len(obs)} at target',
                    'Progress':f'{missing} awaiting stats' if missing else 'See individual legs below','Score':'Multiple games','Game clock':'See legs','Feed checked':max((age_text(o) for o in obs),default='')})
            else:records.append(observation_row(obs[0]))
        frame=pd.DataFrame(records)
        if not self.table.current_frame().equals(frame):
            horizontal=self.table.horizontalScrollBar().value();vertical=self.table.verticalScrollBar().value()
            self.table.set_frame(frame)
            for i,width in enumerate([190,135,100,145,225,150,135,130]):
                if i<len(frame.columns):self.table.setColumnWidth(i,width)
            self.table.horizontalScrollBar().setValue(horizontal);self.table.verticalScrollBar().setValue(vertical)
        if self.process.state()==QProcess.NotRunning:
            self.status.setText(f"{len(records)} saved tickets · {self.snapshot['day']} · Last refresh {local_time(self.snapshot['updated_at_utc'])}"+
                (f' · Next check in {max(0,self.timer.remainingTime())//1000}s' if self.auto.isChecked() and self.timer.isActive() else ' · Automatic refresh paused' if not self.auto.isChecked() else '')+
                (' · '+self.last_error if getattr(self,'last_error','') else '')+
                (' · Source problems: '+ '; '.join(self.snapshot['errors']) if self.snapshot.get('errors') else ' · Live observations, not settled results'))
        self.render_legs()

    def render_legs(self,*_):
        combos=[r for r in (self.snapshot or {}).get('tickets',[]) if r['practice_id']==self.combo.currentData()]
        show=bool(combos)
        for w in [self.combo_label,self.combo,self.legs]:w.setVisible(show)
        if show:
            horizontal=self.legs.horizontalScrollBar().value();vertical=self.legs.verticalScrollBar().value()
            frame=pd.DataFrame([observation_row(o) for o in combos[0]['observations']]);self.legs.set_frame(frame)
            for i,width in enumerate([170,145,135,135,210,140,135,130]):self.legs.setColumnWidth(i,width)
            self.legs.horizontalScrollBar().setValue(horizontal);self.legs.verticalScrollBar().setValue(vertical)

    def stop(self):
        self.timer.stop();self.age_timer.stop();self.timeout.stop()
        if self.process.state()!=QProcess.NotRunning:self.process.blockSignals(True);self.process.kill();self.process.waitForFinished(1000)
