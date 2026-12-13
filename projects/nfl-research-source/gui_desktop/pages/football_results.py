"""Common results surface; historical development and prospective evidence stay separate."""
import json
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QPushButton
from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import label
from gui_desktop.presentation import plain
from gui_desktop.widgets.dataframe_table import DataFrameTable

def research_reason(reason):
    cohorts={'QB_RUN':'quarterbacks who run frequently','QB_PASS':'quarterbacks who run less often',
        'RB_RECEIVING':'running backs with larger receiving roles','RB_RUSH':'running backs used mainly for carries',
        'WR':'wide receivers','TE':'tight ends'}
    if reason.startswith('Usage subgroup evidence insufficient: '):
        key=reason.split(': ',1)[1]
        return 'Need more independent results for '+cohorts.get(key,key)
    if reason.startswith('Usage subgroup validation: '):
        key=reason.split(': ',1)[1]
        return 'Checks have not passed for '+cohorts.get(key,key)
    return {'Directional forecast bias':'Average estimates are systematically too high or too low',
        'Prediction range coverage':'Prediction ranges do not match observed uncertainty',
        'Yes probability-bin calibration':'Yes chances are inaccurate in some probability ranges',
        'No probability-bin calibration':'No chances are inaccurate in some probability ranges',
        'Yes probability check':'Yes chances need more evidence or better accuracy',
        'No probability check':'No chances need more evidence or better accuracy',
        'Yes probability evidence insufficient':'Need more independent Yes outcomes',
        'No probability evidence insufficient':'Need more independent No outcomes',
        'Too few independent games/player outcomes':'Not enough different games and player results',
        'Too few observed rare events/non-events':'Not enough scoring and non-scoring results'}.get(reason,reason)


class FootballResultsPage(QWidget):
    def __init__(self):
        super().__init__();layout=QVBoxLayout(self);layout.addWidget(label('Forecast results · players and games','BrandTitle'))
        self.notice=label('','Callout');layout.addWidget(self.notice)
        self.notice.setTextFormat(Qt.PlainText);self.notice.setWordWrap(True)
        row=QHBoxLayout();self.mode=QComboBox();self.mode.addItem('Future games — forecasts saved before kickoff','grades');self.mode.addItem('VPS player forecasts — saved before kickoff','linux-grades');self.mode.addItem('Historical model experiments','models')
        self.mode.addItem('Simulation checks — category and Yes / No','distribution-validation')
        self.mode.addItem('Simulation checks — separate historical holdout','distribution-holdout')
        self.mode.addItem('Suggested picks — frozen policy results','policy-grades')
        self.mode.addItem('New forecast experiments — historical comparison','challenger-development')
        self.mode.addItem('New forecast experiments — future-game results','challenger-grades')
        self.kind=QComboBox();self.kind.addItem('Players and games','all');self.kind.addItem('Player forecasts','player');self.kind.addItem('Game forecasts','game')
        row.addWidget(self.mode);row.addWidget(self.kind);reload=QPushButton('Reload results');reload.clicked.connect(self.update_snapshot);row.addWidget(reload);layout.addLayout(row)
        from forecast_research.catalog import PERIOD_NAMES,PROPS
        filters=QHBoxLayout();self.check_period=QComboBox();self.check_stat=QComboBox();self.check_position=QComboBox()
        for key,name in PERIOD_NAMES.items():self.check_period.addItem(name,key)
        self.check_period.addItem('All periods','all');self.check_stat.addItem('All prop categories','all')
        for key,prop in PROPS.items():self.check_stat.addItem(prop.name,key)
        self.check_position.addItem('All positions','all')
        for position in ['QB','RB','WR','TE']:self.check_position.addItem(position,position)
        for control in [self.check_period,self.check_stat,self.check_position]:
            control.setVisible(False);filters.addWidget(control);control.currentIndexChanged.connect(self.update_snapshot)
        layout.addLayout(filters)
        self.table=DataFrameTable();layout.addWidget(self.table,1)
        layout.addWidget(label('Your manually saved selections and their wins/losses are in Paper picks → My paper picks. Forecast error and practice profit are different measures.','Callout'))
        self.mode.currentIndexChanged.connect(self.update_snapshot);self.kind.currentIndexChanged.connect(self.update_snapshot)

    def update_snapshot(self,*_):
        self.notice.setToolTip('')
        rows=[];errors=[];storage_mode=self.mode.currentData();mode='grades' if storage_mode=='linux-grades' else storage_mode;linux_counts=''
        for control in [self.check_period,self.check_stat,self.check_position]:control.setVisible(mode in {'distribution-validation','distribution-holdout','challenger-development','challenger-grades'})
        self.check_period.setEnabled(not mode.startswith('challenger-'))
        self.kind.setEnabled(mode not in {'distribution-validation','distribution-holdout','policy-grades','challenger-development','challenger-grades'})
        if mode in {'challenger-development','challenger-grades'}:
            try:
                from forecast_research.pipeline import read
                from paper_experiments.published_results import read as published
                remote=published(LANE_ROOT,'shadow') if mode=='challenger-grades' else None
                linux_shadow=remote.get('linux_future_lineage') if remote is not None else None
                p,_=read(LANE_ROOT,mode) if remote is None else (LANE_ROOT/'data/paper-results' if remote.get('summary') else None,{})
                data=remote.get('summary',{'scores':[]}) if remote is not None else json.loads((p/'summary.json').read_text()) if p else {'scores':[]}
                names={'recent_baseline':'Recent usage baseline','specialist':'Position + workload','specialist_recent':'Position + workload · recent seasons'}
                comparison={}
                if mode=='challenger-grades' and remote is None:
                    rp,rm=read(LANE_ROOT,'challenger-review')
                    if rp and p:
                        from forecast_v2.evidence import digest
                        if rm.get('grade_manifest_sha256')==digest(p/'manifest.json'):
                            comparison={(r['model_identity'],r['arm'],r['position'],r['stat']):round(r['game_delta'],3)
                                for r in json.loads((rp/'summary.json').read_text())['paired'] if r['reference']=='archived_incumbent'}
                if remote is not None:
                    comparison={(r['model_identity'],r['arm'],r['position'],r['stat']):round(r['game_delta'],3) for r in remote.get('review',{}).get('paired',[]) if r['reference']=='archived_incumbent'}
                linux_grades=remote.get('linux_future_grades') if remote is not None else None
                if linux_grades:
                    from paper_experiments.shadow_grades import validate
                    validate(linux_grades)
                    data=dict(data,scores=[dict(r,_grade_origin='Original Windows') for r in data['scores']]+[dict(r,_grade_origin='Linux future lineage') for r in linux_grades['scores']])
                display=[]
                for r in data['scores']:
                    if r['population']!='established_usage':continue
                    if self.check_stat.currentData() not in {'all',r['stat']}:continue
                    if self.check_position.currentData() not in {'all',r['position']}:continue
                    display.append({'Category':plain(r['stat']),'Position':r['position'],'Model':names.get(r['arm'],r['arm']),
                        'Test period':r['fold'].replace('rolling_','Historical ').replace('prospective','Future games'),'Games':r['games'],'Players / games':r['n'],
                        'Average miss':round(r['mae'],2),'Average too high / low':round(r['bias'],2),
                        '80% range hit rate':f"{r['coverage80']:.0%}",'Probability error':round(r['threshold_brier'],3) if r['threshold_brier'] is not None else None,
                        'Change vs current model':comparison.get((r.get('model_identity'),r['arm'],r['position'],r['stat'])),
                        'Version':r.get('model_identity','')[:10],'Status':'Research only',**({'Lineage':r['_grade_origin']} if '_grade_origin' in r else {})})
                if mode=='challenger-development':
                    for r in display:
                        r.pop('Change vs current model');r.pop('Version')
                display.sort(key=lambda r:(-int(r['Test period'].split()[-1]) if r['Test period'].startswith('Historical ') else 0,
                    {'QB':0,'RB':1,'WR':2,'TE':3,'HB':4,'FB':5}.get(r['Position'],6),
                    {'Position + workload':0,'Position + workload · recent seasons':1,'Recent usage baseline':2}.get(r['Model'],3),r['Category']))
                self.table.set_frame(pd.DataFrame(display))
                pending=data.get('pending',0)
                self.notice.setText(('Historical experiments; these games helped develop the models. ' if mode=='challenger-development' else f'Only forecasts saved at least 15 minutes before kickoff count. {pending} forecast rows await results. ')
                    +'Full-game players with prior offensive usage in at least half of recorded games. Lower error is better. '
                    +('Change vs current model gives each matched game equal weight; negative means improvement. ' if mode=='challenger-grades' else '')
                    +'These experiments do not create recommendations or approve a model.')
                if remote is not None:self.notice.setText(self.notice.text()+' Private shadow status: '+remote['status'].replace('_',' ').lower()+'.')
                if not p and not linux_shadow:self.notice.setText('New forecast experiments have not been published yet. Existing model results remain in the other result views.')
                if linux_shadow:
                    from paper_experiments.shadow_summary import notice,details
                    linux_notice=notice(linux_shadow,remote['status'])
                    if linux_grades:linux_notice=linux_notice.replace('Grading pending genuine future outcomes; ','')
                    self.notice.setText((self.notice.text()+'\n\n' if p else '')+linux_notice)
                    self.notice.setToolTip(details(linux_shadow))
                if linux_grades:
                    from paper_experiments.shadow_grades import notice
                    self.notice.setText(self.notice.text()+'\n\n'+notice(linux_grades))
                    self.notice.setToolTip(self.notice.toolTip()+'\nGrade forecast set: '+linux_grades['forecast_set_sha256']+'\nOutcome context: '+linux_grades['context_manifest_sha256'])
            except Exception as exc:
                self.table.set_frame(pd.DataFrame());self.notice.setText('New experiment results unavailable: '+str(exc))
            return
        if mode=='policy-grades':
            try:
                from forecast_research.pipeline import read
                from paper_experiments.published_results import read as published
                remote=published(LANE_ROOT,'policy');game_remote=published(LANE_ROOT,'game-policy')
                if remote is None:
                    p,_=read(LANE_ROOT,mode);data=json.loads((p/'summary.json').read_text()) if p else {'scores':[]}
                else:data=remote.get('summary',{'scores':[]})
                if game_remote is None:
                    from game_research.store import read as game_read
                    gp,_=game_read(LANE_ROOT,mode)
                    if gp:data['scores']+=json.loads((gp/'summary.json').read_text())['scores']
                else:data['scores']+=game_remote.get('summary',{}).get('scores',[])
                self.table.set_frame(pd.DataFrame([{'Category':plain(r['prop_family']),'Side':r['side'].upper(),'Selected':r['selected'],
                    'Stat results':r['stat_settled'],'Win rate':f"{r['win_rate']:.1%}" if r['win_rate'] is not None else 'Pending',
                    'Probability error':round(r['brier'],3) if r['brier'] is not None else None,'Model version':r['model_identity'][:10],
                    'Profit evidence':'Unproven','Why':'Waiting for results' if not r['stat_settled'] else 'Needs enough independently verified results and contract costs'} for r in data['scores']]))
                self.notice.setText('Every saved suggestion board is tracked, including rejected candidates in its archive. Repeated refreshes count once. Stat wins and hypothetical returns do not establish verified fills, contract payouts or profitability.')
                if remote is not None or game_remote is not None:self.notice.setText(self.notice.text()+' Private job status: '+', '.join(r['component']+' '+r['status'].replace('_',' ').lower() for r in [remote,game_remote] if r is not None)+'.')
            except Exception as exc:self.notice.setText('Suggested-pick results unavailable: '+str(exc))
            return
        if mode in {'distribution-validation','distribution-holdout'}:
            try:
                from forecast_research.pipeline import read
                p,_=read(LANE_ROOT,mode)
                data=json.loads((p/'summary.json').read_text()) if p else {'slices':[]}
                data['slices']=[r for r in data['slices'] if
                    (self.check_period.currentData()=='all' or r.get('period','game')==self.check_period.currentData()) and
                    (self.check_stat.currentData()=='all' or r['stat']==self.check_stat.currentData()) and
                    (self.check_position.currentData()=='all' or r['position']==self.check_position.currentData())]
                from forecast_research.suggestion_holds import current,reason as hold_reason
                from forecast_research.catalog import PERIOD_NAMES
                holds,_=current(LANE_ROOT)
                self.table.set_frame(pd.DataFrame([{'Model':r['profile'].title(),'Category':plain(r['stat']),'Position':r['position'],'Period':PERIOD_NAMES.get(r.get('period','game'),r.get('period','game')),
                    'Result':('Quality hold' if hold_reason(holds,r['position'],r['stat']) else {'ACCURACY_AND_EVIDENCE':'Accuracy failed; more evidence also needed','ACCURACY_FAILED':'Accuracy checks failed','MORE_EVIDENCE_NEEDED':'More results needed','RESEARCH_CHECK_PASSED':'This research check passed'}.get(r.get('status'),'Research check passed' if r['experimental_screen_pass'] else 'Withheld')),
                    'Why':'; '.join([*[research_reason(x) for x in r['blockers']],*([hold_reason(holds,r['position'],r['stat'])] if hold_reason(holds,r['position'],r['stat']) else [])]),'Games':r['games'],
                    'Model average':round(r['prediction_mean'],2),'Actual average':round(r['actual_mean'],2),'Average over / under':round(r['bias'],2),
                    'Range coverage':f"{r['coverage80']:.0%}",'Expected range coverage':f"{r.get('expected_coverage',.8):.0%}",'Yes probability error':round(r['sides']['yes'].get('calibration_error',float('nan')),3),
                    'No probability error':round(r['sides']['no'].get('calibration_error',float('nan')),3)} for r in data['slices']]))
                self.table.setColumnWidth(5,320)
                self.notice.setText('Accuracy failures and missing evidence are shown separately. Suggestions require matching checks in BOTH historical holdout and current-season replay, plus any explicit quality hold to be released. Negative average error means estimates ran low. These are historical checks; new pregame forecasts still need future results.')
            except Exception as exc:self.notice.setText('Simulation checks unavailable: '+str(exc))
            return
        try:
            from forecast_research.pipeline import read
            p,m=read(LANE_ROOT,storage_mode)
            if p and self.kind.currentData() in {'all','player'}:
                name='summary.json' if mode=='grades' else 'development-evaluation.json'
                data=json.loads((p/name).read_text())
                if storage_mode=='linux-grades':linux_counts=f"{data.get('settled',0)} forecast rows have final observed outcomes; {data.get('pending',0)} await results. "
                scores=data.get('scores',[]) if mode=='grades' else [dict(r,profile=profile) for profile,items in data.items() for r in items]
                rows += [dict(Type='Player',**r) for r in scores]
        except Exception as exc:errors.append('Player results: '+str(exc))
        try:
            from game_research.store import read
            p,m=read(LANE_ROOT,storage_mode)
            if p and self.kind.currentData() in {'all','game'}:
                data=json.loads((p/('summary.json' if mode=='grades' else 'development-summary.json')).read_text())
                rows += [dict(Type='Game',**r) for r in data['scores']]
        except Exception as exc:errors.append('Game results: '+str(exc))
        display=[]
        for r in rows:
            common={'Type':r['Type'],'Period':r.get('period','Game / category period'),'Model':r.get('method',r.get('model',r.get('profile','Core'))),
                'Data model':r.get('profile',''),'Position':r.get('position',''),'Games':r.get('games',r.get('n_games')),
                'Rows':r.get('n'),'Approval':'Experimental','Model version':str(r.get('model_identity',''))[:12]}
            if r['Type']=='Game':
                for category,key in [('Winner probability','winner_brier'),('Spread / margin','margin_error'),('Total points','total_error')]:
                    display.append(dict(common,Category=category,**{'Average miss':r.get(key) if category!='Winner probability' else None,'Probability error':r.get(key) if category=='Winner probability' else None}))
            else:display.append(dict(common,Category=r.get('stat',r.get('prop_family','')),
                **{'Average miss':r.get('mae'),'Probability error':r.get('brier')}))
        frame=pd.DataFrame(display)
        self.table.set_frame(frame)
        self.notice.setText(('Future-game evidence only. New player and game model versions have no results until their first forecasted games finish. ' if mode=='grades' else 'Historical development evidence. These results do not approve a model. ')
            +('VPS published player archives only; earlier Windows results remain in the original view. '+linux_counts+'Unverified participation stays pending. ' if storage_mode=='linux-grades' else '')+'Lower error is better. Count independent games, not repeated forecasts or alternate lines.\n'+'\n'.join(errors))

    def unavailable(self,message):self.update_snapshot()
