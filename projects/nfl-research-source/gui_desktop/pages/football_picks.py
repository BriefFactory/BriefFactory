"""One suggestion surface for current player models and game models."""
import json
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QPushButton
from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import label
from gui_desktop.presentation import local_time,plain
from gui_desktop.widgets.dataframe_table import DataFrameTable


def player_candidate(row,context,stamp=None):
    stamp=stamp or pd.Timestamp.now(tz='UTC')
    return dict(row,kind='player',suggested_side=row['side'],suggested_price=row['price'],suggested_fee=row.get('fee_per_contract',.02),
        retrieved_at_utc=row['quote_observed_at_utc'],reason=row.get('explanation',''),suggestion_version='football-core-experimental',
        suggestion_snapshot=dict(built_at_utc=stamp.isoformat(),source_run=context.folder.name,selected=[row]))


class FootballSuggestionsPage(QWidget):
    practice_saved=Signal(dict)
    def __init__(self):
        super().__init__();self.rows=[];self.player_context=None
        layout=QVBoxLayout(self);layout.addWidget(label('Suggested picks','BrandTitle'))
        layout.addWidget(label('Practice ideas only. Player picks use Core; game picks use Reference. Compare Enhanced in Players.'))
        row=QHBoxLayout();self.day=QComboBox();self.kind=QComboBox();self.window=QComboBox()
        for text,key in [('Players and games','all'),('Player props','player'),('Game markets','game')]:self.kind.addItem(text,key)
        for text,key in [('All kickoff windows','all'),('1 PM','early'),('4:05 / 4:25 PM','late'),('Night football','night')]:self.window.addItem(text,key)
        self.reload=QPushButton('Refresh prices');self.reload.clicked.connect(self.refresh_prices)
        from gui_desktop.widgets.quote_refresh import QuoteRefresh
        self.quote_refresh=QuoteRefresh(self);self.quote_refresh.completed.connect(self.prices_done)
        for w in [self.day,self.kind,self.window,self.reload]:row.addWidget(w)
        layout.addLayout(row);self.status=label('','Callout');layout.addWidget(self.status)
        sorting=QHBoxLayout();sorting.addStretch();sorting.addWidget(label('Sort by'));self.sort=QComboBox()
        for text,key in [('Largest model edge','edge'),('Game / matchup','game'),('Kickoff time','kickoff'),('Highest chance for selected side','chance'),('Player / team A–Z','name')]:self.sort.addItem(text,key)
        sorting.addWidget(self.sort);layout.addLayout(sorting);self.sort.currentIndexChanged.connect(self.render)
        self.table=DataFrameTable();layout.addWidget(self.table,1);self.table.doubleClicked.connect(self.save_selected)
        self.save=QPushButton('Add selected paper pick');self.save.setObjectName('PrimaryButton');self.save.clicked.connect(self.save_selected);layout.addWidget(self.save)
        from gui_desktop.widgets.disclosure import Disclosure
        self.checks=Disclosure('Why picks are included or missing');self.check_text=label('')
        self.checks.content.addWidget(self.check_text);layout.addWidget(self.checks)
        for w in [self.day,self.kind,self.window]:w.currentIndexChanged.connect(self.render)

    def update_snapshot(self,*_):
        paths=['football-research/forecasts','football-research/suggestions','football-research/suggestion-holds','market-evidence','game-research/forecasts','game-research/suggestions']
        token=tuple((LANE_ROOT/'data'/p/'latest.json').stat().st_mtime_ns if (LANE_ROOT/'data'/p/'latest.json').exists() else 0 for p in paths)
        if token==getattr(self,'_token',None):self.render();return
        self._token=token;dates=set();self.errors=[];self.boards={'player':[],'game':[]}
        try:
            from forecast_research.journal import load_context
            from forecast_research.pipeline import read
            self.player_context=load_context(LANE_ROOT)
            for hold in self.player_context.manifest.get('active_suggestion_holds',[]):
                self.errors.append('Research hold: '+hold['reason'])
            validation=self.player_context.manifest.get('suggestion_validation',{})
            if not validation.get('eligible_categories'):
                self.errors.append('Player suggestions withheld: final workload/distribution checks have not passed. Projections and your saved picks remain available.')
            else:
                self.errors.append(f"Player suggestions use only the {len(validation.get('eligible_slices',[]))} category/position groups that passed research checks. See Results → Simulation checks for withheld groups.")
            dates.update(pd.to_datetime(self.player_context.forecasts.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str))
            folder,meta=read(LANE_ROOT,'suggestions')
            if folder and meta.get('source_run')==self.player_context.folder.name:
                self.boards['player']=json.loads((folder/'boards.json').read_text())
            else:self.errors.append('Player suggestions are rebuilding. Refresh prices to update them.')
        except Exception as exc:self.player_context=None;self.errors.append('Players: '+str(exc))
        try:
            from game_research.journal import context
            from game_research.store import read
            from forecast_v2.evidence import digest
            forecasts,_,f,_=context(LANE_ROOT);dates.update(pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str))
            folder,meta=read(LANE_ROOT,'suggestions')
            if folder and meta.get('forecast_manifest_sha256')==digest(forecasts/'manifest.json'):
                self.boards['game']=json.loads((folder/'boards.json').read_text())
            else:self.errors.append('Game suggestions are rebuilding. Refresh prices to update them.')
        except Exception as exc:self.errors.append('Games: '+str(exc))
        old=self.day.currentData();self.day.blockSignals(True);self.day.clear();today=str(pd.Timestamp.now(tz='America/New_York').date())
        for day in sorted(d for d in dates if d>=today):self.day.addItem(day,day)
        self.day.setCurrentIndex(max(0,self.day.findData(old)));self.day.blockSignals(False);self.render()

    def render(self,*_):
        index=self.table.currentIndex().row()
        def key(r):return (r.get('forecast_id'),r.get('ticker',r.get('market_ticker')),r.get('side'))
        selected_key=key(self.rows[index]) if 0<=index<len(self.rows) else None
        self.rows=[];day=self.day.currentData()
        if not day:return
        errors=list(getattr(self,'errors',[]));stamp=pd.Timestamp.now(tz='UTC')
        if self.kind.currentData() in {'all','player'} and self.player_context:
            try:
                from gui_desktop.presentation import starter_rows
                rows=[r for b in self.boards['player'] if b['day']==day and (self.window.currentData()=='all' or b['window']==self.window.currentData()) for r in b['selected']]
                rows=starter_rows(pd.DataFrame(rows),stamp).to_dict('records') if rows else []
                from forecast_research.suggestion_holds import current,reason
                holds,_=current(LANE_ROOT)
                rows=[r for r in rows if not reason(holds,r['position'],r['stat'])]
                for r in rows:
                    # Expired observations remain review ideas; never described as fresh recommendations.
                    r=player_candidate(r,self.player_context,stamp)
                    self.rows.append(r)
            except Exception as exc:errors.append('Players: '+str(exc))
        if self.kind.currentData() in {'all','game'}:
            try:
                from paper_experiments.suggestions import window_for
                from forecast_research.suggestion_holds import current,reason
                held=reason(current(LANE_ROOT)[0],'GAME','*')
                for r in [r for b in self.boards['game'] if b['day']==day for r in b['selected']]:
                    if held:continue
                    if self.window.currentData()=='all' or window_for(r['kickoff_utc'])==self.window.currentData():self.rows.append(dict(r,kind='game'))
            except Exception as exc:errors.append('Games: '+str(exc))
        self.rows=[r for r in self.rows if pd.Timestamp(r['kickoff_utc'])>stamp and stamp-pd.Timestamp(r['as_of_utc'])<=pd.Timedelta(hours=30)]
        for r in self.rows:
            observed=pd.Timestamp(r.get('quote_observed_at_utc',r.get('observed_at_utc')))
            fresh=stamp-pd.Timedelta(minutes=5)<=observed<=stamp
            r['price_status']='Fresh' if fresh else 'Expired — outcome-only practice'
            if r['kind']=='game':r['suggested']=bool(r.get('suggested') and fresh)
        # Shared game concentration cap across both kinds; no forced pick count or position mix.
        self.rows.sort(key=lambda r:-r['edge']);selected=[];counts={}
        for r in self.rows:
            if counts.get(r['game_id'],0)>=3:continue
            counts[r['game_id']]=counts.get(r['game_id'],0)+1;selected.append(r)
        self.rows=selected
        order=self.sort.currentData()
        if order=='game':self.rows.sort(key=lambda r:(r['game_id'],r.get('display_name',''),-r['edge']))
        elif order=='kickoff':self.rows.sort(key=lambda r:(r['kickoff_utc'],-r['edge']))
        elif order=='chance':self.rows.sort(key=lambda r:-float(r.get('model_probability',r.get('probability',0))))
        elif order=='name':self.rows.sort(key=lambda r:r.get('display_name') or r.get('away_team',''))
        if not self.rows:
            from collections import Counter
            for kind,title in [('player','Player props'),('game','Game markets')]:
                if self.kind.currentData() not in {'all',kind}:continue
                reasons=Counter()
                for board in self.boards[kind]:
                    if board['day']!=day:continue
                    if kind=='player' and self.window.currentData()!='all' and board['window']!=self.window.currentData():continue
                    for candidate in board.get('universe',[]):
                        if kind=='game' and self.window.currentData()!='all':
                            from paper_experiments.suggestions import window_for
                            if window_for(candidate['kickoff_utc'])!=self.window.currentData():continue
                        explanation=candidate.get('reason')
                        if explanation and explanation!='Selected':reasons[explanation]+=1
                if reasons:
                    errors.append(title+' — saved board exclusion reasons: '+ '; '.join(f'{reason} ({count} checked options)' for reason,count in reasons.most_common(3)))
        from gui_desktop.market_comparison import win_condition
        from gui_desktop.game_lines import display_line
        records=[]
        for r in self.rows:
            if r['kind']=='player':
                pick=plain(r['prop_family'])+' · '+win_condition(r['prop_family'],'BUY_'+r['side'].upper(),r['market_line'],r.get('comparator','at_least'))
                estimate=str(round(r['predicted_mean'],1))
            else:
                team=r[r.get('team_side','home')+'_team']
                pick=(team+' wins' if r['category']=='winner' else team+' margin' if r['category']=='spread' else 'Game total')+' · '+r['side'].title()
                estimate=f"{r['model_probability']:.0%} chance" if r['category']=='winner' else str(round(r['model_total'] if r['category']=='total' else r['model_margin']*(1 if r.get('team_side')=='home' else -1),1))
            records.append({'Player / game':r.get('display_name') if r['kind']=='player' else r['away_team']+' at '+r['home_team'],
                'Practice pick':pick,'Model estimate':estimate,'Market line':display_line(r) if r['kind']=='game' else r['market_line'],
                'Price':f"{r['price']*100:.1f}¢",'Price status':'Fresh' if r['price_status']=='Fresh' else 'Refresh needed','Kickoff':local_time(r['kickoff_utc'])})
        frame=pd.DataFrame(records)
        if not self.table.current_frame().equals(frame):self.table.set_frame(frame)
        for i,width in enumerate([175,270,125,100,80,130,210]):
            if i<len(frame.columns):self.table.setColumnWidth(i,width)
        stale=sum(r['price_status']!='Fresh' for r in self.rows)
        self.save.setEnabled(bool(self.rows));self.status.setText(f'{len(self.rows)} practice ideas. Select a row, then Add selected paper pick.' if self.rows else 'No qualifying ideas for these filters. You can create your own practice pick from Players or Games.')
        if stale:self.status.setText(self.status.text()+f' {stale} prices need refreshing before priced practice.')
        self.check_text.setText('\n\n'.join(errors) or 'All displayed ideas passed the current experimental screen. No model is approved.')
        if self.rows:self.table.selectRow(next((i for i,r in enumerate(self.rows) if key(r)==selected_key),0))

    def save_selected(self,*_):
        ix=self.table.currentIndex().row()
        if not 0<=ix<len(self.rows):return
        r=self.rows[ix]
        if r['kind']=='game':
            from .games import GameTicket
            dialog=GameTicket(r,self)
        else:
            from .practice import PracticeTicket
            dialog=PracticeTicket(self.player_context,r,self)
        dialog.exec()
        if dialog.saved_entry:self.practice_saved.emit(dialog.saved_entry)

    def unavailable(self,message):
        # Independent new-model sources may still be usable if the legacy desk failed.
        self.update_snapshot()

    def refresh_prices(self):
        self.reload.setEnabled(False);self.status.setText('Capturing player and game prices. Existing forecasts remain frozen.');self.quote_refresh.refresh()

    def prices_done(self,ok):
        self.reload.setEnabled(True);self.update_snapshot()
        if not ok:self.status.setText(self.status.text()+'\nPrice capture did not finish. Unpriced practice remains available.')
