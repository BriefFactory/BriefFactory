"""Native player research: evidence, distributions and a direct practice action."""
import json
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt,QProcess,QDate,QCoreApplication,Signal
from PySide6.QtGui import QColor,QPainter,QPen
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QPushButton,
    QDoubleSpinBox,QTabWidget,QSplitter,QCheckBox,QDateEdit)
from gui_desktop.pages.daily import label
from gui_desktop.paths import LANE_ROOT,ensure_gui_path
from gui_desktop.widgets.dataframe_table import DataFrameTable
from gui_desktop.presentation import starter_rows,availability,local_time,number,BINARY,plain

class HistoryChart(QWidget):
    def __init__(self):
        super().__init__();self.values=[];self.line=None;self.setMinimumHeight(160)
    def set_values(self,values,line):
        self.values=list(values);self.line=line;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing)
        if not self.values:
            p.setPen(QColor('#91a8be'));p.drawText(self.rect(),Qt.AlignCenter,'No confirmed outcomes for these filters');return
        lo=min(0,min(self.values),self.line or 0);hi=max(1,max(self.values),self.line or 0)
        def y(v):return int(15+(hi-v)/(hi-lo)*(self.height()-35))
        width=max(3,(self.width()-40)/len(self.values))
        for i,v in enumerate(self.values):
            p.setBrush(QColor('#31cdbb' if self.line is None or v>=self.line else '#7695b5'));p.setPen(Qt.NoPen)
            p.drawRect(int(20+i*width),min(y(0),y(v)),max(2,int(width-7)),max(2,abs(y(v)-y(0))))
            p.setPen(QColor('#dce9f5'));p.drawText(int(20+i*width),max(13,y(v)-3),f'{v:.0f}')
        if self.line is not None:
            p.setPen(QPen(QColor('#ffce60'),1,Qt.DashLine));p.drawLine(15,y(self.line),self.width()-10,y(self.line))

class ZoneChart(QWidget):
    def __init__(self):
        super().__init__();self.frame=pd.DataFrame();self.setMinimumHeight(220)
    def set_frame(self,frame):self.frame=frame;self.update()
    def paintEvent(self,event):
        p=QPainter(self);p.setPen(QColor('#dce9f5'))
        if self.frame.empty:p.drawText(self.rect(),Qt.AlignCenter,'No field-location evidence for this filter');return
        depths=list(dict.fromkeys(self.frame.depth.astype(str)));locations=['left','middle','right']
        field_order=['20+ yards','10–19 yards','0–9 yards','Behind line']
        if set(depths).issubset(field_order):depths=[d for d in field_order if d in depths]
        total=max(float(self.frame.targets.sum()),1);w=(self.width()-30)/3;h=(self.height()-30)/max(len(depths),1)
        maximum=max(float(self.frame.targets.max())/total,.01)
        for y,depth in enumerate(depths):
            for x,location in enumerate(locations):
                rows=self.frame.loc[self.frame.depth.astype(str).eq(depth)&self.frame.location.eq(location)]
                count=float(rows.targets.sum());share=count/total
                strength=share/maximum
                p.fillRect(int(15+x*w),int(15+y*h),int(w-5),int(h-5),QColor(20,int(55+180*strength),int(65+130*strength)))
                p.setPen(QColor('#082524' if strength>.6 else '#dce9f5'))
                p.drawText(int(23+x*w),int(35+y*h),f'{location.title()} · {depth}')
                p.drawText(int(23+x*w),int(54+y*h),f'{count:g} opportunities · {share:.0%}')

class ResearchPage(QWidget):
    pick_saved=Signal(dict)
    def __init__(self):
        super().__init__();ensure_gui_path()
        from forecast_research.catalog import PROPS,PERIOD_NAMES
        self.ctx=None;self.wide=pd.DataFrame();self.zone_data=pd.DataFrame();self.current=None;self.cache=None
        from gui_desktop.widgets.disclosure import Disclosure,SectionTabs
        layout=QVBoxLayout(self);layout.addWidget(label('Player deep dive','BrandTitle'))
        self.notice=label('Loading football research…','Callout');layout.addWidget(self.notice)
        browse=QHBoxLayout()
        self.browse_day=QComboBox();self.browse_day.setAccessibleName('Browse players by game date')
        for title,key in [('Upcoming games','upcoming'),('Today','today'),('Tomorrow','tomorrow'),('All saved games','all')]:self.browse_day.addItem(title,key)
        self.team_filter=QComboBox();self.team_filter.addItem('All teams',None);self.team_filter.setAccessibleName('Browse players by team')
        self.position_filter=QComboBox();self.position_filter.setAccessibleName('Browse players by position')
        for title,key in [('All positions',None),('QB · Quarterbacks','QB'),('RB · Running backs','RB'),('WR · Wide receivers','WR'),('TE · Tight ends','TE'),('FB · Fullbacks','FB'),('HB · Halfbacks','HB')]:self.position_filter.addItem(title,key)
        self.role_filter=QComboBox();self.role_filter.addItem('Listed starters',True);self.role_filter.addItem('All roles — research',False)
        self.role_filter.setAccessibleName('Browse players by starting role')
        self.player_sort=QComboBox();self.player_sort.setAccessibleName('Sort research players')
        for title,key in [('Sort: name A–Z','name'),('Sort: team','team'),('Sort: position','position'),('Sort: kickoff time','kickoff'),('Sort: highest projection','estimate'),('Sort: lowest projection','lowest'),('Sort: game','game')]:self.player_sort.addItem(title,key)
        self.reset_browse=QPushButton('Reset browse filters');self.reset_browse.clicked.connect(self.reset_player_filters)
        for widget in [self.browse_day,self.team_filter,self.position_filter,self.reset_browse]:browse.addWidget(widget)
        layout.addLayout(browse)
        self.player_count=label('Use team, position and prop to narrow the player dropdown. Typing a name is optional.');layout.addWidget(self.player_count)
        row=QHBoxLayout();self.player=QComboBox();self.player.setEditable(True);self.player.setInsertPolicy(QComboBox.NoInsert)
        self.player.setAccessibleName('Choose research player and game');self.player.setMinimumWidth(240);self.player.setMaxVisibleItems(18)
        self.player.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon);self.player.setMinimumContentsLength(26)
        self.player.setToolTip('Open the dropdown to browse the filtered players; typing a name is optional.')
        self.stat=QComboBox();self.stat.setAccessibleName('Research statistic')
        for s,spec in PROPS.items():self.stat.addItem(spec.name,s)
        self.period=QComboBox();self.period.setAccessibleName('Research game period')
        for s,n in PERIOD_NAMES.items():self.period.addItem(n,s)
        self.profile=QComboBox();self.profile.addItem('Core data model','core');self.profile.addItem('Enhanced data model','enhanced')
        self.profile.setToolTip('Enhanced adds public charting and tracking features. More inputs do not establish better predictions; compare validated results.')
        for w in [self.player,self.stat,self.period,self.profile]:row.addWidget(w)
        layout.addLayout(row)
        self.research_options=Disclosure('History filters and what-if tools')
        options=self.research_options.content
        extra=QHBoxLayout();extra.addWidget(self.role_filter);extra.addWidget(self.player_sort);options.addLayout(extra)
        row=QHBoxLayout();self.sample=QComboBox()
        for name,n in [('Last 10 games',10),('Last 5 games',5),('Current season',0),('Previous season',-1),('All history',999),('Head-to-head',-2),('Home games',-3),('Away games',-4)]:self.sample.addItem(name,n)
        self.line=QDoubleSpinBox();self.line.setRange(-1000,10000);self.line.setDecimals(1);self.line.setAccessibleName('Comparison line')
        self.line_known=QCheckBox('Compare with this line');self.line_known.setToolTip('An entered line is your research assumption unless a source quote is displayed.')
        self.refresh_button=QPushButton('Refresh research data');self.refresh_button.clicked.connect(self.run_refresh)
        self.pick=QPushButton('Place paper pick');self.pick.clicked.connect(self.place_pick)
        for w in [self.sample,self.line_known,self.line]:row.addWidget(w)
        options.addLayout(row)
        row=QHBoxLayout();self.day=QDateEdit(QDate.currentDate());self.day.setCalendarPopup(True);self.day.setAccessibleName('Suggested picks date')
        self.window=QComboBox()
        for name,key in [('All kickoff windows','all'),('1 PM games','early'),('4:05 / 4:25 PM games','late'),('Night football','night')]:self.window.addItem(name,key)
        self.prices=QPushButton('Refresh prices only');self.suggestion_pick=QPushButton('Place selected suggested pick')
        self.absence=QPushButton('What if this player sits?');self.absence.clicked.connect(self.run_absence)
        for w in [self.absence,self.refresh_button]:row.addWidget(w)
        options.addLayout(row)
        # Shortlists belong on Paper picks; keep the old controls only with their view.
        self.day.hide();self.window.hide();self.suggestion_pick.hide()
        actions=QHBoxLayout();self.pick.setObjectName('PrimaryButton');actions.addWidget(self.pick);actions.addWidget(self.prices);actions.addStretch()
        layout.addLayout(actions);layout.addWidget(self.research_options)
        self.summary=label('','Callout');layout.addWidget(self.summary)
        self.tabs=SectionTabs();layout.addWidget(self.tabs.selector);layout.addWidget(self.tabs,1);self.tables={}
        history=QWidget();hl=QVBoxLayout(history);self.chart=HistoryChart();hl.addWidget(self.chart)
        self.history_table=DataFrameTable();hl.addWidget(self.history_table);self.tabs.addTab(history,'Game history')
        for name in ['Workload','Efficiency','Opponent','Field zones','Red zone','Similar players','Insights','Market history','Data status','Forecast results','Suggested picks']:
            table=DataFrameTable();self.tables[name]=table
            if name=='Field zones':
                pane=QWidget();box=QVBoxLayout(pane);self.zone_chart=ZoneChart();box.addWidget(self.zone_chart);box.addWidget(table);self.tabs.addTab(pane,name)
            elif name!='Suggested picks':self.tabs.addTab(table,name)
        self.tables['Remaining season']=DataFrameTable();self.tabs.addTab(self.tables['Remaining season'],'Remaining season')
        self.tables['Weather']=DataFrameTable();self.tabs.addTab(self.tables['Weather'],'Weather')
        self.tables['Absence scenario']=DataFrameTable();scenario=QWidget();scenario_layout=QVBoxLayout(scenario)
        self.scenario_note=label('Choose a player, then use “What if this player sits?” to compare a hypothetical absence.','Callout')
        scenario_layout.addWidget(self.scenario_note);scenario_layout.addWidget(self.tables['Absence scenario']);self.tabs.addTab(scenario,'Absence scenario')
        self.tables['Suggested picks'].doubleClicked.connect(self.open_suggestion)
        self.suggestion_pick.clicked.connect(lambda:self.open_suggestion(self.tables['Suggested picks'].currentIndex()))
        self.day.dateChanged.connect(self.refresh_suggestions);self.window.currentIndexChanged.connect(self.refresh_suggestions)
        from gui_desktop.widgets.quote_refresh import QuoteRefresh
        self.quote_refresh=QuoteRefresh(self);self.prices.clicked.connect(self.quote_refresh.refresh)
        self.quote_refresh.completed.connect(lambda ok:self.update_snapshot())
        self.process=QProcess(self);self.process.setWorkingDirectory(str(LANE_ROOT))
        self.process.finished.connect(self.refreshed)
        QCoreApplication.instance().aboutToQuit.connect(self.stop)
        self.process.readyReadStandardOutput.connect(lambda:self.notice.setText(bytes(self.process.readAllStandardOutput()).decode(errors='replace')[-500:]))
        self.process.readyReadStandardError.connect(lambda:self.notice.setText(bytes(self.process.readAllStandardError()).decode(errors='replace')[-500:]))
        for w in [self.player,self.sample]:w.currentIndexChanged.connect(self.render)
        self.player.currentIndexChanged.connect(lambda *_:self.player.lineEdit().setCursorPosition(0))
        for w in [self.stat,self.period,self.profile,self.browse_day,self.team_filter,self.role_filter,self.player_sort]:w.currentIndexChanged.connect(self.refresh_player_options)
        self.position_filter.currentIndexChanged.connect(self.position_changed)
        self.line.valueChanged.connect(self.render);self.line_known.toggled.connect(self.render)

    def unavailable(self,message):self.notice.setText(message)

    def position_changed(self,*_):
        from forecast_research.catalog import PROPS
        position=self.position_filter.currentData();old=self.stat.currentData()
        self.stat.blockSignals(True);self.stat.clear()
        for stat,spec in PROPS.items():
            if position is None or position in spec.positions:self.stat.addItem(spec.name,stat)
        preferred=old if self.stat.findData(old)>=0 else ('rushing_yards' if position in {'RB','HB','FB'} else 'receiving_yards' if position in {'WR','TE'} else 'passing_yards')
        self.stat.setCurrentIndex(max(0,self.stat.findData(preferred)));self.stat.blockSignals(False)
        self.refresh_player_options()

    def reset_player_filters(self):
        for widget in [self.browse_day,self.team_filter,self.position_filter,self.role_filter,self.player_sort]:
            widget.blockSignals(True);widget.setCurrentIndex(0);widget.blockSignals(False)
        self.position_changed()

    def refresh_player_options(self,*_):
        if self.ctx is None:return
        from gui_desktop.research_browse import player_options
        old=(self.player.currentData(),self.player.currentData(Qt.UserRole+1))
        rows=player_options(self.ctx.forecasts,stat=self.stat.currentData(),period=self.period.currentData(),
            profile=self.profile.currentData(),day=self.browse_day.currentData(),team=self.team_filter.currentData(),
            position=self.position_filter.currentData(),starters=self.role_filter.currentData(),order=self.player_sort.currentData())
        self.player.blockSignals(True);self.player.clear();selected=-1
        for r in rows.to_dict('records'):
            text=f"{r['display_name']} · {r['position']} · {r['team']} vs {r['opponent']} · {local_time(r['kickoff_utc'])}"
            if self.player_sort.currentData()=='estimate':text+=f" · Estimate {number(r['predicted_mean'],r['prop_family'])}"
            self.player.addItem(text,r['player_id']);index=self.player.count()-1
            self.player.setItemData(index,r['game_id'],Qt.UserRole+1)
            if (r['player_id'],r['game_id'])==old:selected=index
        self.player.setCurrentIndex(selected if selected>=0 else (0 if len(rows) else -1))
        self.player.lineEdit().setCursorPosition(0)
        self.player.blockSignals(False);self.player.setEnabled(bool(len(rows)))
        self.player_count.setText(f'{len(rows)} matching player/game projections · Open the player dropdown below. Typing is optional.' if len(rows)
            else 'No players match this team, position, prop and date. Change a filter or use Reset browse filters.')
        self.render()

    def update_snapshot(self,snapshot=None):
        from forecast_research.pipeline import read
        from forecast_research.journal import load_context,suggestions
        try:
            cf,cm=read(LANE_ROOT,'context');ff,fm=read(LANE_ROOT,'forecasts')
            if cf is None or ff is None:
                self.notice.setText('The new research build is not published yet. Existing projections and paper picks remain available.');self.pick.setEnabled(False);return
            token=(str(cf),str(ff))
            if token!=self.cache:
                self.ctx=load_context(LANE_ROOT);self.wide=pd.read_parquet(cf/'player-periods.parquet');self.zone_data=pd.read_parquet(cf/'zones.parquet')
                self.feature_data=pd.read_parquet(ff/'features.parquet')
                vf,vm=read(LANE_ROOT,'views')
                from forecast_v2.evidence import digest
                if vf and vm.get('context_manifest_sha256')==digest(cf/'manifest.json'):self.zone_data=pd.read_parquet(vf/'zones.parquet')
                self.cache=token;team=self.team_filter.currentData();self.team_filter.blockSignals(True);self.team_filter.clear()
                self.team_filter.addItem('All teams',None)
                for value in sorted(self.ctx.forecasts.team.dropna().unique()):self.team_filter.addItem(value,value)
                self.team_filter.setCurrentIndex(max(0,self.team_filter.findData(team)));self.team_filter.blockSignals(False)
                health=json.loads((cf/'source-health.json').read_text());latest=health[max(health,key=int)]
                self.tables['Data status'].set_frame(pd.DataFrame([{'Source':k,'Status':v['status'],'Last observed':v.get('observed_at_utc'),
                    'Rows':v.get('rows'),'Population':'Provider-qualified players only' if v.get('qualified_population') else 'Published source population',
                    'Missing games':', '.join(v.get('missing_games',[])), 'Unidentified rows':v.get('quarantined_identity_rows',0)} for k,v in latest['assets'].items()]))
                gf,_=read(LANE_ROOT,'grades')
                self.tables['Forecast results'].set_frame(pd.DataFrame(json.loads((gf/'summary.json').read_text())['scores']) if gf else pd.DataFrame())
            else:self.ctx=load_context(LANE_ROOT)
            self.notice.setText('Experimental football models · '+local_time(fm['as_of_utc'])+' · outcomes tracked separately from prices. Models are not promoted.')
            af,am=read(LANE_ROOT,'scenarios')
            if af:
                self.tables['Absence scenario'].set_frame(pd.read_parquet(af/'absence.parquet'))
                self.tables['Absence scenario'].setToolTip(am['assumption'])
                name=self.ctx.forecasts.loc[self.ctx.forecasts.player_id.eq(am['absent_player_id']),'display_name']
                self.scenario_note.setText(f"What-if only: {name.iloc[0] if len(name) else 'the selected player'} does not play. Current forecasts and saved picks are unchanged.")
            self.refresh_player_options()
        except (OSError,ValueError,KeyError) as exc:
            self.notice.setText('Research unavailable: '+str(exc));self.pick.setEnabled(False)

    def refresh_suggestions(self,*_):
        if self.ctx is None:return
        from forecast_research.journal import suggestions
        self.suggestion_rows=suggestions(self.ctx,self.day.date().toString('yyyy-MM-dd'),self.window.currentData(),pd.Timestamp.now(tz='UTC'))
        self.tables['Suggested picks'].set_frame(pd.DataFrame([{'Player':r['display_name'],'Prop':r['stat'],'Line':r['market_line'],
            'Model estimate':number(r['predicted_mean'],r['prop_family']),'Side':r['side'],'Probability':f"{r['probability']:.0%}",
            'Price':f"{r['price']*100:g} cents",'Price status':r['price_status'],'Action':'Select row → Place selected suggested pick'} for r in self.suggestion_rows]))
        self.suggestion_pick.setEnabled(bool(self.suggestion_rows))
        if not self.suggestion_rows:
            self.tables['Suggested picks'].set_frame(pd.DataFrame([{'Why no suggestions':'No eligible starter/contract/price combination passes this experimental screen for the chosen date and window.',
                'Next step':'Try another window or refresh prices. You can record your own unpriced prediction from the player view.'}]))

    def render(self,*_):
        if self.ctx is None:return
        from forecast_research.journal import probability
        stat=self.stat.currentData();period=self.period.currentData();pid=self.player.currentData()
        f=self.ctx.forecasts
        hit=f.loc[f.player_id.eq(pid)&f.stat.eq(stat)&f.period.eq(period)&f.profile.eq(self.profile.currentData())]
        game=self.player.currentData(Qt.UserRole+1)
        if game is not None:hit=hit.loc[hit.game_id.eq(game)]
        self.current=None if hit.empty else hit.iloc[0].to_dict();self.pick.setEnabled(self.current is not None and not starter_rows(hit).empty)
        self.absence.setEnabled(self.current is not None)
        if self.current is None:
            self.market_candidate=None
            self.summary.setText('No player projection matches the selected filters. Change the team, position, prop or date above.');self.chart.set_values([],None)
            for name in ['Workload','Efficiency','Opponent','Field zones','Red zone','Similar players','Insights','Market history']:self.tables[name].set_frame(pd.DataFrame())
            self.zone_chart.set_frame(pd.DataFrame());self.history_table.set_frame(pd.DataFrame());return
        r=self.current;line=self.line.value() if self.line_known.isChecked() else None
        from paper_experiments.suggestions import contract_matches,comparator
        from forecast_research.journal import market_history
        quotes=market_history(LANE_ROOT,r)
        matched=self.ctx.quotes
        matched=matched.loc[matched.player_id.eq(pid)&matched.prop_family.eq(r['prop_family'])] if not matched.empty else matched
        valid=[q for q in matched.to_dict('records') if contract_matches(r,q) and comparator(q)]
        valid.sort(key=lambda q:abs(float(q['market_line'])-r['predicted_mean']))
        self.market_candidate=valid[0] if valid else None
        market='Market line unavailable · you can still record a prediction with your own line'
        if self.market_candidate:
            q=self.market_candidate;stamp=pd.to_datetime(q.get('retrieved_at_utc'),utc=True,errors='coerce')
            fresh=pd.notna(stamp) and pd.Timestamp.now(tz='UTC')-pd.Timedelta(minutes=5)<=stamp<=pd.Timestamp.now(tz='UTC')
            from gui_desktop.market_comparison import price
            market=f"{q['venue']} line {q['market_line']:g} · Yes {price(q.get('yes_ask'))} / No {price(q.get('no_ask'))} · {'Fresh' if fresh else 'Expired — refresh prices'}"
            if line is None:line=float(q['market_line'])
        rule=comparator(self.market_candidate) if self.market_candidate and not self.line_known.isChecked() else 'at_least'
        condition='reaching' if rule=='at_least' else 'exceeding'
        probability_text='' if line is None else f" · Chance of {condition} {line:g}: {probability(self.ctx,r,line,rule):.0%}"
        self.summary.setText(f"{r['display_name']} · {r['team']} vs {r['opponent']} · {local_time(r['kickoff_utc'])}\n"
            f"Model estimate {number(r['predicted_mean'],r['prop_family'])} · Median {r['p50']:.1f} · Estimated 80% range {r['p10']:.1f}–{r['p90']:.1f}{probability_text}\n{market}\n{availability(r)} · Missing advanced history: {r.get('enhanced_missing_fraction',0):.0%}")
        h=self.wide.loc[self.wide.player_id.eq(pid)&self.wide.period.eq(period)&self.wide.kickoff_utc.lt(pd.Timestamp(r['as_of_utc']))].sort_values('kickoff_utc')
        h=h.loc[h.event_final]
        choice=self.sample.currentData()
        if choice==0:h=h.loc[h.season.eq(r['season'])]
        elif choice==-1:h=h.loc[h.season.eq(r['season']-1)]
        elif choice==-2:h=h.loc[h.opponent.eq(r['opponent'])]
        elif choice in {-3,-4}:h=h.loc[h.home.eq(int(choice==-3))]
        else:h=h.tail(choice)
        self.chart.set_values(h.loc[h.event_final & h.participation_flag.eq('PLAYED'),stat].tolist(),line)
        self.history_table.set_frame(h[['gameday','opponent',stat,'participation_flag']].rename(columns={'gameday':'Date','opponent':'Opponent',stat:'Result','participation_flag':'Participation'}))
        def stats_table(names):
            return pd.DataFrame([{'Statistic':n.replace('_',' ').capitalize(),'Mean':round(h[n].mean(),2),'Median':round(h[n].median(),2),'Games with data':int(h[n].notna().sum())} for n in names if n in h])
        self.tables['Workload'].set_frame(stats_table(['offense_pct','dropbacks','attempts','rushing_attempts','targets','receptions']))
        self.tables['Efficiency'].set_frame(stats_table(['avg_time_to_throw','completion_percentage_above_expectation','rushing_yards_after_contact_avg',
            'rushing_yards_before_contact_avg','rushing_broken_tackles','receiving_broken_tackles','avg_separation','avg_cushion','avg_yac_above_expectation','rush_yards_over_expected_per_att']))
        opponent=self.wide.loc[self.wide.opponent.eq(r['opponent'])&self.wide.period.eq(period)&self.wide.position.eq(r['position'])]
        self.tables['Opponent'].set_frame(opponent[['gameday','display_name','position',stat]].tail(30))
        role='passing' if stat.startswith(('pass','attempt','completion','interception','longest_completion')) else 'rushing' if stat.startswith(('rush','longest_rush')) else 'receiving'
        z=self.zone_data.loc[self.zone_data.player_id.eq(pid)&self.zone_data.game_id.isin(h.game_id)&self.zone_data.role.eq(role)]
        if 'period' in z:z=z.loc[z.period.eq(period)]
        elif period!='game':z=z.iloc[:0]
        z=z.groupby(['location','depth'],dropna=False)[['targets','catches','yards']].sum().reset_index()
        if len(z):z['Target share']=z.targets/z.targets.sum();z['Catch rate']=z.catches/z.targets
        self.zone_chart.set_frame(z)
        shown=z.copy()
        for c in ['Target share','Catch rate']:
            if c in shown:shown[c]=shown[c].map(lambda v:f'{v:.1%}')
        self.tables['Field zones'].set_frame(shown)
        sharecols=['rushing_attempts','targets','redzone_carries','inside10_carries','goal_line_carries','redzone_targets','inside10_targets','goal_line_targets','endzone_targets']
        team=self.wide.loc[self.wide.team.eq(r['team'])&self.wide.game_id.isin(h.game_id)&self.wide.period.eq(period)]
        shares=team.groupby('display_name')[sharecols].sum()
        for c in sharecols:shares[c+' share']=(shares[c]/max(shares[c].sum(),1)).round(3)
        self.tables['Red zone'].set_frame(shares.reset_index())
        # Similarity is based on pregame volume, never the current game's outcome.
        peers=f.loc[f.stat.eq(stat)&f.period.eq(period)&f.profile.eq(r['profile'])&f.position.eq(r['position'])].copy()
        cols=['lag_attempts','lag_targets','lag_rushing_attempts','share_targets','share_rushing_attempts']
        basis=self.feature_data.loc[self.feature_data.period.eq(period),['player_id','game_id']+cols]
        peers=peers.merge(basis,on=['player_id','game_id'],validate='one_to_one')
        reference=peers.loc[peers.player_id.eq(pid),cols].iloc[0]
        peers['Workload distance']=(((peers[cols]-reference)/peers[cols].std().replace(0,1))**2).sum(axis=1)**.5
        self.tables['Similar players'].set_frame(peers.loc[~peers.player_id.eq(pid)].sort_values('Workload distance')[['display_name','team','predicted_mean','Workload distance']].head(12))
        insights=[{'Observation':f'{len(h)} games in the selected filter. Historical results do not establish next-game probability.'},
            {'Observation':'Advanced provider metrics describe full-game performance; play-by-play counts and field zones follow the selected period.'}]
        if len(h):insights.append({'Observation':f"Average {h[stat].mean():.1f}; median {h[stat].median():.1f}."})
        if line is not None and len(h):insights.append({'Observation':f'{int(h[stat].ge(line).sum())} of {len(h)} historical results reached today’s comparison line {line:g}. These are not historical market wins.'})
        self.tables['Insights'].set_frame(pd.DataFrame(insights))
        self.tables['Market history'].set_frame(quotes[[c for c in ['venue','market_line','yes_ask','no_ask','retrieved_at_utc'] if c in quotes]])
        from forecast_research.pipeline import read
        sf,_=read(LANE_ROOT,'season')
        if sf:
            s=pd.read_parquet(sf/'season-forecasts.parquet');self.tables['Remaining season'].set_frame(s.loc[s.player_id.eq(pid)&s.prop_family.eq(stat)&s.profile.eq(r['profile']),['actual_to_date','remaining_games','availability_scenario','predicted_mean','p10','p90','scenario_note']])
        wf,_=read(LANE_ROOT,'weather')
        if wf:
            w=json.loads((wf/'weather.json').read_text());weather=[]
            for v in w:
                if v.get('game_id')!=r['game_id']:continue
                for hour in v.get('periods') or [{}]:
                    weather.append({'Time':local_time(hour.get('startTime')),'Status':v['status'],'Temperature':hour.get('temperature'),
                        'Unit':hour.get('temperatureUnit'),'Wind':hour.get('windSpeed'),'Direction':hour.get('windDirection'),
                        'Conditions':hour.get('shortForecast'),'Roof':v.get('roof'),'Model use':'Archived context only; not fitted yet'})
            self.tables['Weather'].set_frame(pd.DataFrame(weather))

    def place_pick(self):
        if not self.current:return
        from gui_desktop.pages.practice import PracticeTicket
        value=self.line.value() if self.line_known.isChecked() else (self.market_candidate or {}).get('market_line')
        r=dict(self.current,market_line=value,has_contract=False)
        dialog=PracticeTicket(self.ctx,r,self)
        if not dialog.binary and self.market_candidate and not self.line_known.isChecked():
            from paper_experiments.suggestions import comparator
            dialog.rule.setCurrentIndex(dialog.rule.findData(comparator(self.market_candidate)))
        dialog.exec()
        if dialog.saved_entry:
            self.notice.setText('Saved. Your pick is in Paper picks → My paper picks and will be graded automatically.');self.pick_saved.emit(dialog.saved_entry)

    def open_suggestion(self,index):
        if not 0<=index.row()<len(self.suggestion_rows):return
        r=self.suggestion_rows[index.row()];self.current=r
        from gui_desktop.pages.practice import PracticeTicket
        # Suggestions open outcome-only unless the user explicitly adds a scenario price.
        dialog=PracticeTicket(self.ctx,dict(r,suggested_side=None),self)
        dialog.side.setCurrentIndex(dialog.side.findData(r['side']))
        if not dialog.binary:dialog.rule.setCurrentIndex(dialog.rule.findData(r['comparator']))
        dialog.exec()
        if dialog.saved_entry:
            self.notice.setText('Saved practice pick. Open Paper picks → My paper picks for its receipt.');self.pick_saved.emit(dialog.saved_entry)

    def run_refresh(self):
        if self.process.state()!=QProcess.NotRunning:return
        self.refresh_button.setEnabled(False)
        self.process.start(str(LANE_ROOT/'.venv/Scripts/python.exe'),['-u',str(LANE_ROOT/'scripts/run_football_research.py'),'refresh'])
    def run_absence(self):
        if self.current is None or self.process.state()!=QProcess.NotRunning:return
        self.notice.setText('Calculating a what-if absence scenario. This does not change the current projections or saved picks.')
        self.process.start(str(LANE_ROOT/'.venv/Scripts/python.exe'),['-u',str(LANE_ROOT/'scripts/run_football_research.py'),'scenario','--player-id',self.current['player_id']])
        self.tabs.setCurrentWidget(self.tables['Absence scenario'].parentWidget())
    def refreshed(self,exit_code,*_):
        self.refresh_button.setEnabled(True)
        if exit_code==0:self.cache=None;self.update_snapshot()
        else:self.notice.setText('Research update failed. Previous complete research is preserved; see terminal diagnostics.')
    def stop(self):
        if self.process.state()!=QProcess.NotRunning:
            self.process.kill();self.process.waitForFinished(3000)
