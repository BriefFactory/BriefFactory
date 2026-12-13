"""Plain-language paper shortlists grouped by kickoff window."""
import pandas as pd
from PySide6.QtCore import Signal,QTimer
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QPushButton,QDoubleSpinBox
from gui_desktop.pages.daily import label
from gui_desktop.paths import LANE_ROOT
from gui_desktop.presentation import plain,local_time
from gui_desktop.market_comparison import comparison,win_condition
from gui_desktop.widgets.dataframe_table import DataFrameTable
from paper_experiments import core,suggestions,market_context
from gui_desktop.widgets.quote_refresh import QuoteRefresh


class SuggestionsPage(QWidget):
    practice_saved=Signal(dict)
    def __init__(self):
        super().__init__();self.context=None;self.rows=[]
        layout=QVBoxLayout(self)
        layout.addWidget(label('Suggested paper picks','BrandTitle'))
        layout.addWidget(label('Experimental starter shortlists from the combined model. These are practice ideas, not approved bets. '
            'No pick count or position mix is forced. Confirm active status before using a suggestion.','Callout'))
        controls=QHBoxLayout();self.day=QComboBox();self.window_filter=QComboBox()
        for key,name in suggestions.WINDOWS.items(): self.window_filter.addItem(name,key)
        self.fee=QDoubleSpinBox();self.fee.setRange(0,20);self.fee.setValue(2);self.fee.setSuffix(' cents assumed fee')
        self.fee.setToolTip('Research fee allowance per contract, not a verified venue fee.')
        controls.addWidget(self.day);controls.addWidget(self.window_filter);controls.addWidget(self.fee)
        self.refresh_button=QPushButton('Refresh prices only');self.refresh_button.clicked.connect(self.refresh_data)
        self.quote_refresh=QuoteRefresh(self);self.quote_refresh.completed.connect(self.prices_finished)
        controls.addWidget(self.refresh_button);layout.addLayout(controls)
        self.status=label('Loading saved model and market information.','Callout');layout.addWidget(self.status)
        self.tables={};self.group_rows={};self.save_buttons={}
        for group,title in [('regular','Regular props - up to 7'),('td','Anytime touchdown scorers - up to 5')]:
            layout.addWidget(label(title,'SectionTitle'))
            table=DataFrameTable();self.tables[group]=table;layout.addWidget(table,1)
            button=QPushButton('Save selected paper pick');button.setObjectName('PrimaryButton');button.setEnabled(False)
            button.clicked.connect(lambda checked=False,g=group:self.save_selected(g))
            table.selectionModel().selectionChanged.connect(lambda *args,g=group:self.selection(g))
            table.doubleClicked.connect(lambda *args,g=group:self.save_selected(g))
            layout.addWidget(button);self.save_buttons[group]=button
        self.detail=label('Click Place paper pick beside a player. Expired prices stay visible; you can still save a prediction without a price.','Callout');layout.addWidget(self.detail)
        self.day.currentIndexChanged.connect(self.rebuild);self.window_filter.currentIndexChanged.connect(self.rebuild)
        self.fee.valueChanged.connect(self.rebuild)
        self.timer=QTimer(self);self.timer.setInterval(60000);self.timer.timeout.connect(self.expire);self.timer.start()

    def update_snapshot(self,snapshot):
        try:
            self.context=market_context.load_context(LANE_ROOT)
            old=self.day.currentData();self.day.blockSignals(True);self.day.clear()
            times=pd.to_datetime(self.context.forecasts.kickoff_utc,utc=True)
            days=sorted(set(times.loc[times>core.utcnow()].dt.tz_convert('America/New_York').dt.date.astype(str)))
            for day in days:self.day.addItem(day,day)
            self.day.setCurrentIndex(max(0,self.day.findData(old)));self.day.blockSignals(False)
            upcoming=self.context.forecasts.loc[times>core.utcnow()]
            if not upcoming.empty:
                first=upcoming.sort_values('kickoff_utc').iloc[0]
                self.window_filter.setCurrentIndex(max(0,self.window_filter.findData(suggestions.window_for(first.kickoff_utc))))
            self.rebuild()
        except Exception as exc:self.unavailable(str(exc))

    def rebuild(self,*args):
        if self.context is None:return
        try:
            self.rows,self.board=suggestions.build(self.context,window=self.window_filter.currentData(),day=self.day.currentData(),fee_allowance=self.fee.value()/100,include_stale=True)
            for group,table in self.tables.items():
                indexes=table.selectionModel().selectedRows()
                old_rows=self.group_rows.get(group,[])
                old=old_rows[indexes[0].row()] if indexes and indexes[0].row()<len(old_rows) else None
                rows=[r for r in self.rows if r['suggestion_group']==group];self.group_rows[group]=rows
                records=[{'Action':'','Player':r['display_name'],'Position':r.get('position',''),'Prop':plain(r['prop_family']),
                    'Suggested pick':win_condition(r['prop_family'],'BUY_'+r['suggested_side'].upper(),r['market_line'],r['comparator']),
                    **comparison(r),'Last quoted price':f"{r['suggested_price']*100:g} cents",
                    'Price status':'Fresh' if r['quote_is_fresh'] else 'Expired — refresh for profit/loss',
                    'Model chance':f"{r['p_win']:.1%}",
                    'Research return at quoted price / $1':f"${r['conservative_ev_usd']:+.2f}",'Game':f"{r['team']} vs {r['opponent']}",
                    'Kickoff':local_time(r['kickoff_utc']),'Price checked':local_time(r['retrieved_at_utc'])} for r in rows]
                frame=pd.DataFrame(records)
                if not table.current_frame().equals(frame) or [self.row_key(r) for r in old_rows]!=[self.row_key(r) for r in rows]:
                    table.set_frame(frame)
                    for i,row in enumerate(rows):
                        button=QPushButton('Place paper pick')
                        button.setAccessibleName('Place paper pick for '+row['display_name'])
                        button.clicked.connect(lambda checked=False,r=row:self.open_pick(r))
                        table.setIndexWidget(table.model().index(i,0),button)
                    table.setColumnWidth(0,150)
                    if old is not None:
                        match=next((i for i,r in enumerate(rows) if self.row_key(r)==self.row_key(old)),None)
                        if match is not None:table.selectRow(match)
                self.selection(group)
            reasons='; '.join(f'{k}: {v}' for k,v in self.board['rejection_counts'].items())
            stale=sum(not r['quote_is_fresh'] for r in self.rows)
            self.status.setText(f'{len(self.rows)} research ideas. Click Place paper pick beside a player. '
                +(f'{stale} have expired prices: kept for review, not current priced recommendations. Refresh prices for profit/loss, or save an unpriced prediction.\n' if stale else 'Prices are current.\n')+
                f'Assumed fee: {self.fee.value():g} cents per contract. Maximum one pick per player and three per game.\n'
                + ('No qualifying suggestions for this window. Refresh prices or choose another window.\n' if not self.rows else '')+reasons)
        except Exception as exc:self.unavailable(str(exc))

    def selection(self,group):
        indexes=self.tables[group].selectionModel().selectedRows()
        valid=bool(indexes) and indexes[0].row()<len(self.group_rows.get(group,[]))
        self.save_buttons[group].setEnabled(valid)
        if valid:
            row=self.group_rows[group][indexes[0].row()]
            self.detail.setText(row['reason']+'\n'+row['limitation']+'\n'+str(row['venue'])+' | '+row['market_ticker'])

    def save_selected(self,group):
        indexes=self.tables[group].selectionModel().selectedRows()
        if not indexes:return
        self.open_pick(self.group_rows[group][indexes[0].row()])

    @staticmethod
    def row_key(row):
        return row['forecast_id'],row['market_ticker'],row['suggested_side']

    def open_pick(self,selected):
        # Recheck the current publication and role, but expiry must not block an unpriced prediction.
        try:
            context=market_context.load_context(LANE_ROOT)
            rows,_=suggestions.build(context,window=self.window_filter.currentData(),day=self.day.currentData(),fee_allowance=self.fee.value()/100,include_stale=True)
            current=next((r for r in rows if self.row_key(r)==self.row_key(selected)),None)
            if current is None:raise ValueError('The player, forecast or current shortlist changed. Reload the board and choose again.')
            from gui_desktop.pages.practice import PracticeTicket
            dialog=PracticeTicket(context,current,self);dialog.exec()
            if dialog.saved_entry is not None:self.practice_saved.emit(dialog.saved_entry)
        except Exception as exc:self.detail.setText(str(exc))

    def expire(self):
        if self.isVisible():self.rebuild()

    def refresh_data(self):
        self.refresh_button.setEnabled(False)
        self.refresh_button.setText('Refreshing prices…')
        self.quote_refresh.refresh()

    def prices_finished(self,success):
        self.refresh_button.setEnabled(True);self.refresh_button.setText('Refresh prices only')
        if success:self.update_snapshot(None)
        else:self.detail.setText('Price refresh failed. Previous ideas remain visible; save an unpriced prediction or retry.')

    def unavailable(self,message):
        self.context=None;self.rows=[];self.status.setText('Suggestions unavailable: '+message)
        for group,table in self.tables.items():table.set_frame(pd.DataFrame());self.save_buttons[group].setEnabled(False)
