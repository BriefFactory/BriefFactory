"""Everyday native screens. Raw evidence stays in the Advanced workspace."""
import pandas as pd
from gui_desktop.paths import LANE_ROOT
from gui_desktop.presentation import load_research_projections
from gui_desktop.projection_markets import ProjectionMarkets, load_markets
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QLineEdit, QSplitter, QScrollArea, QFrame, QTabWidget,
)

from gui_desktop.presentation import (
    MODELS, BINARY, plain, number, local_time, availability, filter_forecasts,
    projection_rows, current_picks, next_steps, evaluation_rows, starter_rows,
)
from gui_desktop.widgets.dataframe_table import DataFrameTable
from gui_desktop.market_comparison import comparison


def label(text='', style='SectionHint'):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setWordWrap(True)
    widget.setObjectName(style)
    widget.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return widget


class DailyPage(QWidget):
    def __init__(self, title, explanation):
        super().__init__()
        self.snapshot = None
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(20, 16, 20, 16)
        self.layout.setSpacing(12)
        self.layout.addWidget(label(title, 'BrandTitle'))
        self.layout.addWidget(label(explanation))
        self.notice = label('', 'Callout')
        self.layout.addWidget(self.notice)

    def unavailable(self, message):
        self.snapshot = None
        self.notice.setText(message)
        for table in self.findChildren(DataFrameTable):
            table.set_frame(pd.DataFrame())


class OutlookPage(DailyPage):
    navigate = Signal(int)

    def __init__(self):
        super().__init__("Today's outlook", 'Start here: see what is available, what still needs checking, and where to go next.')
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 8, 0)
        body.setSpacing(16)
        self.summary = label('', 'SectionTitle')
        body.addWidget(self.summary)
        self.updated = label()
        body.addWidget(self.updated)
        actions = QHBoxLayout()
        for text, index in [('Browse player projections', 1), ('Place a paper pick', 2), ('See model results', 3)]:
            button = QPushButton(text)
            button.clicked.connect(lambda checked=False, i=index: self.navigate.emit(i))
            actions.addWidget(button)
        body.addLayout(actions)
        body.addWidget(label('What needs attention', 'SectionTitle'))
        self.attention = label('', 'Callout')
        body.addWidget(self.attention)
        body.addWidget(label('How to read this app', 'SectionTitle'))
        body.addWidget(label(
            'Player projections are estimates, not picks. Each player/prop appears once, with the models side by side. '
            'Select a row for the estimated range and player status.\n\n'
            'Paper picks: select a starter, click Save paper pick, choose Yes or No, then save. '
            'My paper picks shows your saved prediction immediately and tracks final results. No documents are needed for a practice prediction. '
            'Approved picks and verified trade simulations have separate tabs. '
            'The app does not place real orders.\n\n'
            'Results separates past-season experiments from forecasts recorded before real upcoming games. '
            'Advanced keeps the full evidence, remaining-season scenarios and old positions.', 'Callout'))
        body.addStretch()
        scroll.setWidget(content)
        self.layout.addWidget(scroll)

    def update_snapshot(self, snapshot):
        self.snapshot = snapshot
        upcoming = filter_forecasts(snapshot.forecasts)
        today = filter_forecasts(snapshot.forecasts, 'today')
        tomorrow = filter_forecasts(snapshot.forecasts, 'tomorrow')
        n_games = upcoming.game_id.nunique() if not upcoming.empty else 0
        n_players = len(upcoming[['player_id', 'game_id']].drop_duplicates()) if not upcoming.empty else 0
        picks = len(current_picks(snapshot))
        self.notice.setText('Practice only · real orders disabled. ' +
            ('Some models have passed the future-game checks; current market checks still apply.'
             if snapshot.readiness.get('promoted') else
             'The models are still being tested. Projections are available; better future results have not yet been proved.'))
        self.summary.setText(f'{n_games:,} upcoming games  ·  {n_players:,} player/game records  ·  {picks:,} approved picks (your practice picks are in My paper picks)')
        self.updated.setText(
            f"Forecast information collected: {local_time(snapshot.manifest.get('forecast_as_of_utc'))}\n"
            f"Update finished: {local_time(snapshot.manifest.get('created_at_utc'))}\n"
            f"Today: {today.game_id.nunique() if not today.empty else 0} games still to start · "
            f"Tomorrow: {tomorrow.game_id.nunique() if not tomorrow.empty else 0} games. All times are Eastern.")
        self.attention.setText('\n\n'.join(f'{i}. {text}' for i, text in enumerate(next_steps(snapshot), 1)))

    def unavailable(self, message):
        super().unavailable(message)
        self.summary.setText('Forecasts unavailable')
        self.updated.clear()
        self.attention.setText('Choose Refresh current data. If the update fails, the previous complete update is preserved. '
                               'Evidence that cannot be verified will not be displayed as current.')


class ProjectionsPage(DailyPage):
    source_changed = Signal()
    research_requested = Signal(dict)
    practice_saved = Signal(dict)

    def __init__(self):
        super().__init__('Player projections',
            'Compare Core and Enhanced estimates with market lines. Select a player to research or record a practice pick.')
        from gui_desktop.widgets.disclosure import Disclosure
        self.research_forecasts = pd.DataFrame()
        self.research_manifest = {}
        self.research_error = ''
        self.source = QComboBox()
        self.source.addItem('Upgraded models — Core and Enhanced', 'research')
        self.source.addItem('Earlier models — comparison only', 'earlier')
        self.source.setAccessibleName('Projection model source')
        self.source.setToolTip('Enhanced uses available public charting and tracking data. Both upgraded models remain experimental.')
        self.options=Disclosure('More filters and earlier models')
        self.options.content.addWidget(self.source)
        self.markets = ProjectionMarkets()
        self.refresh_prices = QPushButton('Refresh market lines / prices')
        self.market_notice = label('Venue lines are thresholds; contract prices are shown in the selected-player details.')
        self.market_notice.setVisible(False)
        from gui_desktop.widgets.quote_refresh import QuoteRefresh
        self.quote_refresh = QuoteRefresh(self)
        self.refresh_prices.clicked.connect(self.start_price_refresh)
        self.quote_refresh.completed.connect(self.prices_refreshed)
        controls = QHBoxLayout()
        self.period = QComboBox()
        for title, value in [('Upcoming games', 'upcoming'), ('Today', 'today'), ('Tomorrow', 'tomorrow'),
                             ('All saved games (includes started games)', 'all')]:
            self.period.addItem(title, value)
        self.period.setAccessibleName('Game date')
        self.period.setToolTip('Today and tomorrow use Eastern time. Started games are excluded except in All saved games.')
        self.family = QComboBox()
        self.family.setAccessibleName('Prop type')
        self.family.addItem('All prop types', None)
        self.model_view=QComboBox();self.model_view.setAccessibleName('Show projection models')
        for title,key in [('Core + Enhanced','both'),('Core model only','football_core'),('Enhanced model only','football_enhanced')]:self.model_view.addItem(title,key)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search player or team')
        self.search.setAccessibleName('Search player or team')
        for widget in (self.period, self.family, self.model_view, self.search):
            controls.addWidget(widget)
        reset = QPushButton('Clear filters')
        reset.clicked.connect(self.reset_filters)
        controls.addWidget(reset)
        self.layout.addLayout(controls)
        self.role_filter = QComboBox()
        self.role_filter.addItem('Listed starters only', True)
        self.role_filter.addItem('All forecasted roles — research review', False)
        self.role_filter.setAccessibleName('Player role filter')
        self.role_filter.currentIndexChanged.connect(self.apply_filters)
        self.options.content.addWidget(self.role_filter)
        self.options.content.addWidget(self.market_notice);self.market_notice.setVisible(True)
        self.layout.addWidget(self.options)
        self.count = label()
        sorting=QHBoxLayout();sorting.addWidget(self.count,1)
        from gui_desktop.projection_sort import SORTS
        self.sort=QComboBox();self.sort.setAccessibleName('Sort player projections')
        for title,key in SORTS:self.sort.addItem(title,key)
        sorting.addWidget(label('Sort by'));sorting.addWidget(self.sort);self.layout.addLayout(sorting)
        self.table = DataFrameTable()
        self.table.setMinimumHeight(140)
        self.layout.addWidget(self.table,1)
        actions=QHBoxLayout()
        self.pick=QPushButton('Add paper pick');self.pick.setObjectName('PrimaryButton');self.pick.clicked.connect(self.place_pick)
        self.research_button=QPushButton('Research selected player');self.research_button.clicked.connect(self.open_research)
        actions.addWidget(self.pick);actions.addWidget(self.research_button);actions.addStretch();actions.addWidget(self.refresh_prices)
        self.layout.addLayout(actions)
        details = QWidget()
        detail_layout = QVBoxLayout(details)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        self.detail = label('Select a player row to see all models and their estimated ranges.', 'Callout')
        detail_layout.addWidget(self.detail)
        self.model_table = DataFrameTable()
        self.model_table.setMinimumHeight(140)
        self.market_table = DataFrameTable()
        self.market_table.setMinimumHeight(150)
        self.detail_tabs = QTabWidget()
        self.detail_tabs.addTab(self.market_table, 'Market lines & prices — all alternate lines')
        self.detail_tabs.addTab(self.model_table, 'Model estimates & ranges')
        detail_layout.addWidget(self.detail_tabs)
        self.details=Disclosure('Selected player: model ranges, all market lines and status')
        self.details.content.addWidget(details);self.detail_tabs.setMaximumHeight(245)
        self.layout.addWidget(self.details)
        self.keys = []
        self.filtered = pd.DataFrame()
        self.period.currentIndexChanged.connect(self.apply_filters)
        self.family.currentIndexChanged.connect(self.apply_filters)
        self.search.textChanged.connect(self.apply_filters)
        self.table.selectionModel().selectionChanged.connect(self.show_details)
        self.source.currentIndexChanged.connect(self.change_source)
        self.model_view.currentIndexChanged.connect(self.apply_filters)
        self.sort.currentIndexChanged.connect(self.apply_filters)

    def reset_filters(self):
        self.period.setCurrentIndex(0)
        self.family.setCurrentIndex(0)
        self.search.clear()
        self.model_view.setCurrentIndex(0)
        self.sort.setCurrentIndex(0)

    def update_snapshot(self, snapshot):
        self.snapshot = snapshot
        try:
            self.research_forecasts, self.research_manifest = load_research_projections(LANE_ROOT)
            import numpy as np
            path=self.research_manifest.get('projection_draws_path')
            self.research_draws=np.load(path,mmap_mode='r',allow_pickle=False) if path else None
            self.research_error = ''
        except (OSError, ValueError, KeyError) as exc:
            self.research_forecasts = pd.DataFrame()
            self.research_draws = None
            self.research_manifest = {}
            self.research_error = str(exc)
        self.load_market_data()
        self.change_source()

    def load_market_data(self):
        try:
            quotes, venues = load_markets(LANE_ROOT)
            self.markets = ProjectionMarkets(quotes, venues)
        except (OSError, ValueError, KeyError) as exc:
            # Failed reads do not erase the last verified capture or renew it.
            self.markets.error = str(exc)
        self.market_notice.setText('Comparison line: captured quote closest to 50¢; without prices, nearest model estimate. This may differ from the venue’s featured line. All alternates are in Selected player details. + means “at least”. '
                                  + self.markets.coverage_text())

    def start_price_refresh(self):
        self.refresh_prices.setEnabled(False)
        self.market_notice.setText('Refreshing market lines and prices; model forecasts stay unchanged…')
        self.quote_refresh.refresh()

    def prices_refreshed(self, ok):
        self.refresh_prices.setEnabled(True)
        self.load_market_data()
        if not ok:
            self.market_notice.setText('Market refresh failed; showing the last verified capture with its age. ' + self.market_notice.text())
        self.apply_filters()

    @property
    def forecast_frame(self):
        if self.source.currentData() == 'research':
            return self.research_forecasts
        return self.snapshot.forecasts if self.snapshot is not None else pd.DataFrame()

    def change_source(self, *_args):
        selected = self.family.currentData()
        initial = self.family.count() == 1
        self.family.blockSignals(True)
        self.family.clear()
        self.family.addItem('All prop types', None)
        if not self.forecast_frame.empty:
            for family in sorted(self.forecast_frame.prop_family.unique()):
                self.family.addItem(plain(family), family)
        self.family.setCurrentIndex(max(0, self.family.findData('passing_yards' if initial else selected)))
        self.family.blockSignals(False)
        self.apply_filters()
        self.source_changed.emit()

    def apply_filters(self, *_args):
        indexes = self.table.selectionModel().selectedRows()
        selected = (self.keys[indexes[0].row()] if indexes and indexes[0].row() < len(self.keys) else None)
        self.filtered = filter_forecasts(self.forecast_frame, self.period.currentData(),
                                        self.family.currentData(), self.search.text())
        if self.role_filter.currentData():
            self.filtered = starter_rows(self.filtered)
        self.filtered = self.filtered.sort_values(['kickoff_utc', 'display_name', 'prop_family']) if not self.filtered.empty else self.filtered
        model=self.model_view.currentData() if self.model_view.currentData()!='both' else 'football_core'
        if self.source.currentData()!='research':model='baseline'
        frame, self.keys = projection_rows(self.filtered, self.markets,anchor_model=model)
        from gui_desktop.projection_sort import ranks
        order=self.sort.currentData();mixed=order in {'over_gap','under_gap'} and self.family.currentData() is None
        indexes,metrics=ranks(self.filtered,self.keys,self.markets,model,'kickoff' if mixed else order,getattr(self,'research_draws',None) if self.source.currentData()=='research' else None)
        if indexes:
            frame=frame.iloc[indexes].reset_index(drop=True);self.keys=[self.keys[i] for i in indexes]
            metrics=metrics.iloc[indexes].reset_index(drop=True)
        preferred=['Player','Prop','Core data model','Enhanced data model','Reference model','Team workload model','Pattern learning model','Kalshi line','Polymarket US line','Game']
        frame=frame[[c for c in preferred if c in frame]]
        if self.model_view.currentData()!='both' and self.source.currentData()=='research':
            hidden='Enhanced data model' if self.model_view.currentData()=='football_core' else 'Core data model'
            frame=frame.drop(columns=[hidden],errors='ignore')
        if self.family.currentData():frame=frame.drop(columns=['Prop'],errors='ignore')
        if order in {'over_gap','under_gap','over_chance','under_chance'} and len(frame) and not mixed:
            metric='gap' if order.endswith('gap') else 'yes' if order=='over_chance' else 'no'
            title='Model − line' if metric=='gap' else 'Yes / over chance' if metric=='yes' else 'No / under chance'
            frame.insert(1,title,metrics[metric].map(lambda x:'No fresh comparison' if pd.isna(x) else f'{x:+.1f}' if metric=='gap' else f'{x:.1%}'))
            frame.insert(2,'Compared line',metrics.apply(lambda r:'—' if pd.isna(r.line) else f'{r.venue}: {r.line:g}',axis=1))
        self.table.set_frame(frame)
        self.pick.setEnabled(bool(len(frame)) and self.source.currentData()=='research')
        self.research_button.setEnabled(bool(len(frame)) and self.source.currentData()=='research')
        self.model_table.set_frame(pd.DataFrame())
        self.market_table.set_frame(pd.DataFrame())
        self.detail.setText('Select a player row to see all models, estimated ranges and participation checks.')
        self.notice.setText(
            'Saved research estimates · started games may be included. Refresh to get the latest information.'
            if self.period.currentData() == 'all' else
            'Research estimates · game status may still be unconfirmed. The spread between models is disagreement, not a confidence score.')
        if self.source.currentData() == 'research':
            self.notice.setText(
                'Upgraded forecasts unavailable: ' + self.research_error + ' Refresh current data or explicitly choose Earlier models.'
                if self.research_error else
                'Core = football context. Enhanced = Core plus charting/tracking data. Both are experimental.')
        self.count.setText(f'{len(frame):,} player/game/prop comparisons. Select a row for details.' if len(frame) else
                           'No projections match these filters with a current starting role. Refresh current data or use All forecasted roles for research review.')
        if mixed:self.count.setText('Choose one prop category to compare gaps in the same units.')
        elif order in {'over_gap','under_gap','over_chance','under_chance'}:
            self.count.setText(f'{len(frame)} projections · {MODELS.get(model,model)} vs fresh lines. This ranking is not a recommendation.')
        if len(frame):
            for name, width in [('Player', 165), ('Prop', 125), ('Kalshi line', 175), ('Polymarket US line', 160),
                                ('Core data model', 145), ('Enhanced data model', 165),('Game',110)]:
                if name in frame:
                    self.table.setColumnWidth(frame.columns.get_loc(name), width)
            self.table.selectRow(self.keys.index(selected) if selected in self.keys else 0)

    def selected_forecast(self):
        indexes=self.table.selectionModel().selectedRows()
        if not indexes or indexes[0].row()>=len(self.keys):return None
        player,game,family=self.keys[indexes[0].row()]
        model=self.model_view.currentData() if self.model_view.currentData()!='both' else 'football_core'
        rows=self.filtered.loc[self.filtered.player_id.eq(player)&self.filtered.game_id.eq(game)&self.filtered.prop_family.eq(family)&self.filtered.model.eq(model)]
        return rows.iloc[0].to_dict() if len(rows)==1 else None

    def open_research(self):
        row=self.selected_forecast()
        if row:self.research_requested.emit(row)
        else:self.notice.setText('The selected model has no unique forecast for this player. Choose another model or refresh.')

    def place_pick(self):
        row=self.selected_forecast()
        if row is None:
            self.notice.setText('Select a player and an available model first.');return
        if starter_rows(pd.DataFrame([row])).empty:
            self.notice.setText('Paper picks require a current listed starting role. This player is available for research only.');return
        try:
            from forecast_research.journal import load_context
            from gui_desktop.pages.practice import PracticeTicket
            from paper_experiments.suggestions import comparator
            ctx=load_context(LANE_ROOT)
            if not ctx.forecasts.forecast_id.eq(row['forecast_id']).any():raise ValueError('Forecast changed. Reload projections before saving.')
            quotes=self.markets.matched(row)
            quote=self.markets.representative(quotes,row['predicted_mean'])
            dialog=PracticeTicket(ctx,dict(row,market_line=quote['market_line'] if quote else None,has_contract=False),self)
            if quote and not dialog.binary:dialog.rule.setCurrentIndex(dialog.rule.findData(comparator(quote)))
            dialog.exec()
            if dialog.saved_entry:self.practice_saved.emit(dialog.saved_entry)
        except (ValueError,OSError) as exc:self.notice.setText(str(exc))

    def show_details(self, *_args):
        indexes = self.table.selectionModel().selectedRows()
        if not indexes or indexes[0].row() >= len(self.keys):
            return
        player, game, family = self.keys[indexes[0].row()]
        group = self.filtered.loc[self.filtered.player_id.eq(player) & self.filtered.game_id.eq(game) &
                                  self.filtered.prop_family.eq(family)]
        if group.empty:
            return
        first = group.iloc[0]
        market_details = self.markets.details(first.to_dict())
        self.market_table.set_frame(market_details if not market_details.empty else pd.DataFrame([
            {'Market lines': 'No exact player/game/prop line is available in the verified capture.',
             'Next step': 'Refresh market lines / prices. Season props are not substituted for game props.'}]))
        if not market_details.empty:
            self.market_table.setColumnWidth(0, 120)
            self.market_table.setColumnWidth(1, 175)
            self.market_table.setColumnWidth(2, 190)
        role = availability(first.to_dict())
        self.detail.setText(
            f'{first.display_name} · {plain(family)} · {role}. '
            'A listed starting role is separate from confirmed game participation. Backups are excluded from paper picks.\n'
            + ('Percentages mean the model’s estimated chance of this event. They are not a confidence rating.' if family in BINARY else
               'The estimated middle 80% range describes possible game outcomes, not a guarantee. Its future coverage is still being tested.'))
        records = []
        for row in group.to_dict('records'):
            records.append({'Model': MODELS.get(row['model'], plain(row['model'])),
                            'Estimate': number(row['predicted_mean'], family),
                            'Estimated middle 80% range': 'Use event probability' if family in BINARY else
                                f"{number(row.get('p10'))} – {number(row.get('p90'))}",
                            'How it works': {
                                'baseline': 'Reference using earlier player and position results',
                                'opportunity_coherent': 'Shares projected workload across the team',
                                'catboost': 'Learns patterns in prior performance and context',
                                'learned_shrinkage': 'Balances player history against similar positions',
                                'opportunity': 'Combines expected workload with efficiency',
                                'ensemble': 'Combines models using past calibration results',
                                'football_core': 'Updated workload, opponent and red-zone context; calibrated model combination and joint simulation',
                                'football_enhanced': 'Core inputs plus available public charting and tracking data; '
                                    + (f"{float(row['enhanced_missing_fraction']):.0%} of advanced history missing" if pd.notna(row.get('enhanced_missing_fraction')) else 'advanced coverage unknown'),
                            }.get(row['model'], 'See Advanced')})
        self.model_table.set_frame(pd.DataFrame(records))
        self.model_table.setColumnWidth(0, 250)

    def unavailable(self, message):
        # A failed earlier-model publication must not hide verified upgraded models.
        self.update_snapshot(None)
        if self.source.currentData() == 'earlier':
            self.notice.setText(message)


class PicksPage(DailyPage):
    def __init__(self):
        super().__init__('Approved paper picks', 'Validated-model selections only. Use Experimental board to test unapproved models with verified evidence.')
        self.explanation = label('', 'Callout')
        self.layout.addWidget(self.explanation)
        self.table = DataFrameTable()
        self.layout.addWidget(self.table, 1)
        self.layout.addWidget(label('A pick requires a tested model, confirmed participation, the correct contract and a fresh available price. '
                                   'No real orders can be sent from this app.'))
        self.empty_space = QWidget()
        self.layout.addWidget(self.empty_space, 1)

    def update_snapshot(self, snapshot):
        self.snapshot = snapshot
        picks = current_picks(snapshot)
        self.notice.setText(f'{len(picks):,} current paper selections' if len(picks) else 'No current paper picks — here is why')
        self.explanation.setText('\n\n'.join(next_steps(snapshot)) +
            f'\n\nSaved selections in this update: {len(snapshot.recommendations):,}. '
            'Expired prices and games that have started are excluded here. Previous positions are in Advanced → Historical positions.')
        records = []
        for row in picks.to_dict('records'):
            # Resolve the saved model estimate by forecast identity, never by player name.
            forecasts = snapshot.forecasts
            if 'forecast_id' in forecasts and row.get('forecast_id'):
                exact = forecasts.loc[forecasts.forecast_id.eq(row['forecast_id'])]
                if len(exact) == 1:
                    row = dict(row, predicted_mean=exact.iloc[0].predicted_mean)
            records.append({'Player': row.get('display_name', row.get('player_id')),
                            'Prop': plain(row.get('prop_family', '')),
                            **comparison(row),
                            'Game': f"{row.get('team', '')} vs {row.get('opponent', '')}",
                            'Kickoff (Eastern)': local_time(row.get('kickoff_utc')),
                            'Contract side': {'BUY_YES': 'Yes', 'BUY_NO': 'No'}.get(row.get('paper_side'), 'Check contract'),
                            'Practice amount ($)': row.get('stake_usd'),
                            'Price per contract ($)': row.get('paper_entry_price'),
                            'Model': MODELS.get(row.get('model'), 'See Advanced')})
        self.table.set_frame(pd.DataFrame(records))
        self.table.setVisible(bool(records))
        self.empty_space.setVisible(not bool(records))

    def unavailable(self, message):
        super().unavailable(message)
        self.explanation.setText('No selections are shown because the saved evidence could not be verified. Refresh current data; do not use an old price as a current pick.')


class ResultsPage(DailyPage):
    def __init__(self):
        super().__init__('Results', 'Check whether the predictions improve, while keeping past-season experiments separate from future-game evidence.')
        self.mode = QComboBox()
        self.mode.addItem('Future-game results — recorded before kickoff', True)
        self.mode.addItem('Past-season experiments — 2025', False)
        self.mode.setAccessibleName('Result evidence type')
        self.family = QComboBox()
        self.family.addItem('All prop types', None)
        self.family.setAccessibleName('Result prop type')
        controls = QHBoxLayout()
        controls.addWidget(self.mode, 2)
        controls.addWidget(self.family, 1)
        self.layout.addLayout(controls)
        self.explanation = label('', 'Callout')
        self.layout.addWidget(self.explanation)
        self.table = DataFrameTable()
        self.layout.addWidget(self.table, 1)
        self.empty_space = QWidget()
        self.layout.addWidget(self.empty_space, 1)
        self.mode.currentIndexChanged.connect(self.show_results)
        self.family.currentIndexChanged.connect(self.show_results)

    def update_snapshot(self, snapshot):
        self.snapshot = snapshot
        chosen = self.family.currentData()
        self.family.blockSignals(True)
        self.family.clear()
        self.family.addItem('All prop types', None)
        families = set(snapshot.evaluation.get('families', {}))
        families.update(key.rsplit(':', 2)[1] for key in snapshot.prospective.get('scores', {}))
        for family in sorted(families):
            self.family.addItem(plain(family), family)
        self.family.setCurrentIndex(max(0, self.family.findData(chosen)))
        self.family.blockSignals(False)
        self.show_results()

    def show_results(self, *_args):
        if self.snapshot is None:
            return
        future = self.mode.currentData()
        report = self.snapshot.prospective if future else self.snapshot.evaluation
        frame = evaluation_rows(report, future)
        if self.family.currentData() and not frame.empty:
            frame = frame.loc[frame.Prop.eq(plain(self.family.currentData()))]
        self.table.set_frame(frame)
        self.table.setVisible(not frame.empty)
        self.empty_space.setVisible(frame.empty)
        if future:
            count = report.get('n_settled_forecasts', 0)
            self.notice.setText(f'{count:,} scored model forecasts recorded before kickoff. Multiple models can refer to the same player and game.')
            self.explanation.setText(
                ('No future-game results yet. Forecasts have to be recorded before kickoff and then matched to final game results. '
                 'After those results are available, refresh current data to update this page.' if not count else
                 'These scores use forecasts recorded before kickoff. Approval also requires complete player coverage, enough independent games and weeks, '
                 'and the remaining evidence checks. An average error alone does not prove a betting advantage.') +
                '\n\nOld paper positions are kept separately under Advanced and are not counted here as proof that the new models work.')
        else:
            self.notice.setText('Past-season experiments · promising results are not proof of better future picks.')
            self.explanation.setText(
                'Lower error is better. “Average miss” is how far the prediction was from the result, in yards, catches or the prop’s own units. '
                '“Probability error” scores touchdown chances; it is not a win rate. '
                'Large-miss error gives more weight to big mistakes. The 95th-percentile miss is exceeded by 5% of errors. '
                'An 80% range should contain about 8 out of 10 results.\n\n'
                'All comparisons use the corrected reference model on the same 2025 rows. This season was already inspected during development. '
                'The sample includes recorded player appearances, not a complete pregame roster. These results cannot approve a model for use.')
            if frame.empty:
                self.explanation.setText(self.explanation.text() + '\n\nNo experimental results are available for this selection.')

    def unavailable(self, message):
        super().unavailable(message)
        self.explanation.setText('Results are unavailable until a complete saved update can be verified.')
