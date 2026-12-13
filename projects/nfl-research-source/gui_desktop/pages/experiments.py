"""Starter-only experimental board, evidence review and isolated practice ledger."""
from PySide6.QtCore import Qt, QDateTime, QTimeZone, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QLineEdit, QPushButton,
    QTabWidget, QDialog, QFormLayout, QFileDialog, QDoubleSpinBox, QCheckBox,
    QDateTimeEdit, QPlainTextEdit, QScrollArea, QMessageBox, QStackedWidget,
)
import pandas as pd

from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import PicksPage, label
from gui_desktop.presentation import MODELS, plain, number, local_time, availability
from gui_desktop.market_comparison import comparison, price, win_condition
from gui_desktop.widgets.dataframe_table import DataFrameTable
from paper_experiments.core import load_context, board_rows, get_pair, prepare, record_pick, grade_entries

BLOCKERS = {
    'GAME_ACTIVE_UNCONFIRMED': 'Confirm that this listed starter is active for this game.',
    'STARTER_ROLE_UNCONFIRMED': 'A current starting role is required.',
    'QUOTE_STALE_OR_UNTIMED': 'The price is more than five minutes old or has no valid timestamp. Refresh current data.',
    'NO_EXECUTABLE_SIDE_WITH_SIZE': 'No side has a valid available price with enough displayed size.',
    'PORTFOLIO_EXPOSURE_CAP': 'This would exceed the experimental practice limits.',
    'INSUFFICIENT_NET_EV': 'The estimated value after fees is below the experiment’s minimum.',
    'EXISTING_EXPERIMENT': 'This contract is already recorded in the experimental ledger.',
    'EVENT_STARTED': 'This game has already started. A new pregame entry is not allowed.',
    'SOURCE_COVERAGE_OR_FRESHNESS_FAILED': 'The forecast input data failed its coverage or freshness checks.',
    'INVALID_PROBABILITY': 'The model could not produce a valid contract probability.',
    'MARKET_NOT_OPEN': 'This market is closed or its open status is unverified.',
}


class ReviewDialog(QDialog):
    def __init__(self, context, candidate, parent=None):
        super().__init__(parent)
        self.context = context
        self.candidate = candidate
        self.saved = False
        self.setWindowTitle('Review experimental paper pick · starters only')
        self.resize(900, 820)
        layout = QVBoxLayout(self)
        layout.addWidget(label('Review before recording', 'BrandTitle'))
        layout.addWidget(label('This is an experiment with an unapproved model. Saving records a $1 practice entry only. '
                               'Player status, contract rules, price and size still have to pass.', 'Callout'))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        form = QFormLayout(content)
        self.forecast, self.quote = get_pair(context, candidate['forecast_id'], candidate['venue'], candidate['market_ticker'])
        f, q = self.forecast, self.quote
        form.addRow('Selected starter', label(f"{f['display_name']} · {f['team']} vs {f['opponent']} · {local_time(f['kickoff_utc'])}"))
        form.addRow('Test model', label(f"{MODELS.get(f['model'], f['model'])} · estimate {number(f['predicted_mean'], f['prop_family'])}"))
        display = comparison(dict(f, market_line=q.get('market_line')))
        form.addRow('Market vs. model', label(' · '.join(f'{key}: {value}' for key, value in display.items())))
        form.addRow('Market contract', label(f"{q.get('venue')} · {q.get('question')}\n{q.get('market_ticker')}"))
        rule_text = QPlainTextEdit(str(q.get('rules_primary') or 'No rule text in this capture. Obtain the complete source contract.'))
        rule_text.setReadOnly(True)
        rule_text.setMaximumHeight(95)
        form.addRow('Captured wording', rule_text)
        self.comparator = QComboBox()
        for text, value in [('Choose the exact rule', None), ('At least the threshold (includes equality)', 'at_least'),
                            ('More than the threshold (excludes equality)', 'over')]:
            self.comparator.addItem(text, value)
        form.addRow('Threshold rule', self.comparator)
        self.dnp = QComboBox()
        for text, value in [('Choose the contract’s rule', None), ('Void the entry if the player does not participate', 'void'),
                            ('Use zero if the player does not participate', 'zero')]:
            self.dnp.addItem(text, value)
        form.addRow('Non-participation', self.dnp)
        self.fee = QDoubleSpinBox()
        self.fee.setRange(-1, 1)
        self.fee.setDecimals(4)
        self.fee.setSpecialValueText('Not verified')
        self.fee.setValue(-1)
        form.addRow('Verified fee per contract ($)', self.fee)
        self.game_status = QComboBox()
        for text, value in [('Choose the verified game status', None), ('Active, and still the listed starter', 'ACTIVE'),
                            ('Confirmed starter for this game', 'STARTER'), ('Inactive / ruled out', 'INACTIVE')]:
            self.game_status.addItem(text, value)
        form.addRow('Player status', self.game_status)
        self.observed = QDateTimeEdit(QDateTime.currentDateTimeUtc())
        self.observed.setTimeZone(QTimeZone(b'UTC'))
        self.observed.setDisplayFormat("yyyy-MM-dd HH:mm 'UTC'")
        self.observed.setCalendarPopup(True)
        form.addRow('Status evidence observed', self.observed)
        self.contract_url = QLineEdit()
        self.contract_url.setPlaceholderText('Source URL for this exact contract and fee rules')
        form.addRow('Contract source reference', self.contract_url)
        self.availability_url = QLineEdit()
        self.availability_url.setPlaceholderText('Source URL for this game’s player status')
        form.addRow('Player-status source reference', self.availability_url)
        self.contract_file = self.file_field(form, 'Attach contract / fee evidence')
        self.availability_file = self.file_field(form, 'Attach game-status evidence')
        self.notes = QLineEdit()
        self.notes.setPlaceholderText('Explain the player, teams, game date, threshold and current starting-role match')
        form.addRow('Review notes', self.notes)
        self.confirmed = QCheckBox('I checked the source evidence for this exact player, game, prop, threshold, fees and starting role.')
        form.addRow(self.confirmed)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        self.result = label('Complete the review, then check this experiment. Missing evidence cannot be replaced by model confidence.', 'Callout')
        layout.addWidget(self.result)
        buttons = QHBoxLayout()
        refresh = QPushButton('Refresh data / prices')
        refresh.clicked.connect(self.refresh_data)
        buttons.addWidget(refresh)
        check = QPushButton('Check this experiment')
        check.clicked.connect(self.check)
        buttons.addWidget(check)
        self.save = QPushButton('Record $1 experimental pick')
        self.save.setEnabled(False)
        self.save.clicked.connect(self.record)
        buttons.addWidget(self.save)
        close = QPushButton('Close')
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        # An edit invalidates the preview. Saving also rechecks against the clock and latest update.
        for widget in (self.contract_url, self.availability_url, self.contract_file, self.availability_file, self.notes):
            widget.textChanged.connect(lambda *_: self.save.setEnabled(False))
        for widget in (self.comparator, self.dnp, self.game_status):
            widget.currentIndexChanged.connect(lambda *_: self.save.setEnabled(False))
        self.fee.valueChanged.connect(lambda *_: self.save.setEnabled(False))
        self.observed.dateTimeChanged.connect(lambda *_: self.save.setEnabled(False))
        self.confirmed.toggled.connect(lambda *_: self.save.setEnabled(False))

    def file_field(self, form, title):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        field = QLineEdit()
        field.setPlaceholderText('Saved page, screenshot, PDF or report; copied into the receipt')
        layout.addWidget(field)
        browse = QPushButton('Browse…')
        browse.clicked.connect(lambda: self.choose_file(field))
        layout.addWidget(browse)
        form.addRow(title, row)
        return field

    def choose_file(self, field):
        path, _ = QFileDialog.getOpenFileName(self, 'Attach source evidence', str(LANE_ROOT),
                                             'Evidence (*.txt *.html *.htm *.pdf *.png *.jpg *.jpeg *.json)')
        if path:
            field.setText(path)

    def review(self):
        return dict(identity_confirmed=self.confirmed.isChecked(), comparator=self.comparator.currentData(),
                    dnp=self.dnp.currentData(), fee_per_contract=self.fee.value(), game_status=self.game_status.currentData(),
                    availability_observed_at_utc=self.observed.dateTime().toUTC().toString(Qt.ISODate),
                    contract_url=self.contract_url.text(), availability_url=self.availability_url.text(),
                    contract_file=self.contract_file.text(), availability_file=self.availability_file.text(),
                    review_notes=self.notes.text())

    def check(self):
        self.save.setEnabled(False)
        try:
            latest = load_context(LANE_ROOT)
            matching = latest.forecasts
            for key in ('player_id', 'game_id', 'prop_family', 'model'):
                matching = matching.loc[matching[key].eq(self.forecast[key])]
            if len(matching) != 1:
                raise ValueError('This player/role is no longer in the current forecast. Close this review and choose a current starter.')
            latest_id = matching.iloc[0].forecast_id
            fresh_forecast, fresh_quote = get_pair(latest, latest_id, self.candidate['venue'], self.candidate['market_ticker'])
            if (fresh_quote.get('market_line') != self.quote.get('market_line') or
                    fresh_quote.get('rules_primary') != self.quote.get('rules_primary')):
                raise ValueError('The contract wording or threshold changed. Close this review and verify the new contract.')
            self.context = latest
            self.candidate['forecast_id'] = latest_id
            f, q, rule, sources, result = prepare(self.context, LANE_ROOT, self.candidate['forecast_id'],
                                                 self.candidate['venue'], self.candidate['market_ticker'], self.review())
            if not result['eligible']:
                self.result.setText('\n'.join(BLOCKERS.get(code, plain(code)) for code in result['blockers']))
                return
            side = 'Yes' if result['paper_side'] == 'BUY_YES' else 'No'
            display = comparison(dict(f, market_line=q.get('market_line')))
            wins = win_condition(f['prop_family'], result['paper_side'], q['market_line'], rule['comparator'])
            self.result.setText(f"Experimental selection: {side} · model’s Yes probability {f['p_yes']:.1%}\n"
                                f"Market line: {display['Market line']} · Model guess: {display['Model guess']}\n"
                                f"Wins on the stat result: {wins} Non-participation follows the reviewed contract rule.\n"
                                f"$1 practice amount · price ${result['paper_entry_price']:.4f} per contract · "
                                f"estimated value after fees ${result['cash_ev_usd']:.3f}. This is an estimate, not a promised return.")
            self.save.setEnabled(True)
        except Exception as exc:
            self.result.setText(str(exc))

    def refresh_data(self):
        self.save.setEnabled(False)
        host = self.parentWidget().window() if self.parentWidget() is not None else None
        if host is not None and hasattr(host, 'run_refresh'):
            host.run_refresh()
            self.result.setText('Updating data and prices. Your review fields are kept here. When the update finishes, click Check this experiment again to recalculate from the new update.')
        else:
            self.result.setText('Refresh current data from the main desk, then check this experiment again.')

    def record(self):
        self.save.setEnabled(False)
        try:
            record_pick(LANE_ROOT, self.context.folder.name, self.candidate['forecast_id'],
                        self.candidate['venue'], self.candidate['market_ticker'], self.review())
            self.saved = True
            self.accept()
        except Exception as exc:
            self.result.setText(str(exc))


class ExperimentalPage(QWidget):
    practice_saved = Signal(dict)

    def __init__(self):
        super().__init__()
        self.context = None
        self.frame = pd.DataFrame()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 12, 20, 12)
        layout.addWidget(label('Place a paper pick · starters only', 'BrandTitle'))
        layout.addWidget(label('1. Find your player below.  2. Click Save paper pick.  3. Choose Yes or No and save.\n'
                               'Your pick appears immediately in My paper picks. Every prop can be tracked; '
                               'without a market line, enter your own practice line. These are unapproved practice predictions.', 'Callout'))
        controls = QHBoxLayout()
        self.day = QComboBox()
        self.day.addItem('Today (Eastern)', 'today')
        self.day.addItem('All upcoming games', 'upcoming')
        self.family = QComboBox()
        self.family.addItem('All prop types', None)
        self.model = QComboBox()
        for key, name in MODELS.items():
            self.model.addItem(name, key)
        self.model.setCurrentIndex(self.model.findData('catboost'))
        self.model.setToolTip('Choose which unapproved model to test. This choice is frozen in each recorded experiment.')
        self.search = QLineEdit()
        self.search.setPlaceholderText('Search starter or team')
        for widget in (self.day, self.family, self.model, self.search):
            controls.addWidget(widget)
        layout.addLayout(controls)
        line_controls = QHBoxLayout()
        self.lines = QComboBox()
        self.lines.addItem('One projection per starter / prop', True)
        self.lines.addItem('Show every contract line', False)
        self.lines.setToolTip('Show every starter projection. If multiple contracts exist, show the line nearest the estimate. This is a display filter, not a value ranking.')
        self.lines.currentIndexChanged.connect(self.filter)
        line_controls.addWidget(self.lines)
        self.status = label()
        line_controls.addWidget(self.status, 1)
        layout.addLayout(line_controls)
        self.comparison_title = label('Select a starter to compare the market and model.', 'SectionTitle')
        layout.addWidget(self.comparison_title)
        comparison_layout = QHBoxLayout()
        self.comparison_values = {}
        for name in ('Market line', 'Model guess', 'Difference'):
            card = QWidget()
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(12, 4, 12, 6)
            card_layout.addWidget(label(name, 'MetricLabel'))
            value = label('—', 'SectionTitle')
            card_layout.addWidget(value)
            self.comparison_values[name] = value
            comparison_layout.addWidget(card, 1)
        layout.addLayout(comparison_layout)
        actions = QHBoxLayout()
        self.practice_button = QPushButton('Save paper pick…')
        self.practice_button.setObjectName('PrimaryButton')
        self.practice_button.setEnabled(False)
        self.practice_button.clicked.connect(self.save_practice)
        actions.addWidget(self.practice_button)
        actions.addWidget(label('Choose a row, then save your prediction. No documents or fee forms required.'), 1)
        layout.addLayout(actions)
        layout.addWidget(label('Above / below compares the predicted average with the contract threshold; it is not a pick or a win probability. '
                               'Yes / No prices are the cost per $1 payout, before fees. Exact rules are checked in Review.'))
        self.table = DataFrameTable()
        layout.addWidget(self.table, 1)
        self.detail = label('Select a candidate to review it.', 'Callout')
        layout.addWidget(self.detail)
        self.review_button = QPushButton('Advanced: review a verified $1 trade simulation…')
        self.review_button.setToolTip('Separate workflow requiring active-status, contract, fee and execution evidence. Use Save paper pick above for a simple practice prediction.')
        self.review_button.setEnabled(False)
        self.review_button.clicked.connect(self.review_selected)
        layout.addWidget(self.review_button)
        for widget in (self.day, self.family, self.model):
            widget.currentIndexChanged.connect(self.filter)
        self.search.textChanged.connect(self.filter)
        self.table.selectionModel().selectionChanged.connect(self.selection)
        self.table.doubleClicked.connect(lambda *_: self.save_practice())

    def update_snapshot(self, snapshot):
        try:
            # Loading here verifies the exact publication and its fitted distributions.
            self.context = load_context(LANE_ROOT)
            chosen = self.family.currentData()
            first = self.family.count() == 1
            self.family.blockSignals(True)
            self.family.clear()
            self.family.addItem('All prop types', None)
            for family in sorted(self.context.forecasts.prop_family.unique()):
                self.family.addItem(plain(family), family)
            self.family.setCurrentIndex(max(0, self.family.findData('passing_yards' if first else chosen)))
            self.family.blockSignals(False)
            self.filter()
        except Exception as exc:
            self.unavailable(str(exc))

    def filter(self, *_args):
        if self.context is None:
            return
        self.frame = board_rows(self.context, self.model.currentData(), self.family.currentData(), self.search.text(), self.day.currentData())
        all_lines = int(self.frame.has_contract.sum())
        if not self.frame.empty and self.lines.currentData():
            self.frame = self.frame.assign(_distance=(self.frame.market_line - self.frame.predicted_mean).abs()).sort_values(
                ['_distance', 'market_line', 'venue', 'market_ticker']).drop_duplicates(['player_id', 'game_id', 'prop_family'])
            self.frame = self.frame.sort_values(['kickoff_utc', 'display_name', 'prop_family']).reset_index(drop=True)
        records = []
        for row in self.frame.to_dict('records'):
            records.append({'Starter': row['display_name'], 'Prop': plain(row['prop_family']),
                            **comparison(row),
                            'Yes price': price(row.get('yes_ask')), 'No price': price(row.get('no_ask')),
                            'Game': f"{row['team']} vs {row['opponent']}",
                            'Kickoff (Eastern)': local_time(row['kickoff_utc']),
                            'Player status': availability(row),
                            'Venue': row['venue'] if row['has_contract'] else '—',
                            'Price observed (Eastern)': local_time(row.get('retrieved_at_utc')) if row['has_contract'] else '—',
                            'Next step': 'Save paper pick' if row['has_contract'] else 'Enter a practice line to save'})
        self.table.set_frame(pd.DataFrame(records))
        # Keep the comparison visible even at the app's minimum window width.
        for col, width in enumerate((160, 135, 125, 145, 160, 90, 90)):
            if col < len(self.table.current_frame().columns):
                self.table.setColumnWidth(col, width)
        self.review_button.setEnabled(False)
        self.practice_button.setEnabled(False)
        self.clear_comparison()
        self.detail.setText('Select a starter to see the projection and whether a contract is available.')
        projection_only = int((~self.frame.has_contract).sum())
        self.status.setText(f'{len(records):,} rows shown · {projection_only:,} projection only · {all_lines:,} captured contract lines · starters only.')
        if records:
            self.table.selectRow(0)
        else:
            self.status.setText('No upcoming starter projections match this date, model and search. Clear the search or choose All upcoming games. Started games and unconfirmed starting roles are excluded.')

    def selection(self, *_args):
        indexes = self.table.selectionModel().selectedRows()
        enabled = bool(indexes) and indexes[0].row() < len(self.frame)
        self.practice_button.setEnabled(enabled)
        self.review_button.setEnabled(enabled and bool(self.frame.iloc[indexes[0].row()]['has_contract']))
        if enabled:
            row = self.frame.iloc[indexes[0].row()]
            display = comparison(row)
            self.comparison_title.setText(f"{row['display_name']} · {plain(row['prop_family'])} · {MODELS.get(row['model'], row['model'])}")
            for name, value in display.items():
                self.comparison_values[name].setText(value)
            if not row['has_contract']:
                self.detail.setText(f"{row['display_name']} · {plain(row['prop_family'])} · {MODELS.get(row['model'], row['model'])}: "
                                    f"{number(row['predicted_mean'], row['prop_family'])}\n"
                                    f"{availability(row)}. Projection only: no matching game contract was captured. "
                                    'The forecast is available; a priced paper trade requires a verified contract. Touchdown percentages are estimated chances, not guarantees.')
                return
            self.detail.setText(f"{row['display_name']} · listed starter · {row.get('question', '')}\n"
                                f"Market line: {display['Market line']} · Model guess: {display['Model guess']} · {display['Difference']}. "
                                f"Yes price: {price(row.get('yes_ask'))} · No price: {price(row.get('no_ask'))}.\n"
                                f"Price observed: {local_time(row.get('retrieved_at_utc'))}. The review checks the five-minute price limit again at recording time.")
        else:
            self.clear_comparison()

    def clear_comparison(self):
        self.comparison_title.setText('Select a starter to compare the market and model.')
        for value in self.comparison_values.values():
            value.setText('—')

    def save_practice(self):
        indexes = self.table.selectionModel().selectedRows()
        if self.context is None or not indexes or indexes[0].row() >= len(self.frame):
            return
        from gui_desktop.pages.practice import PracticeTicket
        dialog = PracticeTicket(self.context, self.frame.iloc[indexes[0].row()].to_dict(), self)
        dialog.exec()
        if dialog.saved_entry is not None:
            self.practice_saved.emit(dialog.saved_entry)

    def review_selected(self):
        indexes = self.table.selectionModel().selectedRows()
        if not indexes or self.context is None:
            return
        if not self.frame.iloc[indexes[0].row()]['has_contract']:
            return
        try:
            dialog = ReviewDialog(self.context, self.frame.iloc[indexes[0].row()].to_dict(), self)
            dialog.exec()
            if dialog.saved:
                self.status.setText('Verified simulation recorded. Open Verified trade ledger to see the frozen entry and grade it after the game.')
        except Exception as exc:
            self.status.setText(str(exc))

    def unavailable(self, message):
        self.context = None
        self.frame = pd.DataFrame()
        self.table.set_frame(self.frame)
        self.clear_comparison()
        self.status.setText(message)
        self.detail.setText('No experimental entries can be recorded until this source issue is resolved.')
        self.review_button.setEnabled(False)
        self.practice_button.setEnabled(False)


class ExperimentLedgerPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(label('Verified trade ledger and results', 'BrandTitle'))
        layout.addWidget(label('These manually selected practice entries are separate from approved picks and your previous paper history. '
                               'They do not automatically approve a model. Missing or non-final outcomes stay pending.', 'Callout'))
        self.status = label()
        layout.addWidget(self.status)
        self.table = DataFrameTable()
        layout.addWidget(self.table, 1)
        button = QPushButton('Grade recorded experiments against final results')
        button.clicked.connect(lambda: self.refresh(persist=True))
        layout.addWidget(button)

    def refresh(self, persist=False):
        try:
            records = grade_entries(LANE_ROOT, persist=persist)
            rows = []
            for entry in records:
                result = entry['settlement']
                rows.append({'Starter': entry['display_name'], 'Game': entry['game_id'],
                             'Prop': plain(entry['prop_family']), 'Model': MODELS.get(entry['model'], entry['model']),
                             **comparison(entry),
                             'Side': entry['paper_side'].replace('BUY_', ''),
                             'Recorded (Eastern)': local_time(entry['recorded_at_utc']),
                             'Result': plain(result['status']), 'Practice P/L ($)': result.get('pnl_usd'),
                             'Actual outcome': result.get('actual_outcome'), 'Explanation': plain(result['reason'])})
            self.table.set_frame(pd.DataFrame(rows))
            settled = [e for e in records if e['settlement']['status'] == 'SETTLED']
            profit = sum(e['settlement']['pnl_usd'] for e in settled)
            self.status.setText(f'{len(records)} recorded experiments · {len(settled)} settled · settled practice P/L ${profit:.2f}' if records else
                                'No verified simulations recorded yet. For simple practice predictions, use Place a paper pick → Save paper pick. The detailed simulation review is under Advanced on that page.')
        except Exception as exc:
            self.table.set_frame(pd.DataFrame())
            self.status.setText(str(exc))


class PaperPicksWorkspace(QWidget):
    create_requested=Signal()
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.experimental = ExperimentalPage()
        self.approved = PicksPage()
        self.ledger = ExperimentLedgerPage()
        from gui_desktop.pages.chat_picks import ChatPaperPicksPage
        from gui_desktop.pages.practice import MyPaperPicksPage
        self.chat_ledger = ChatPaperPicksPage()
        self.my_picks = MyPaperPicksPage()
        from gui_desktop.pages.football_picks import FootballSuggestionsPage
        self.suggestions = FootballSuggestionsPage()
        self.tabs.addTab(self.suggestions, 'Suggested paper picks')
        self.tabs.addTab(self.my_picks, 'My paper picks')
        from gui_desktop.pages.live_picks import LivePicksPage
        self.live=LivePicksPage();self.tabs.addTab(self.live,'Live tracker')
        actions=QHBoxLayout();create=QPushButton('Create my own player pick');create.clicked.connect(self.create_requested.emit);actions.addWidget(create)
        actions.addStretch();archive=QPushButton('Older records & verification');archive.clicked.connect(self.open_archive);actions.addWidget(archive)
        layout.addLayout(actions)
        self.archive=QDialog(self);self.archive.setWindowTitle('Older records and verification');self.archive.resize(1150,760)
        archive_layout=QVBoxLayout(self.archive);self.archive_choice=QComboBox();self.archive_stack=QStackedWidget()
        for title,page in [('Chat paper picks',self.chat_ledger),('Approved model picks',self.approved),('Verified simulations',self.ledger),('Earlier experiment board',self.experimental)]:
            self.archive_choice.addItem(title);self.archive_stack.addWidget(page)
        archive_layout.addWidget(self.archive_choice);archive_layout.addWidget(self.archive_stack)
        self.archive_choice.currentIndexChanged.connect(self.refresh_archive)
        self.experimental.practice_saved.connect(self.show_saved_pick)
        self.suggestions.practice_saved.connect(self.show_saved_pick)
        self.tabs.currentChanged.connect(self.on_tab)
        layout.addWidget(self.tabs)

    def open_archive(self):
        self.refresh_archive();self.archive.show();self.archive.raise_()

    def refresh_archive(self,*_):
        self.archive_stack.setCurrentIndex(self.archive_choice.currentIndex())
        page=self.archive_stack.currentWidget()
        if page in (self.chat_ledger,self.ledger):page.refresh()
        elif getattr(self,'latest_snapshot',None) is not None:page.update_snapshot(self.latest_snapshot)
        else:page.unavailable('No verified earlier publication is available. Current models are in Players.')

    def update_snapshot(self, snapshot):
        self.latest_snapshot=snapshot
        self.approved.update_snapshot(snapshot)
        if self.tabs.currentWidget() is self.experimental:self.experimental.update_snapshot(snapshot)
        if self.tabs.currentWidget() is self.suggestions:self.suggestions.update_snapshot(snapshot)
        if self.tabs.currentWidget() is self.ledger:
            self.ledger.refresh()
        if self.tabs.currentWidget() is self.chat_ledger:
            self.chat_ledger.refresh()
        if self.tabs.currentWidget() is self.my_picks:
            self.my_picks.refresh()

    def on_tab(self, *_args):
        if self.tabs.currentWidget() is self.live:self.live.start()
        if self.tabs.currentWidget() is self.experimental:self.experimental.update_snapshot(getattr(self,'latest_snapshot',None))
        if self.tabs.currentWidget() is self.suggestions:self.suggestions.update_snapshot(getattr(self,'latest_snapshot',None))
        if self.tabs.currentWidget() is self.ledger:
            self.ledger.refresh()
        if self.tabs.currentWidget() is self.chat_ledger:
            self.chat_ledger.refresh()
        if self.tabs.currentWidget() is self.my_picks:
            self.my_picks.refresh()

    def show_saved_pick(self, entry):
        self.tabs.setCurrentWidget(self.my_picks)
        self.my_picks.show_receipt(entry)

    def unavailable(self, message):
        self.approved.unavailable(message)
        self.experimental.unavailable(message)
        self.suggestions.unavailable(message)
        self.ledger.table.set_frame(pd.DataFrame())
        self.ledger.status.setText(message)
