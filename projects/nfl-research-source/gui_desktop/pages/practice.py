"""Short, explicit practice ticket and its automatically graded journal."""
import pandas as pd
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QComboBox, QDoubleSpinBox, QCheckBox, QLineEdit, QPushButton)
from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import label
from gui_desktop.presentation import BINARY, plain, local_time, availability
from gui_desktop.market_comparison import comparison, win_condition
from gui_desktop.widgets.dataframe_table import DataFrameTable
from paper_experiments import practice,core,suggestions,market_context
from gui_desktop.widgets.quote_refresh import QuoteRefresh


class PracticeTicket(QDialog):
    def __init__(self, context, candidate, parent=None):
        super().__init__(parent)
        self.context, self.candidate = context, candidate
        self.pricing_blocked = False
        self.saved_entry = None
        self.setWindowTitle('Save a paper pick')
        self.resize(650, 620)
        layout = QVBoxLayout(self)
        layout.addWidget(label('Save a paper pick', 'BrandTitle'))
        layout.addWidget(label(f"{candidate['display_name']} · {plain(candidate['prop_family'])}\n"
            f"{candidate['team']} vs {candidate['opponent']} · {local_time(candidate['kickoff_utc'])}", 'SectionTitle'))
        display = comparison(candidate)
        layout.addWidget(label(f"Market line: {display['Market line']} · Model guess: {display['Model guess']}", 'Callout'))
        layout.addWidget(label(f"{availability(candidate)}. This saves your own stat prediction. "
            'It does not place an order or count as an approved model recommendation. '
            'Confirmed non-participation voids the pick; missing results stay pending.'))
        if candidate.get('input_health_valid') is not True and candidate.get('input_health_valid') != True:
            layout.addWidget(label('Some forecast input checks are unresolved. This pick remains research only.', 'Callout'))
        form = QFormLayout()
        self.binary = candidate['prop_family'] in BINARY
        self.line = QDoubleSpinBox()
        self.line.setRange(-1001, 10000)
        self.line.setDecimals(2)
        self.line.setSpecialValueText('Enter your line')
        self.line.setAccessibleName('Practice line')
        value = candidate.get('market_line')
        self.line.setValue(1 if self.binary else float(value) if pd.notna(value) else -1001)
        self.line.setVisible(not self.binary)
        if not self.binary:
            form.addRow('1. Your line', self.line)
        self.rule = QComboBox()
        self.rule.addItem('Yes = at least the line (includes equality)', 'at_least')
        self.rule.addItem('Yes = strictly over the line', 'over')
        self.rule.setVisible(not self.binary)
        if not self.binary:
            form.addRow('Line rule', self.rule)
        self.side = QComboBox()
        self.side.setAccessibleName('Your paper pick side')
        self.side.addItem('Choose your pick…', None)
        self.side.addItem('Yes — event happens' if self.binary else 'Yes — reaches the line', 'yes')
        self.side.addItem('No — event does not happen' if self.binary else 'No — stays below the line', 'no')
        form.addRow('Your pick' if self.binary else '2. Your pick', self.side)
        self.stake = QDoubleSpinBox()
        self.stake.setRange(.01, 100)
        self.stake.setPrefix('$')
        self.stake.setValue(1)
        self.stake.setAccessibleName('Practice amount')
        form.addRow('Practice amount', self.stake)
        self.priced = QCheckBox('Also track hypothetical profit/loss (optional)')
        form.addRow(self.priced)
        self.quote_note=label('', 'Callout')
        self.refresh_quote_button=QPushButton('Refresh prices for this paper pick')
        self.refresh_quote_button.setVisible(bool(candidate.get('suggested_side')))
        self.refresh_quote_button.clicked.connect(self.refresh_prices)
        self.quote_refresh=QuoteRefresh(self)
        self.quote_refresh.completed.connect(self.prices_finished)
        self.finished.connect(lambda _:self.quote_refresh.stop())
        form.addRow(self.quote_note);form.addRow(self.refresh_quote_button)
        self.price = QDoubleSpinBox()
        self.price.setRange(0, 99.99)
        self.price.setDecimals(2)
        self.price.setSpecialValueText('Enter a price')
        self.price.setSuffix(' cents per $1 payout')
        self.price.setEnabled(False)
        self.price.setAccessibleName('Hypothetical entry price in cents')
        form.addRow('Your assumed price', self.price)
        self.fee=QDoubleSpinBox();self.fee.setRange(0,20);self.fee.setDecimals(2);self.fee.setSuffix(' cents per contract')
        self.fee.setAccessibleName('Assumed fee per contract')
        form.addRow('Assumed fee (optional)',self.fee)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText('Optional: why you like this pick')
        form.addRow('Note', self.notes)
        self.previous=None
        try:
            records=practice.read_picks(LANE_ROOT)
            superseded={r.get('supersedes_id') for r in records}
            self.previous=next((r for r in records if r['practice_id'] not in superseded and
                all(r[k]==candidate[k] for k in ('player_id','game_id','prop_family'))),None)
        except (OSError,ValueError): pass
        self.revision=QCheckBox('Revise my earlier pick (keep its original result)')
        self.revision.setVisible(self.previous is not None)
        self.revision_reason=QLineEdit()
        self.revision_reason.setPlaceholderText('Why change this pick? Required for a revision')
        self.revision_reason.setVisible(False)
        self.revision.toggled.connect(self.revision_reason.setVisible)
        form.addRow(self.revision); form.addRow(self.revision_reason)
        layout.addLayout(form)
        layout.addWidget(label('Without a price: track wins and losses. With a price: show a hypothetical '
            'return using your assumed price and fee. No attachments needed.'))
        self.summary = label('', 'Callout')
        layout.addWidget(self.summary)
        self.error = label('', 'SectionHint')
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        self.save = QPushButton('Save paper pick')
        self.save.setObjectName('PrimaryButton')
        self.save.setDefault(True)
        self.save.clicked.connect(self.record)
        buttons.addWidget(self.save)
        cancel = QPushButton('Cancel')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        self.side.currentIndexChanged.connect(self.preview)
        self.rule.currentIndexChanged.connect(self.preview)
        self.line.valueChanged.connect(self.preview)
        self.stake.valueChanged.connect(self.preview)
        self.price.valueChanged.connect(self.preview)
        self.priced.toggled.connect(self.price.setEnabled)
        self.priced.toggled.connect(self.preview)
        if candidate.get('suggested_side'):
            self.side.setCurrentIndex(self.side.findData(candidate['suggested_side']))
            self.rule.setCurrentIndex(self.rule.findData(candidate['comparator']))
            self.priced.setChecked(self.fresh_price());self.price.setValue(candidate['suggested_price']*100)
            self.fee.setValue(candidate.get('suggested_fee',0)*100)
            self.notes.setText('Suggested '+candidate.get('suggestion_version','research pick')+': '+candidate.get('reason',''))
        self.preview()
        self.price_timer=QTimer(self);self.price_timer.setInterval(5000)
        self.price_timer.timeout.connect(self.check_price_age);self.price_timer.start()

    def fresh_price(self):
        stamp=pd.to_datetime(self.candidate.get('retrieved_at_utc'),utc=True,errors='coerce')
        now=core.utcnow()
        return not self.pricing_blocked and not pd.isna(stamp) and now-pd.Timedelta(minutes=5)<=stamp<=now

    def check_price_age(self):
        if self.candidate.get('suggested_side') and not self.fresh_price():
            self.preview()

    def refresh_prices(self):
        self.refresh_quote_button.setEnabled(False)
        self.refresh_quote_button.setText('Refreshing prices…')
        self.quote_refresh.refresh()

    def prices_finished(self,success):
        self.refresh_quote_button.setEnabled(True)
        self.refresh_quote_button.setText('Refresh prices for this paper pick')
        if not success:
            self.error.setText('Could not refresh prices. You can still turn off profit/loss and save your prediction.')
            return
        try:
            selected=self.candidate
            kickoff=pd.Timestamp(selected['kickoff_utc'])
            if str(selected.get('model','')).startswith('football_'):
                from forecast_research.journal import load_context,suggestions as research_suggestions
                from gui_desktop.pages.football_picks import player_candidate
                context=load_context(LANE_ROOT)
                rows=[player_candidate(r,context) for r in research_suggestions(context,kickoff.tz_convert('America/New_York').date().isoformat(),suggestions.window_for(kickoff),core.utcnow())]
            else:
                context=market_context.load_context(LANE_ROOT)
                rows,_=suggestions.build(context,window=suggestions.window_for(kickoff),
                    day=kickoff.tz_convert('America/New_York').date().isoformat(),fee_allowance=self.fee.value()/100)
            current=next((r for r in rows if all(r[k]==selected[k] for k in ('forecast_id','market_ticker','suggested_side'))),None)
            if current is None:
                self.pricing_blocked=True
                self.priced.setChecked(False)
                raise ValueError('This pick no longer qualifies at the refreshed prices. You can still save your unpriced prediction, or choose a new idea from the board.')
            self.context=context;self.candidate=current;self.pricing_blocked=False
            self.price.setValue(current['suggested_price']*100)
            self.priced.setChecked(True);self.preview()
        except Exception as exc:self.error.setText(str(exc))

    def preview(self, *_):
        side = self.side.currentData()
        rule = self.rule.currentData()
        self.side.setItemText(1, 'Yes — event happens' if self.binary else ('Yes — reaches the line' if rule == 'at_least' else 'Yes — strictly above the line'))
        self.side.setItemText(2, 'No — event does not happen' if self.binary else ('No — stays below the line' if rule == 'at_least' else 'No — at or below the line'))
        valid = side is not None and self.line.value() >= -1000 and (not self.priced.isChecked() or self.price.value() > 0)
        if self.candidate.get('suggested_side'):
            fresh=self.fresh_price()
            self.quote_note.setText('Price checked '+local_time(self.candidate['retrieved_at_utc'])+'.'
                if fresh else 'The quoted price has expired. Save an unpriced prediction now, or refresh prices to track profit/loss. Your pick will not disappear.')
            if self.priced.isChecked() and not fresh:valid=False
        self.save.setEnabled(valid)
        self.error.clear()
        if not valid:
            self.summary.setText('Refresh prices or uncheck profit/loss to save this prediction.' if
                self.candidate.get('suggested_side') and self.priced.isChecked() and not self.fresh_price() else
                'Choose Yes or No and enter a line. If tracking profit/loss, enter your assumed price too.'
                                 if not self.binary else 'Choose Yes or No. If tracking profit/loss, enter your assumed price too.')
            return
        wins = win_condition(self.candidate['prop_family'], 'BUY_'+side.upper(), self.line.value(), rule)
        self.summary.setText(f"{self.candidate['display_name']} · {side.upper()} · {self.stake.value():.2f} practice dollars\n"
            f"Wins if: {wins}\nAfter saving, you will go directly to My paper picks. "
            'Results update from final game statistics when you refresh data.')

    def record(self):
        self.save.setEnabled(False)
        try:
            c = self.candidate
            self.saved_entry = practice.save_pick(LANE_ROOT, self.context.folder.name, c['forecast_id'],
                line=self.line.value(), side=self.side.currentData(), comparator=self.rule.currentData(),
                stake=self.stake.value(), entry_price=self.price.value()/100 if self.priced.isChecked() else None,
                notes=self.notes.text(), venue=c.get('venue') if c.get('has_contract') else None,
                ticker=c.get('market_ticker') if c.get('has_contract') else None,
                supersedes_id=self.previous['practice_id'] if self.revision.isChecked() and self.previous else None,
                revision_reason=self.revision_reason.text(),
                suggestion_snapshot=c.get('suggestion_snapshot'),scenario_fee=self.fee.value()/100,
                research_engine=str(c.get('model','')).startswith('football_'))
            self.accept()
        except Exception as exc:
            self.error.setText(f'Not saved: {exc}')
            self.save.setEnabled(True)


class MyPaperPicksPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(label('My paper picks', 'BrandTitle'))
        self.receipt = label('Your saved practice picks appear here immediately.', 'Callout')
        layout.addWidget(self.receipt)
        layout.addWidget(label('Practice predictions saved before kickoff. Final statistics determine wins and losses. '
            'Any dollar result is hypothetical and uses the recorded fee assumption; these records do not approve a model.'))
        controls = QHBoxLayout()
        self.family = QComboBox()
        self.family.addItem('All prop categories', None)
        self.family.currentIndexChanged.connect(self.filter)
        controls.addWidget(self.family)
        refresh = QPushButton('Update saved results')
        refresh.clicked.connect(self.refresh)
        controls.addWidget(refresh)
        layout.addLayout(controls)
        self.status = label('', 'SectionHint')
        layout.addWidget(self.status)
        self.table = DataFrameTable()
        layout.addWidget(self.table, 1)
        self.records = []
        self.exposure=label('', 'Callout')
        layout.addWidget(self.exposure)

    def show_receipt(self, entry):
        self.receipt.setText(f"Saved! {entry['display_name']} · {plain(entry['prop_family'])} · {entry['side'].upper()}\n"
            f"Recorded {local_time(entry['recorded_at_utc'])}. Receipt {entry['practice_id'][:8]}. Your pick is now tracked.")
        self.family.setCurrentIndex(0)
        self.refresh()

    def refresh(self, *_):
        try:
            from paper_experiments.published_results import read as published
            snapshot=published(LANE_ROOT,'practice')
            if snapshot is None or snapshot.get('source_ledger_matches') is False:
                self.records = practice.results(LANE_ROOT)
                from game_research.journal import results as game_results
                self.records += game_results(LANE_ROOT)
                from paper_experiments.screenshot_picks import results as screenshot_results
                self.records += screenshot_results(LANE_ROOT)
                if snapshot is not None:self.receipt.setText('Private results do not include the current saved picks yet. Showing the existing local result view; saved picks remain unchanged.')
            else:
                self.records=snapshot.get('rows',[])
                self.receipt.setText('Private paper results: '+snapshot['status'].replace('_',' ').lower()+'. Original saved picks remain unchanged.')
            selected = self.family.currentData()
            self.family.blockSignals(True)
            self.family.clear()
            self.family.addItem('All player and game categories', None)
            for family in sorted({r['prop_family'] for r in self.records}):
                self.family.addItem(plain(family), family)
            self.family.setCurrentIndex(max(0, self.family.findData(selected)))
            self.family.blockSignals(False)
            self.filter()
        except Exception as exc:
            self.records = []
            self.table.set_frame(pd.DataFrame())
            self.status.setText(f'Could not load results: {exc}')

    def filter(self, *_):
        records = [r for r in self.records if not self.family.currentData() or r['prop_family'] == self.family.currentData()]
        rows = []
        for r in records:
            grade = r['result']
            if r.get('source_type')=='USER_SCREENSHOT_POSITION':
                pick=' + '.join(f"{x['display_name']} 1+ TD" for x in r['legs']) if r['ticket_type']=='combo' else win_condition(r['prop_family'],'BUY_YES',r['line'],r['comparator'])
                rows.append({'Player / game':r['display_name'],'Prop':plain(r['prop_family']),'Your pick':pick,
                    'Model guess':'User selection','Result':grade['status'],'Actual':grade['actual'],
                    'Practice amount':f"${r['stake_usd']:.2f}",'Screenshot To win':f"${r['screenshot_to_win_usd']:.2f}",
                    'Hypothetical P/L':'Not inferred from screenshot','Game':r['game_id'],'Kickoff':local_time(r['kickoff_utc']),
                    'Saved':local_time(r['recorded_at_utc']),'Notes':r['notes'],'Result detail':grade['explanation']})
                continue
            if r.get('category') in {'winner','spread','total','team_total'}:
                f=r['forecast']
                rows.append({'Player / game':r['display_name'],'Prop':r['category'].replace('_',' ').title(),
                    'Your pick':f"{f[r['team_side']+'_team']} · {r['side'].upper()} · line {r['line']:g} · equality {r['equality']}",
                    'Model guess':round(f['model_total'] if r['category']=='total' else f[r['team_side']+'_estimate'] if r['category']=='team_total' else f['model_margin']*(1 if r['team_side']=='home' else -1),1),
                    'Result':grade['status'],'Actual':grade['actual'],'Practice amount':f"${r['stake_usd']:.2f}",
                    'Hypothetical P/L':'Outcome only' if r['scenario_entry_price'] is None else grade['scenario_pnl'],
                    'Game':r['display_name'],'Kickoff':local_time(r['kickoff_utc']),'Saved':local_time(r['recorded_at_utc']),
                    'Period':r['period'],'Model':r['model'],'Result detail':grade['explanation']})
                continue
            rows.append({'Player / game':r['display_name'], 'Prop':plain(r['prop_family']),
                'Your pick':win_condition(r['prop_family'], 'BUY_'+r['side'].upper(), r['line'], r['comparator']),
                'Model guess':comparison(r)['Model guess'], 'Result':grade['status'], 'Actual':grade['actual'],
                'Practice amount':f"${r['stake_usd']:.2f}",
                'Hypothetical P/L': 'Outcome only' if r['scenario_entry_price'] is None else
                    'Pending / void' if grade['scenario_pnl'] is None else f"${grade['scenario_pnl']:+.2f}",
                'Game':f"{r['team']} vs {r['opponent']}", 'Kickoff':local_time(r['kickoff_utc']),
                'Saved':local_time(r['recorded_at_utc']), 'Player status at save':availability(r),
                'Version':'Current' if r.get('is_current_version',True) else 'Earlier version — preserved',
                'Revision reason':r.get('revision_reason',''), 'Notes':r['notes'], 'Data notes':' '.join(r['warnings']), 'Result detail':grade['explanation']})
        self.table.set_frame(pd.DataFrame(rows))
        exposure_rows=[dict(r,player_id=r.get('player_id','GAME:'+r['game_id'])) for r in self.records]
        exposure=practice.concentration(exposure_rows)
        largest_game=max(exposure['by_game'].values(),default=0)
        largest_player=max(exposure['by_player'].values(),default=0)
        self.exposure.setText(f"Upcoming current picks: {exposure['current_picks']} · ${exposure['total_stake_usd']:.2f} practice stake · "
            f"Most on one game: ${largest_game:.2f} · Most on one selection subject: ${largest_player:.2f}\n"
            + exposure['correlated_exposure_note'])
        counts = {s:sum(r['result']['status']==s for r in records) for s in ('WIN','LOSS','PENDING','VOID')}
        self.status.setText(f"{len(records)} saved · {counts['WIN']} wins · {counts['LOSS']} losses · "
            f"{counts['PENDING']} pending · {counts['VOID']} void" if records else
            'No picks saved yet. Open Place a paper pick, select a starter, then click Save paper pick.')
