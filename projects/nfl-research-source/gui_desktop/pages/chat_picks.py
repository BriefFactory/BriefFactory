"""Visible grading of operator-authorized chat reconstructions."""
import pandas as pd
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QComboBox, QCheckBox
from gui_desktop.paths import LANE_ROOT
from gui_desktop.pages.daily import label
from gui_desktop.presentation import plain, local_time
from gui_desktop.market_comparison import price, comparison, unit
from gui_desktop.widgets.dataframe_table import DataFrameTable
from paper_experiments.chat_history import read_chat_records


class ChatPaperPicksPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addWidget(label('Chat paper picks', 'BrandTitle'))
        layout.addWidget(label('Reconstructed from recommendations after the games. Original messages and revisions are preserved. '
            'These are practice results, not executed fills or model-approval evidence.', 'Callout'))
        controls = QHBoxLayout()
        self.family = QComboBox()
        self.family.addItem('All prop categories', None)
        self.family.setAccessibleName('Chat paper-pick prop category')
        self.superseded = QCheckBox('Include replaced picks')
        self.superseded.setChecked(True)
        controls.addWidget(self.family)
        controls.addWidget(self.superseded)
        layout.addLayout(controls)
        self.status = label('', 'SectionHint')
        layout.addWidget(self.status)
        self.table = DataFrameTable()
        layout.addWidget(self.table, 1)
        layout.addWidget(label('Scenario P/L assumes $1 at the stated maximum entry price, before fees. '
            'No price means outcome tracking only. Replaced picks remain visible for accountability; '
            'uncheck Include replaced picks to see the final card.', 'Callout'))
        self.records = []
        self.family.currentIndexChanged.connect(self.filter)
        self.superseded.toggled.connect(self.filter)

    def refresh(self):
        try:
            self.records = read_chat_records(LANE_ROOT)
            selected = self.family.currentData()
            self.family.blockSignals(True)
            self.family.clear()
            self.family.addItem('All prop categories', None)
            for family in sorted({r['prop_family'] for r in self.records}):
                self.family.addItem(plain(family), family)
            self.family.setCurrentIndex(max(0, self.family.findData(selected)))
            self.family.blockSignals(False)
            self.filter()
        except Exception as exc:
            self.records = []
            self.table.set_frame(pd.DataFrame())
            self.status.setText(str(exc))

    def filter(self, *_args):
        records = [r for r in self.records if (not self.family.currentData() or r['prop_family'] == self.family.currentData())
                   and (self.superseded.isChecked() or r['final_card'])]
        rows = []
        for r in records:
            binary = r['prop_family'] == 'anytime_td'
            line = r['market_line']
            condition = ('Scores a TD' if binary else (f'{line:g}+ {unit(r["prop_family"])}' if r['side'] == 'yes'
                         else f'Below {line:g} {unit(r["prop_family"])}'))
            guess = comparison(dict(r, predicted_mean=r['diagnostic_combined_mean']))['Model guess']
            pnl = r.get('scenario_pnl_before_fees')
            rows.append({'Player':r['name'], 'Prop':plain(r['prop_family']), 'Paper pick':condition,
                         'Actual': ('Scored' if r['actual_outcome'] else 'No TD') if binary else r['actual_outcome'],
                         'Result':r['result'], 'Version':'Final card' if r['final_card'] else 'Replaced',
                         'Model guess':guess, 'Entry limit':price(r.get('recommended_max_price')),
                         '$1 scenario P/L': 'No pregame price' if pnl is None else f'${pnl:+.2f}',
                         'Slate':r['slate'], 'Game':r['game_id'], 'Recommended':local_time(r['recommended_at_utc']),
                         'Added to ledger':local_time(r['reconstructed_at_utc'])})
        self.table.set_frame(pd.DataFrame(rows))
        for col, width in enumerate((160, 150, 165, 75, 75, 95, 130, 95, 130)):
            if col < len(self.table.current_frame().columns):
                self.table.setColumnWidth(col, width)
        wins = sum(r['result'] == 'WIN' for r in records)
        priced = [r for r in records if r.get('scenario_pnl_before_fees') is not None]
        self.status.setText(f'{len(records)} picks shown · {wins} wins / {len(records)-wins} losses · '
            f'{len(priced)} priced · ${sum(r["scenario_pnl_before_fees"] for r in priced):+.2f} in the $1 scenario before fees · '
            f'{len(records)-len(priced)} outcome-only picks')
