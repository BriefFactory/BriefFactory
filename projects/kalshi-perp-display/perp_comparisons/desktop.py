"""Plain-English native read-only window. No database or order controls."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from .core import ASSETS
ROOT = Path(__file__).resolve().parent / 'sample-exports'
DEFAULT_RUN = ROOT / 'original'
COVERAGE_RUN = ROOT / 'coverage'
SCREEN = ROOT / 'screen'

EXPLANATIONS = {
    'movement_too_small_for_costs': 'Recent movement is too small to justify the spread and both trading fees.',
    'rule_no_signal': 'This strategy has no qualifying setup right now.',
    'near_funding_boundary': 'Waiting until the scheduled funding payment passes; avoids opening a 60-minute trade just before funding.',
    'funding_unknown': 'Funding information is unavailable. New entries wait; existing exits continue.',
    'final_funding_pending_no_new_risk': 'A scheduled final funding receipt is still missing. Profit is not assumed complete.',
    'remaining_loss_budget_reserved': 'The remaining experiment loss allowance is reserved for existing positions.',
    'comparison_loss_budget_ended': 'This rule has reached its $50 experiment loss limit. Observation and exits continue.',
    'waiting_for_next_decision': 'Watching prices; strategy decisions happen every five minutes.',
    'insufficient_two_way_depth_or_IOC_no_fill': 'The delayed book cannot fill this fixed request conservatively. No trade is invented.',
    'simulated_entry': 'A simulated position was opened using the delayed, observed order book.',
    'cash_control_no_entries': 'Cash benchmark: deliberately makes no trades.',
    'spread_too_wide': 'The bid/ask gap exceeds the frozen entry limit.',
    'fee_snapshot_expired': 'Fee evidence needs refreshing before new entries. Existing exits continue.',
    'holding': 'Position remains open until its exit rule is met.',
    'owned_market_mark_stale': 'Another held asset has an old price. New risk waits for fresh observations.',
    'candle_window_incomplete': 'The strict test needs every minute of the last hour. Missing minutes stay missing.',
    'candle_coverage_or_horizon_missing': 'The coverage comparison needs at least 55 observed minutes and exact 5-, 20- and 60-minute endpoints.',
    'candle_gap_too_large': 'A price gap exceeds two minutes. New entries wait; exits continue.',
    'exchange_closed': 'Exchange is closed. Positions and last marks are retained, with no invented fills.',
}


def plain(reason):
    if reason is None: return 'Inputs usable.'
    return EXPLANATIONS.get(reason, str(reason).replace('_', ' '))


def money(x):
    if isinstance(x, bool): return 'unavailable'
    try:
        value = float(x)
        return f'${value:,.2f}' if math.isfinite(value) else 'unavailable'
    except (TypeError, ValueError, OverflowError):
        return 'unavailable'


def views(s, screen):
    overview = ['WHAT THIS TEST DOES',
                'We test Bitcoin, Ethereum, gold and Solana perpetuals using actual public Kalshi books.',
                'Momentum follows a sustained move. Reversal looks for a stretched move beginning to turn.',
                'Book confirmation requires momentum plus more displayed liquidity on the supporting side.',
                'Long-only buys without a directional forecast. Cash control makes no trades.', '',
                'MONEY AND RESULTS',
                'Each rule has one separate $300 simulated bank shared across all four assets.',
                'These are alternative experiments. Do not add their balances or profits together.',
                '$25 maximum per asset position, $100 aggregate notional ceiling; the remaining $50 loss allowance further limits entries.',
                'No automatic top-ups. 1x collateral, half displayed depth, whole lots, and fees on both entry and exit.',
                'Only realized price P&L, fees and FINAL funding change cash. Collateral is money held, not a loss.', '',
                'WHERE WE ARE', f"{s['cycles']} asset observations; {s['decisions']} prospective decision populations."]
    for name, b in s['books'].items():
        overview.append(f"{name.replace('_',' ').title()}: net equity {money(b['net'])}; closed {b['closed']}; open {len(b['positions'])}; fees {money(b['fees'])}; final funding {money(b['funding'])}.")
    overview += ['', 'No strategy has been proven profitable. Small early results are insufficient evidence.',
                 'US500 and the existing binary-crypto books are separate and unchanged.',
                 'Live trading is disabled. Closing this window leaves the observer running.']
    assets = []
    for t, expected in ASSETS.items():
        a = s['assets'].get(t, {})
        assets += [expected['name'].upper(), f"Last observation: {a.get('at','waiting')}",
                   f"Spread: {a.get('spread_bps',0):.2f} basis points (1 basis point = 0.01%).",
                   f"Market/input status: {plain(a.get('hold') or a.get('entry_hold') or a.get('input_error'))}",
                   f"Candle coverage: {a.get('candle_coverage', 'not yet observed')}",
                   f"Next funding: {a.get('next_funding_at','not yet verified')}"]
        for rule, result in a.get('last_entry_reasons', a.get('outcomes', {})).items(): assets.append(f"  {rule.replace('_',' ').title()}: {plain(result)}")
        for rule, b in s['books'].items():
            result = b['by_asset'].get(t)
            if result:
                net = float(result['gross']) - float(result['fees']) + float(result['funding'])
                assets.append(f"  {rule.replace('_',' ').title()} accounting contribution: {money(net)}; closed positions {result['closed']}. Includes fees already paid on any open position.")
        assets.append('Entry decision counts by reason: ' + str(a.get('entry_reason_counts', {})))
        assets.append('')
    economics = ['CURRENT SCREEN — A SNAPSHOT, NOT A LIQUIDITY GUARANTEE',
                 'Fees use the published Kalshi Prime entry tier, rounded up to cents per simulated IOC.',
                 'Crypto: 0.12% per side. Gold: 0.0072% per side.',
                 'Actual future funding is separate. An estimate never credits or debits cash.',
                 f"Fee snapshot valid until: {s['fee_valid_until']}",
                 'Margin is a conservative public estimate, not a certified account liquidation calculation.', '']
    for a in screen.get('assets', []):
        economics += [f"{a['name']}: {a['whole_lot_underlying']} underlying units per whole API lot.",
                      f"Spread {a['spread_bps']:.2f} bps; screened request {a['sample_requested']} lots; half-depth fills {a['sample_filled']}.",
                      f"Screened immediate round-trip loss, including fees: {money(a['instant_roundtrip_loss'])}.",
                      f"Public long initial margin at $25 notional: {money(a['long_margin_at_25']['initial'])}; our collateral: $25.00.", '']
    trades = ['Recent completed positions (funding is reported separately by asset):', '']
    for row in reversed(s['recent_trades']):
        trades.append(f"{row['closed_at']} | {ASSETS[row['ticker']]['name']} | {row['strategy']} | {'Long' if row['side']==1 else 'Short'} | net before funding {money(row['net_before_funding'])} | {plain(row['reason'])}")
    if not s['recent_trades']: trades.append('No completed positions yet. Waiting is a valid experiment result.')
    positions = ['OPEN POSITIONS — LAST OBSERVED EXIT-SIDE MARKS', '']
    for rule, b in s['books'].items():
        positions.append(f"{rule}: cash {money(b['cash'])}, collateral held {money(b['collateral'])}, free equity {money(b['free'])}.")
        for t, pos in b['positions'].items(): positions.append(f"  {ASSETS[t]['name']} {'Long' if pos['side']==1 else 'Short'}, {pos['quantity']} lots; opened {pos['opened_at']}; entry notional {money(pos['basis'])}; exit pending: {pos.get('exit_pending','no')}.")
    scores = ['FORECAST CHECK — SEPARATE FROM TRADING PROFIT',
              'Every frozen directional signal is checked against a later 60-minute midpoint, including signals that were not traded.',
              'Only a future observation within 90 seconds of the target is used. Missed targets stay missing.',
              'These overlapping five-minute decisions are correlated. They are not independent proof of skill.', '']
    for rule, r in s['forecast_scores'].items(): scores.append(f"{rule}: {r['correct']} correct out of {r['n']} directional forecasts.")
    for ticker, rows in s.get('scores_by_asset', {}).items():
        scores.append('\n' + ASSETS[ticker]['name'])
        for rule, r in rows.items(): scores.append(f"  {rule}: {r['correct']} / {r['n']}.")
    scores.append(f"Missing horizon observations: {s['missing_horizon']}.")
    scores += ['Whole-bank results include each rule\'s selection, skipped entries and fills.',
               'Different trade counts are not a matched proof that one entry rule is better.']
    return {'Overview': '\n'.join(overview), 'Markets / reasons': '\n'.join(assets),
            'Open positions': '\n'.join(positions), 'Results': '\n'.join(trades),
            'Costs / margin': '\n'.join(economics), 'Forecast checks': '\n'.join(scores), 'Coverage test': coverage_view()}


def coverage_view():
    lines = ['SEPARATE PROSPECTIVE TEST — ORIGINAL BOOKS UNCHANGED',
             'This test asks whether the strict minute-data requirement and volatility-to-cost veto discard useful trades.',
             'It uses only observed prices: at least 55 of 61 minutes, exact 5/20/60-minute endpoints, and no gap over two minutes.',
             'Gap returns use actual elapsed time. No missing price is invented; the approximation remains uncalibrated.',
             'The volatility-to-cost veto is removed here only. Directional setup, fresh depth, fees, funding, margin and loss-budget checks still apply.',
             'One independent $300 comparison bank per rule. This is new experimental capital, not a top-up or profit in the original banks.',
             'Ends after seven days or the rule loss allowance. No automatic promotion or live trading.', '']
    try:
        s = json.loads((COVERAGE_RUN/'status.json').read_text())
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(s['heartbeat'])).total_seconds()
        lines += [f"Status: {s['phase']}; update {age:.0f}s ago; error {s.get('error') or 'none'}."]
        for rule, b in s['books'].items():
            lines += [f"{rule}: net equity {money(b['net'])}; closed {b['closed']}; open {len(b['positions'])}; fees {money(b['fees'])}."]
        for t, a in s['assets'].items():
            lines += [f"{ASSETS[t]['name']}: {plain(a.get('hold') or a.get('entry_hold') or a.get('input_error'))}; coverage {a.get('candle_coverage')}; last decisions {a.get('last_entry_reasons', {})}."]
    except (OSError, ValueError, KeyError):
        lines += ['No verified coverage-test status yet. Its absence is not a profit or a trade.']
    return '\n'.join(lines)


def main():
    app = tk.Tk(); app.title('Kalshi · Perp Comparisons'); app.geometry('1180x820'); app.configure(bg='#0c131e')
    style = ttk.Style(app); style.theme_use('clam'); style.configure('TFrame', background='#0c131e'); style.configure('TNotebook', background='#0c131e')
    tk.Label(app, text='PERP COMPARISONS', font=('Segoe UI', 25, 'bold'), bg='#0c131e', fg='white').pack(anchor='w', padx=24, pady=(20,8))
    tk.Label(app, text='BTC + ETH + Gold + SOL · Separate simulated comparisons · 1x collateral · LIVE DISABLED', font=('Segoe UI', 11), bg='#0c131e', fg='#59dfb1').pack(anchor='w', padx=24)
    health = tk.Label(app, text='Loading retained status...', font=('Segoe UI', 12), bg='#0c131e', fg='#dfe9f7'); health.pack(anchor='w', padx=24, pady=15)
    ttk.Button(app, text='Open evidence folder', command=lambda: os.startfile(DEFAULT_RUN)).pack(anchor='w', padx=24)
    notebook = ttk.Notebook(app); notebook.pack(fill='both', expand=True, padx=24, pady=15)
    tabs = {}
    for title in ['Overview', 'Markets / reasons', 'Open positions', 'Results', 'Costs / margin', 'Forecast checks', 'Coverage test']:
        f = ttk.Frame(notebook); notebook.add(f, text=title)
        t = tk.Text(f, bg='#142030', fg='#dfe9f7', font=('Segoe UI', 12), wrap='word', padx=18, pady=18)
        bar = ttk.Scrollbar(f, command=t.yview); bar.pack(side='right', fill='y'); t.configure(yscrollcommand=bar.set); t.pack(fill='both', expand=True); tabs[title] = t
    tk.Label(app, text='Comparison-only results. No account, order or funding controls. US500 retains its original books.', bg='#0c131e', fg='#a9b9cc', font=('Segoe UI', 10)).pack(pady=(0,15))
    def refresh():
        try:
            s = json.loads((DEFAULT_RUN/'status.json').read_text()); age = (datetime.now(timezone.utc)-datetime.fromisoformat(s['heartbeat'])).total_seconds()
            health.configure(text=f"Observer: {s['phase']} · Updated {age:.0f}s ago · {s['decisions']} decisions" + (f" · {s['error']}" if s['error'] else ''), fg='#f49b90' if s['error'] or age>120 else '#59dfb1')
            screen = json.loads((SCREEN/'SCREEN_RESULTS.json').read_text())
            for title, value in views(s, screen).items():
                t = tabs[title]; y = t.yview(); t.configure(state='normal'); t.delete('1.0','end'); t.insert('end',value); t.configure(state='disabled'); t.yview_moveto(y[0])
        except (OSError, ValueError, KeyError, TypeError) as e: health.configure(text='Status needs attention: ' + str(e), fg='#efbd68')
        app.after(3000, refresh)
    refresh(); app.mainloop()


if __name__ == '__main__': main()
