"""Parser-only synthetic boundaries; no signals, ledger, runtime or replay."""
from copy import deepcopy
from decimal import Decimal
from perp_comparisons import core

at = '2026-01-01T01:00:00+00:00'
ticker = 'KXBTCPERP'
end = int(core.clock(at).timestamp())
body = {'ticker': ticker, 'candlesticks': [
    {'end_period_ts': end - offset * 60, 'bid': {'close': '8'}, 'ask': {'close': '8.0002'}}
    for offset in range(61)]}
market = {'ticker': ticker, 'leverage_estimate': '5',
          'long_leverage_estimates': {'example': '4'}}
risk = {'initial_margin_multiplier': {ticker: '1.3'}}

def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Malformed nested shape was accepted')

for bad in (None, True, [], 'invalid', 42):
    for side in ('bid', 'ask'):
        malformed = deepcopy(body)
        malformed['candlesticks'][20][side] = bad
        rejects(lambda: core.candles(malformed, ticker, at))
    rejects(lambda: core.margin(market, {'initial_margin_multiplier': bad}, 1, '25'))

assert core.candles(body, ticker, at) == [(end - offset * 60, 8.0001) for offset in reversed(range(61))]
assert core.margin(market, risk, 1, '25')['initial'] == '8.13'
assert core.margin(market, risk, 1, Decimal('0'))['initial'] == '0.00'
assert body['candlesticks'][20]['bid'] == {'close': '8'}
print('PASS: malformed nested candle/margin shapes raise ValueError; valid boundaries retained. No strategy, payoff, ledger or replay.')
