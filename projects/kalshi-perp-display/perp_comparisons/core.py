"""Whole API lots, dollar-per-lot prices, Decimal fees and conservative margin.

The generic arithmetic follows the existing US500 conventions, without importing
or changing that lane. Public estimates do not certify account-specific margin.
"""
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import statistics

ZERO = Decimal(0)
ASSETS = {
    'KXBTCPERP': {'name': 'Bitcoin', 'asset_class': 'Crypto', 'contract_size': '.0001', 'rate': '.0012'},
    'KXETHPERP': {'name': 'Ethereum', 'asset_class': 'Crypto', 'contract_size': '.001', 'rate': '.0012'},
    'KXGOLDPERP': {'name': 'Gold', 'asset_class': 'Metals', 'contract_size': '.001', 'rate': '.000072'},
    'KXSOLPERP': {'name': 'Solana', 'asset_class': 'Crypto', 'contract_size': '.1', 'rate': '.0012'},
}
STRATEGIES = ('momentum', 'reversal', 'book_confirmed', 'long_control', 'cash_control')


def number(x, positive=False):
    if type(x) not in (str, int, float, Decimal) or len(str(x)) > 100:
        raise ValueError('number_invalid')
    try:
        d = Decimal(str(x))
    except InvalidOperation as e:
        raise ValueError('number_invalid') from e
    if not d.is_finite() or abs(d) > Decimal('1000000000') or (positive and d <= 0):
        raise ValueError('number_invalid')
    return d


def clock(x):
    if not isinstance(x, str):
        raise ValueError('clock_invalid')
    try:
        d = datetime.fromisoformat(x.replace('Z', '+00:00'))
        if d.tzinfo is None:
            raise ValueError('clock_invalid')
        return d.astimezone(timezone.utc)
    except (ValueError, OverflowError) as e:
        raise ValueError('clock_invalid') from e


def fresh(x, at, seconds=30):
    if not 0 <= (clock(at) - clock(x)).total_seconds() <= seconds:
        raise ValueError('receipt_stale_or_future')


def cents(x):
    return number(x).quantize(Decimal('.01'), rounding=ROUND_CEILING)


def fee(n, rate):
    n, rate = number(n), number(rate)
    if n < 0 or not 0 < rate <= Decimal('.01'):
        raise ValueError('fee_invalid')
    return cents(n * rate) if n else ZERO


def contract(m, ticker, at, *, marks=True):
    if ticker not in ASSETS or not isinstance(m, dict):
        raise ValueError('contract_invalid')
    expected = ASSETS[ticker]
    if m.get('ticker') != ticker or m.get('asset_class') != expected['asset_class']:
        raise ValueError('contract_foreign')
    if number(m.get('contract_size'), True) != number(expected['contract_size']):
        raise ValueError('contract_size_changed')
    if number(m.get('underlying_multiplier'), True) != 1 or number(m.get('tick_size'), True) != Decimal('.0001'):
        raise ValueError('contract_units_changed')
    if m.get('fractional_trading_enabled') is not False or type(m.get('market_version')) is not int or m['market_version'] != 1:
        raise ValueError('contract_domain_changed')
    s = m.get('schedule')
    if s is not None and (not isinstance(s, dict) or type(s.get('is_open')) is not bool):
        raise ValueError('schedule_invalid')
    if m.get('status') != 'active' or s is not None and s['is_open'] is False:
        raise ValueError('exchange_closed')
    if s is not None and s.get('next_close_ts') is not None:
        if type(s['next_close_ts']) is not int:
            raise ValueError('schedule_clock_invalid')
        if s['next_close_ts'] <= clock(at).timestamp():
            raise ValueError('exchange_closed')
    if marks:
        for key in ('reference_price', 'liquidation_mark_price', 'settlement_mark_price'):
            rec = m.get(key)
            if not isinstance(rec, dict) or type(rec.get('ts_ms')) is not int or not 0 < rec['ts_ms'] < 10**14:
                raise ValueError('mark_invalid')
            number(rec.get('price'), True)
            age = clock(at).timestamp() - rec['ts_ms'] / 1000
            if not -2 <= age <= (120 if key == 'reference_price' else 30):
                raise ValueError('mark_stale')
    return m


def book(payload, market, received, at):
    fresh(received, at)
    if not isinstance(payload, dict) or not isinstance(payload.get('orderbook'), dict):
        raise ValueError('book_invalid')
    if payload.get('ticker', market['ticker']) != market['ticker']:
        raise ValueError('book_foreign')
    out = {}
    for side in ('bids', 'asks'):
        rows = payload['orderbook'].get(side)
        if not isinstance(rows, list) or not 0 < len(rows) <= 100:
            raise ValueError('book_empty')
        seen, parsed = set(), []
        for row in rows:
            if not isinstance(row, list) or len(row) != 2:
                raise ValueError('level_invalid')
            p, q = number(row[0], True), number(row[1], True)
            if p % number(market['tick_size'], True) or q != q.to_integral_value() or p in seen:
                raise ValueError('tick_or_lot_invalid')
            seen.add(p)
            parsed.append((p, int(q)))
        out[side] = sorted(parsed, reverse=side == 'bids')
    if out['bids'][0][0] >= out['asks'][0][0]:
        raise ValueError('book_crossed')
    return out


def sweep(depth, buy, qty, limit=None):
    if type(buy) is not bool or type(qty) is not int or not 0 <= qty <= 10000:
        raise ValueError('quantity_invalid')
    fills, left = [], qty
    levels = depth['asks' if buy else 'bids']
    best = levels[0][0]
    for p, shown in levels:
        # A fixed IOC limit, no fills outside 5bps of the fresh touch.
        if abs(p / best - 1) > Decimal('.0005') or limit is not None and (p > limit if buy else p < limit):
            break
        q = min(left, shown // 2)
        if q:
            fills.append({'quantity': q, 'price': str(p)})
            left -= q
        if not left:
            break
    return fills, left


def fill_totals(fills, rate):
    qty = sum(x['quantity'] for x in fills)
    n = sum((number(x['price'], True) * x['quantity'] for x in fills), ZERO)
    return qty, n, fee(n, rate)


def margin(market, risk, side, notional):
    if type(side) is not int or side not in (-1, 1) or not isinstance(risk, dict):
        raise ValueError('margin_invalid')
    estimates = market.get('long_leverage_estimates' if side == 1 else 'short_leverage_estimates')
    if not isinstance(estimates, dict) or not estimates:
        raise ValueError('margin_missing')
    values = [number(x, True) for x in estimates.values()] + [number(market.get('leverage_estimate'), True)]
    n = number(notional)
    if n < 0:
        raise ValueError('notional_invalid')
    multipliers = risk.get('initial_margin_multiplier', {})
    if not isinstance(multipliers, dict):
        raise ValueError('margin_invalid')
    mult = number(multipliers.get(market['ticker']), True)
    maintenance = n / min(values)
    initial = maintenance * mult
    return {'maintenance': str(cents(maintenance)), 'initial': str(cents(initial)),
            'collateral': str(cents(max(n, initial))), 'leverage': 1,
            'meaning': 'Conservative public estimate; no account offsets or certified liquidation price.'}


def candles(body, ticker, at, policy='contiguous_v1'):
    if policy not in ('contiguous_v1', 'observed_sparse.v1'):
        raise ValueError('candle_policy_invalid')
    if not isinstance(body, dict) or body.get('ticker') != ticker or not isinstance(body.get('candlesticks'), list):
        raise ValueError('candles_foreign_or_invalid')
    if len(body['candlesticks']) > 200:
        raise ValueError('candle_count_invalid')
    end = int(clock(at).timestamp()) // 60 * 60
    points, seen = [], set()
    for row in body['candlesticks']:
        if not isinstance(row, dict) or type(row.get('end_period_ts')) is not int:
            raise ValueError('candle_invalid')
        t = row['end_period_ts']
        if t in seen or t % 60:
            raise ValueError('candle_clock_invalid')
        seen.add(t)
        if t > end:
            continue
        bid_row, ask_row = row.get('bid'), row.get('ask')
        if not isinstance(bid_row, dict) or not isinstance(ask_row, dict):
            raise ValueError('candle_invalid')
        bid = number(bid_row.get('close'), True)
        ask = number(ask_row.get('close'), True)
        if bid > ask:
            raise ValueError('candle_crossed')
        points.append((t, float((bid + ask) / 2)))
    points.sort()
    if policy == 'observed_sparse.v1':
        if not points or end - points[-1][0] > 120:
            raise ValueError('candle_window_stale')
        last = points[-1][0]
        points = [p for p in points if last - 3600 <= p[0] <= last]
        times = {t for t, _ in points}
        if len(points) < 55 or any(last - d not in times for d in (0, 300, 1200, 3600)):
            raise ValueError('candle_coverage_or_horizon_missing')
        if any(b[0] - a[0] > 120 for a, b in zip(points, points[1:])):
            raise ValueError('candle_gap_too_large')
        return points
    points = points[-61:]
    if len(points) != 61 or end - points[-1][0] > 120 or any(b[0] - a[0] != 60 for a, b in zip(points, points[1:])):
        raise ValueError('candle_window_incomplete')
    return points


def signals(points, depth, policy='contiguous_v1'):
    prices = [p for _, p in points]
    if policy == 'observed_sparse.v1':
        lookup = dict(points); last = points[-1][0]
        r20, r5 = prices[-1] / lookup[last - 1200] - 1, prices[-1] / lookup[last - 300] - 1
    else:
        r20, r5 = prices[-1] / prices[-21] - 1, prices[-1] / prices[-6] - 1
    mean, std = statistics.mean(prices), statistics.pstdev(prices)
    z = (prices[-1] - mean) / std if std else 0
    returns = [b / a - 1 for a, b in zip(prices, prices[1:])]
    if policy == 'observed_sparse.v1':
        returns = [r / ((b[0] - a[0]) / 60) ** .5 for r, a, b in zip(returns, points, points[1:])]
    volatility = statistics.pstdev(returns) * (60 ** .5)
    bids, asks = sum(q for _, q in depth['bids'][:5]), sum(q for _, q in depth['asks'][:5])
    imbalance = (bids - asks) / (bids + asks)
    momentum = (1 if r20 > 0 else -1) if abs(r20) >= .001 and r20 * r5 > 0 else 0
    reversal = -1 if z >= 1.5 and r5 < 0 else 1 if z <= -1.5 and r5 > 0 else 0
    result = {'sides': {'momentum': momentum, 'reversal': reversal,
                     'book_confirmed': momentum if momentum * imbalance >= .15 else 0,
                     'long_control': 1, 'cash_control': 0},
            'return_20m': r20, 'return_5m': r5, 'z_60m': z,
            'volatility_60m': volatility, 'imbalance_top5': imbalance,
            'input_end': points[-1][0], 'trained': False}
    if policy == 'observed_sparse.v1':
        result.update(input_policy=policy, observed_minutes=len(points), missing_minutes=61-len(points),
                      max_gap_seconds=max(b[0]-a[0] for a,b in zip(points,points[1:])),
                      approximation='Observed quote midpoints only; gap returns normalized by elapsed time. No filled-in prices. Uncalibrated sparse-sample z-score.')
    return result


def candle_coverage(body, at):
    """Diagnostic only; these counts never make an invalid candle usable."""
    end = int(clock(at).timestamp()) // 60 * 60
    rows = body.get('candlesticks', []) if isinstance(body, dict) else []
    times = sorted({x['end_period_ts'] for x in rows if isinstance(x, dict) and type(x.get('end_period_ts')) is int and x['end_period_ts'] <= end})
    times = [t for t in times if times and times[-1]-3600 <= t]
    return {'observed':len(times), 'expected':61, 'missing':max(0,61-len(times)),
            'latest_age_seconds':end-times[-1] if times else None,
            'gaps_seconds':[b-a for a,b in zip(times,times[1:]) if b-a!=60]}


def funding_rows(body, ticker, at):
    if not isinstance(body, dict) or not isinstance(body.get('funding_rates'), list) or len(body['funding_rates']) > 2000:
        raise ValueError('funding_invalid')
    result, seen = [], set()
    for row in body['funding_rates']:
        if not isinstance(row, dict) or row.get('market_ticker') != ticker:
            raise ValueError('funding_foreign')
        t = clock(row.get('funding_time'))
        if t > clock(at) or t in seen:
            raise ValueError('funding_clock_invalid')
        rate, mark = number(row.get('funding_rate')), number(row.get('mark_price'), True)
        if abs(rate) > Decimal('.02'):
            raise ValueError('funding_rate_invalid')
        seen.add(t)
        result.append({'market_ticker': ticker, 'funding_time': t.isoformat(), 'funding_rate': str(rate), 'mark_price': str(mark)})
    return sorted(result, key=lambda x: x['funding_time'])


def funding_estimate(body, ticker, at):
    if not isinstance(body, dict) or body.get('market_ticker') != ticker:
        raise ValueError('funding_estimate_foreign')
    fresh(body.get('computed_time'), at, 120)
    next_at = clock(body.get('next_funding_time'))
    if not clock(at) < next_at or (next_at - clock(at)).total_seconds() > 172800:
        raise ValueError('funding_estimate_clock_invalid')
    if abs(number(body.get('funding_rate'))) > Decimal('.02'):
        raise ValueError('funding_estimate_invalid')
    number(body.get('mark_price'), True)
    return next_at
