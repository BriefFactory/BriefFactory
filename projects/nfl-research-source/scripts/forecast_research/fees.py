"""Decision-only Kalshi taker fees from archived schedule and series metadata."""
import json
import math
from decimal import Decimal, ROUND_CEILING
from forecast_v2.evidence import digest

def capture(folder,series,fetch,root=None):
    """Failures stay explicit; never default an unknown series multiplier to one."""
    try:
        path=folder/(series+'-fee-series.json')
        path.write_bytes(fetch('https://external-api.kalshi.com/trade-api/v2/series/'+series))
        value=json.loads(path.read_text())['series']
        if value['ticker']!=series or value['fee_type'] not in {'quadratic','quadratic_with_maker_fees'}:raise ValueError('Unsupported fee rule')
        multiplier=float(value['fee_multiplier'])
        if not math.isfinite(multiplier) or multiplier<0:raise ValueError('Invalid fee multiplier')
        from .fee_schedule import obtain
        evidence=obtain(root,folder,fetch)
        return dict(fee_type=value['fee_type'],fee_multiplier=multiplier,fee_series_sha256=digest(path),
            fee_status='VERIFIED_SCHEDULE_AND_CURRENT_SERIES',**evidence)
    except Exception as exc:return dict(fee_status='UNVERIFIED_'+type(exc).__name__)


def taker(quote,price,contracts=1):
    if quote.get('venue')!='kalshi' or quote.get('fee_formula')!='2026-07-07-taker-centicent':return None
    if not quote.get('fee_schedule_sha256') or not quote.get('fee_series_sha256'):return None
    if quote.get('fee_schedule_observed_at_utc'):
        from datetime import datetime,timezone,timedelta
        try:age=datetime.now(timezone.utc)-datetime.fromisoformat(quote['fee_schedule_observed_at_utc'])
        except (ValueError,TypeError):return None
        if not timedelta(0)<=age<=timedelta(hours=72):return None
    p=Decimal(str(price));c=Decimal(str(contracts));m=Decimal(str(quote['fee_multiplier']))
    if not 0<p<1 or c<=0 or m<0:return None
    cost=p*c;fee=m*Decimal('.07')*c*p*(1-p)
    # Current schedule rounds combined cost to a centicent ($0.0001).
    return float((cost+fee).quantize(Decimal('.0001'),rounding=ROUND_CEILING)-cost)
