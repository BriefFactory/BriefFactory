"""Decision-only payout conventions; does not alter fitted score distributions."""
import math
from .models import probability as binary_probability


def probability(samples,market,line=0.,team_side='home',comparator='over',equality='no'):
    p=binary_probability(samples,market,line,team_side,comparator,'push' if equality=='half' else equality)
    tie=p['push'] if equality=='half' else 0.
    return dict(p,push=0. if equality=='half' else p['push'],tie=tie,
                yes_value=p['yes']+.5*tie,no_value=p['no']+.5*tie)


def settlement_value(record):
    """Return the final YES cash payout, including ties/fair-value settlements."""
    if not record or record.get('status') not in {'settled','finalized'} or record.get('is_provisional') is True:return None
    value=record.get('settlement_value_dollars')
    if value is not None:
        try:value=float(value)
        except (ValueError,TypeError):return None
        return value if math.isfinite(value) and 0<=value<=1 else None
    return {'yes':1.,'no':0.}.get(record.get('result'))
