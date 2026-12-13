"""Bounded, pure adapters for the two separate perp export experiments."""
from datetime import datetime

ASSETS=('KXBTCPERP','KXETHPERP','KXGOLDPERP','KXSOLPERP')
RULES=('momentum','reversal','book_confirmed','long_control','cash_control')
REASONS={
    'rule_no_signal':'no rule signal', 'cash_control_no_entries':'cash control stays out',
    'remaining_loss_budget_reserved':'remaining loss budget is reserved',
    'movement_too_small_for_costs':'movement is below the modeled cost hurdle',
    'simulated_IOC':'a simulated IOC attempt was recorded',
    'candle_gap':'candle coverage has a gap', 'candles_incomplete':'candle coverage is incomplete',
    'funding_unknown':'final funding is unresolved', 'fee_expired':'fee scenario expired',
}

def value(v):return v if type(v) in (str,int,float,bool) or v is None else None
def age_at(timestamp,now):
    try:
        date=datetime.fromisoformat(timestamp.replace('Z','+00:00'))
        return (now-date).total_seconds() if date.tzinfo else None
    except (AttributeError,TypeError,ValueError):return None

def normalize_perp(source, books):
    diagnostics=[];positions=[];assets={}
    for rule in RULES:
        raw=source.get('books',{}).get(rule) if isinstance(source.get('books'),dict) else None
        if not isinstance(raw,dict):continue
        entries=raw.get('positions');details=[]
        if isinstance(entries,dict):
            held=[(asset,p) for asset,p in entries.items() if asset in ASSETS and isinstance(p,dict)]
            books[rule]['open_positions']=len(held)
            for asset,p in held:
                side=p.get('side')
                positions.append(dict(ticker=asset,arm=rule,side={1:'LONG',-1:'SHORT'}.get(side,'unknown') if type(side) is int else 'unknown',quantity=value(p.get('quantity')),basis=value(p.get('basis'))))
                for key in ('opened_at','collateral','entry_fees','last_mark','last_mark_at','next_funding_at'):
                    if key in p:details.append((f'Position / {asset} / {key}',str(value(p[key]))[:180]))
        per_asset=raw.get('by_asset')
        if isinstance(per_asset,dict):
            for asset in ASSETS:
                item=per_asset.get(asset)
                if isinstance(item,dict):
                    details.extend((f'Asset accounting / {asset} / {k}',str(value(item[k]))[:180]) for k in ('closed','fees','funding','realized_net','gross','wins','losses') if k in item)
        books[rule]['details']=details[:80]
    for asset in ASSETS:
        raw=source.get('assets',{}).get(asset) if isinstance(source.get('assets'),dict) else None
        if not isinstance(raw,dict):continue
        item={k:value(raw[k]) for k in ('decision_count','funding_unknown','next_funding_at','spread_bps','bid','ask','quote_at') if k in raw}
        # Error bodies and arbitrary hold text are never copied.
        for key in ('hold','entry_hold','input_error','funding_error'):
            item[key+'_reported']=bool(raw.get(key))
        coverage=raw.get('candle_coverage')
        if isinstance(coverage,dict):item['coverage']={k:value(coverage[k]) for k in ('expected','observed','missing','latest_age_seconds') if k in coverage}
        reasons=raw.get('last_entry_reasons')
        if isinstance(reasons,dict):item['reasons']={rule:REASONS.get(reasons.get(rule),'other source-reported hold/attempt') for rule in RULES if rule in reasons}
        assets[asset]=item
        for key,v in item.items():
            if isinstance(v,dict):diagnostics.extend((f'{asset} / {key} / {k}',str(n)[:180]) for k,n in v.items())
            else:diagnostics.append((f'{asset} / {key}',str(v)[:180]))
    for rule in RULES:
        scores=source.get('forecast_scores',{}).get(rule) if isinstance(source.get('forecast_scores'),dict) else None
        if isinstance(scores,dict):diagnostics.extend((f'Direction checks, not P&L / {rule} / {k}',str(value(scores[k]))) for k in ('n','correct') if k in scores)
    return assets,positions,diagnostics

def normalize_evaluation(report, now, source):
    """Keep actual banks and retrospective counterfactual cohorts separately labeled."""
    timestamp=value(report.get('as_of'));rows=[]
    window=report.get('window') if isinstance(report.get('window'),dict) else {}
    rows.extend((f'Window / {k}',str(value(window[k]))) for k in ('start','end') if k in window)
    matched=report.get('matched_observations') if isinstance(report.get('matched_observations'),dict) else {}
    for key in ('broader_decisions','original_decisions','same_asset_bucket','same_asset_bucket_and_candle_end'):
        if key in matched:rows.append(('Matched observations / '+key,str(value(matched[key]))))
    groups={'original_actual':'Original actual', 'broader_actual':'Coverage actual', 'original_same_input_counterfactual':'Retrospective same-input counterfactual'}
    for group,label in groups.items():
        body=report.get(group)
        if not isinstance(body,dict):continue
        for rule in RULES:
            v=body.get(rule)
            if not isinstance(v,dict):continue
            for key in ('window_new_entries','window_new_closed','window_closed_net_before_funding','window_closed_entry_exit_fees','closed_fill_arithmetic_verified'):
                if key in v:rows.append((f'{label} / {rule} / {key}',str(value(v[key]))[:180]))
    rows.insert(0,('Scope','Dated research evaluation. Alternative books are not additive; open positions remain unresolved. Counterfactuals are retrospective.'))
    return dict(source=source,timestamp=timestamp,age=age_at(timestamp,now),matched=value(matched.get('same_asset_bucket_and_candle_end')),rows=rows)
