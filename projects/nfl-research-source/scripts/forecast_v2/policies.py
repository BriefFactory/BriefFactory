"""Game-specific availability, exact-event settlement, quotes and exposure gates."""
import math
import pandas as pd
from .distributions import cash_ev


def availability(player, game, rosters, inactives, asof, overrides=None):
    asof = pd.Timestamp(asof); kickoff = pd.Timestamp(game['kickoff_utc'])
    result = {'status':'UNKNOWN','roster_member':False,'game_active':False,'starter':False,
              'reason':'NO_EXACT_WEEK_ROSTER'}
    if rosters.empty:
        return result
    r = rosters.rename(columns={'gsis_id':'player_id'})
    selected = r.loc[(r.player_id.astype(str)==str(player)) & (r.team==game['team']) &
                     (r.season==game['season']) & (r.week==game['week'])]
    if len(selected)!=1:
        return result
    row = selected.iloc[0]
    observed = pd.to_datetime(row.get('source_observed_at_utc'),utc=True,errors='coerce')
    if pd.isna(observed) or observed>asof or asof-observed>pd.Timedelta(hours=30):
        return dict(result,reason='ROSTER_STALE_OR_UNTIMED')
    team_active = r.loc[(r.team==game['team']) & (r.season==game['season']) &
                        (r.week==game['week']) & r.status.isin(['ACT','ACTIVE'])]
    if len(team_active)>55:
        return dict(result,reason='IMPLAUSIBLE_ACTIVE_ROSTER')
    if row.get('status') not in {'ACT','ACTIVE'}:
        return dict(result,status='UNAVAILABLE',reason='NOT_ACTIVE_ROSTER')
    result.update(roster_member=True,status='ROSTER_MEMBER',reason='GAME_ACTIVE_NOT_CONFIRMED')
    sources = [] if inactives is None or inactives.empty else inactives.to_dict('records')
    sources += overrides or []
    # Apply older reports first; a later inactive supersedes an earlier starter.
    # When timestamps tie, the restrictive report wins.
    def source_order(item):
        ts = pd.to_datetime(item.get('observed_at_utc', item.get('date_published')), utc=True, errors='coerce')
        priority = {'STARTER':0,'ACTIVE':0,'INJURY_UNCERTAIN':1,'INACTIVE':2}.get(str(item.get('status')).upper(),1)
        return (ts.value if pd.notna(ts) else -1, priority)
    for item in sorted(sources, key=source_order):
        if str(item.get('player_id'))!=str(player) or item.get('team')!=game['team']:
            continue
        published = pd.to_datetime(item.get('observed_at_utc',item.get('date_published')),utc=True,errors='coerce')
        event = item.get('game_id')
        if event!=game['game_id'] or pd.isna(published) or not kickoff-pd.Timedelta(hours=48)<=published<=asof<kickoff:
            continue
        expiry = pd.to_datetime(item.get('expires_at_utc',kickoff),utc=True,errors='coerce')
        if pd.isna(expiry) or expiry<=asof:
            continue
        status = str(item.get('status','INACTIVE')).upper()
        result.update(status=status,game_active=status in {'ACTIVE','STARTER'},starter=status=='STARTER',
                      reason='EXACT_EVENT_REPORT',source_observed_at_utc=published.isoformat(),
                      source_sha256=item.get('source_sha256'),source_url=item.get('source_url'),
                      injury_designation=item.get('injury_designation'))
    return result


def adjudicate(fill, outcomes, rules):
    """Return an append-only decision. Legacy fills are never silently regraded."""
    pending = {'fill_key':fill.get('fill_key'),'status':'PENDING_VERIFICATION','pnl_usd':None}
    required = ['game_id','player_id','prop_family','rule_id','paper_entry_price','paper_side']
    if any(pd.isna(fill.get(key)) or str(fill.get(key))=='' for key in required):
        return dict(pending,reason='MISSING_IDENTITY_OR_CONTRACT')
    rule = rules.get(fill['rule_id'])
    if not rule or not rule.get('verified'):
        return dict(pending,reason='UNVERIFIED_RULE')
    if any(rule.get(key) is not None and rule[key]!=fill.get(key) for key in ('game_id','player_id','prop_family','market_ticker')):
        return dict(pending,reason='CONTRACT_IDENTITY_MISMATCH')
    if fill['paper_side'] not in {'BUY_YES','BUY_NO'}:
        return dict(pending,reason='INVALID_SIDE')
    if outcomes.empty:
        return dict(pending,reason='NO_EXACT_EVENT_OUTCOME')
    hit = outcomes.loc[(outcomes.game_id==fill['game_id']) &
                       (outcomes.player_id==fill['player_id']) &
                       (outcomes.prop_family==fill['prop_family'])]
    if len(hit)!=1:
        return dict(pending,reason='MISSING_OR_AMBIGUOUS_EXACT_EVENT_OUTCOME')
    outcome = hit.iloc[0]
    if not bool(outcome.get('event_final',False)) or not outcome.get('source_sha256'):
        return dict(pending,reason='FINAL_SOURCE_UNVERIFIED')
    if outcome.get('participation_flag')=='DNP':
        if rule.get('dnp')=='void':
            return dict(pending,status='VOID',pnl_usd=0.0,reason='CONTRACT_DNP_VOID',source_sha256=outcome.source_sha256)
        if rule.get('dnp')!='zero':
            return dict(pending,reason='DNP_RULE_UNKNOWN')
        actual = 0.0
    else:
        actual = outcome.get('official_outcome')
        if pd.isna(actual):
            return dict(pending,reason='MISSING_STATISTIC')
    try:
        line = float(fill['market_line']); price = float(fill['paper_entry_price'])
        stake = float(fill['stake_usd']); fee = float(fill['fee_per_contract'])
        comparator = rule['comparator']
        if comparator not in {'at_least','over'} or not all(math.isfinite(x) for x in (line,price,stake,fee)) or not 0<price<1 or stake<=0 or fee<0:
            raise ValueError()
        yes = actual>=line if comparator=='at_least' else actual>line
        won = yes if fill['paper_side']=='BUY_YES' else not yes
        pnl = cash_ev(float(won),price,stake,fee)
    except (ValueError,TypeError,KeyError):
        return dict(pending,reason='INVALID_ENTRY_OR_CONTRACT')
    return dict(pending,status='SETTLED',pnl_usd=pnl,actual_outcome=float(actual),yes_won=bool(yes),
                reason='EXACT_EVENT_VERIFIED',source_sha256=outcome.source_sha256,rule_id=fill['rule_id'])


def recommend(forecast, quote, rule, readiness, exposures, asof, stake=1.0, probability_interval=None, limits=None, min_ev=.05):
    reasons = []
    if not readiness.get('promoted'):
        reasons.append('MODEL_NOT_PROMOTED')
    if forecast.get('input_health_valid',True) is not True:
        reasons.append('SOURCE_COVERAGE_OR_FRESHNESS_FAILED')
    now = pd.Timestamp(asof)
    role_expiry = pd.to_datetime(forecast.get('role_expires_at_utc'), utc=True, errors='coerce')
    if not (forecast.get('starter') is True or (forecast.get('listed_starter') is True and pd.notna(role_expiry) and role_expiry > now)):
        reasons.append('STARTER_ROLE_UNCONFIRMED')
    if not now<pd.Timestamp(forecast['kickoff_utc']):
        reasons.append('EVENT_STARTED')
    if not forecast.get('game_active'):
        reasons.append('GAME_ACTIVE_UNCONFIRMED')
    for field in ('player_id','game_id','prop_family'):
        if forecast.get(field)!=quote.get(field):
            reasons.append('QUOTE_IDENTITY_MISMATCH')
    timestamp = pd.to_datetime(quote.get('observed_at_utc'),utc=True,errors='coerce')
    if pd.isna(timestamp) or timestamp>now or now-timestamp>pd.Timedelta(minutes=5):
        reasons.append('QUOTE_STALE_OR_UNTIMED')
    if not rule.get('verified') or rule.get('fee_per_contract') is None:
        reasons.append('RULE_OR_FEES_UNVERIFIED')
    if quote.get('status') and quote['status'] not in {'open','active'}:
        reasons.append('MARKET_NOT_OPEN')
    choices = []
    p = forecast.get('p_yes')
    if p is None or not math.isfinite(p) or not 0<=p<=1:
        reasons.append('INVALID_PROBABILITY')
    low,high=probability_interval if probability_interval is not None else (p,p)
    if low is None or high is None:
        reasons.append('CALIBRATED_UNCERTAINTY_UNAVAILABLE')
        low,high=p,p
    for side, probability in [('BUY_YES',low),('BUY_NO',None if high is None else 1-high)]:
        key = 'yes' if side=='BUY_YES' else 'no'
        ask = quote.get(key+'_ask'); size = quote.get(key+'_ask_size')
        fee = rule.get('fee_per_contract')
        if all(isinstance(v,(int,float)) and math.isfinite(v) for v in (ask,size,fee,probability)) and 0<ask<1 and fee>=0:
            qty = stake/(ask+fee)
            if size>=qty:
                choices.append((cash_ev(probability,ask,stake,fee),side,ask))
    if not choices:
        reasons.append('NO_EXECUTABLE_SIDE_WITH_SIZE')
    limits=limits or {'maximum_total_usd':25,'maximum_game_usd':5,'maximum_player_usd':2}
    if exposures.get('total',0)+stake>limits['maximum_total_usd'] or exposures.get(forecast['game_id'],0)+stake>limits['maximum_game_usd'] or exposures.get(forecast['player_id'],0)+stake>limits['maximum_player_usd']:
        reasons.append('PORTFOLIO_EXPOSURE_CAP')
    if reasons:
        result={'eligible':False,'blockers':sorted(set(reasons))}
        if choices:
            ev,side,ask=max(choices)
            result.update(paper_side=side,paper_entry_price=ask,stake_usd=stake,cash_ev_usd=ev,
                          fee_per_contract=rule['fee_per_contract'],live_orders_armed=False)
        return result
    ev,side,ask = max(choices)
    return {'eligible':ev>=stake*min_ev,'blockers':[] if ev>=stake*min_ev else ['INSUFFICIENT_NET_EV'],
            'paper_side':side,'paper_entry_price':ask,'stake_usd':stake,'cash_ev_usd':ev,
            'fee_per_contract':rule['fee_per_contract'],'live_orders_armed':False}
