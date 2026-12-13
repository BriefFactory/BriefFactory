"""Experimental starter shortlists, separate from promoted policy recommendations."""
from collections import Counter
import hashlib
import json
import math
import re
import pandas as pd
from . import core
from gui_desktop.presentation import starter_rows
from forecast_v2.calibration import probability_bounds
from forecast_v2.distributions import cash_ev

VERSION='slate-research-shortlist-v1'
WINDOWS={'early':'Early games (around 1 PM)','late':'Late games (4:05 / 4:25 PM)',
         'night':'Night football','other':'Other kickoff times'}


def window_for(kickoff):
    local=pd.Timestamp(kickoff).tz_convert('America/New_York')
    minutes=local.hour*60+local.minute
    return 'early' if 12*60<=minutes<15*60 else 'late' if 15*60<=minutes<18*60 else 'night' if minutes>=18*60 else 'other'


def contract_matches(f,q):
    # Exact NFL event-code pair and scheduled date, not just a player's name/date hint.
    if q.get('venue')!='kalshi' or q.get('identity_status')!='JOINED': return False
    token=str(q.get('event_ticker','')).split('-')[-1]
    date=pd.Timestamp(f['kickoff_utc']).tz_convert('America/New_York').strftime('%y%b%d').upper()
    aliases={'LA':['LA','LAR'],'WAS':['WAS','WSH'],'GB':['GB','GBP'],'NE':['NE','NEP'],
             'NO':['NO','NOS'],'TB':['TB','TBB'],'SF':['SF','SFO'],'KC':['KC','KCC'],'LV':['LV','LVR']}
    a=aliases.get(f['team'],[f['team']]);b=aliases.get(f['opponent'],[f['opponent']])
    return any(token in {date+x+y,date+y+x} for x in a for y in b)


def comparator(q):
    if q['prop_family']=='anytime_td' and q['market_line']==1 and str(q.get('series_ticker')) in {'KXNFLANYTD','KXNFLTD'}:
        return 'at_least'
    line=float(q['market_line'])
    words=str(q.get('rules_primary',''))
    number=f'{line:g}'
    if re.search(r'(?<![0-9.])'+re.escape(number)+r'\s*\+',words): return 'at_least'
    if re.search(r'(?:at least)\s+'+re.escape(number)+r'(?![0-9.])',words,re.I): return 'at_least'
    if re.search(r'(?:more than|over)\s+'+re.escape(number)+r'(?![0-9.])',words,re.I): return 'over'
    return None


def build(context, *, window='early', day=None, now=None, fee_allowance=.02, include_stale=False):
    now=core.utcnow() if now is None else pd.Timestamp(now)
    if not math.isfinite(fee_allowance) or not 0<=fee_allowance<=.2: raise ValueError('Invalid fee allowance')
    day=day or now.tz_convert('America/New_York').date().isoformat()
    f=starter_rows(context.forecasts.loc[context.forecasts.model.eq('ensemble')],now)
    times=pd.to_datetime(f.kickoff_utc,utc=True)
    f=f.loc[(times>now)&(times.dt.tz_convert('America/New_York').dt.date.astype(str)==day)]
    f=f.loc[f.kickoff_utc.map(window_for).eq(window)]
    rejects=Counter(); rows=[]; universe=[]
    if not f.empty and not context.quotes.empty:
        q=context.quotes.loc[context.quotes.market_scope.eq('game')]
        for forecast in f.to_dict('records'):
            matched=q.loc[q.player_id.eq(forecast['player_id'])&q.prop_family.eq(forecast['prop_family'])]
            if matched.empty: rejects['No captured market line']+=1
            for quote in matched.to_dict('records'):
                record=dict(forecast_id=forecast['forecast_id'],market_ticker=quote.get('market_ticker'),blockers=[])
                universe.append(record)
                def reject(reason):
                    rejects[reason]+=1;record['blockers'].append(reason)
                if forecast['prop_family'] in {'first_td','team_first_td'}:
                    reject('First-TD markets are outside this shortlist');continue
                if not contract_matches(forecast,quote): reject('Exact game or player match unconfirmed');continue
                if forecast.get('input_health_valid') is not True: reject('Forecast input checks unresolved');continue
                stamp=pd.to_datetime(quote.get('retrieved_at_utc'),utc=True,errors='coerce')
                fresh = not pd.isna(stamp) and now-pd.Timedelta(minutes=5)<=stamp<=now
                if pd.isna(stamp) or stamp>now or (not fresh and not include_stale):
                    reject('Price older than five minutes');continue
                if quote.get('status') not in {'active','open'}: reject('Market not open');continue
                if quote.get('market_line') is None or pd.isna(quote['market_line']): reject('No captured market line');continue
                rule=comparator(quote)
                if rule is None: reject('Exact threshold wording needs review');continue
                try:
                    p=core.model_probability(context,forecast,float(quote['market_line']),rule)
                    low,high=probability_bounds(context.models[forecast['prop_family']],'ensemble',p)
                except (ValueError,TypeError,KeyError): reject('Distribution unavailable');continue
                if low is None: reject('Too little calibration evidence');continue
                options=[]
                sides=['yes'] if forecast['prop_family']=='anytime_td' else ['yes','no']
                for side in sides:
                    ask=quote.get(side+'_ask');size=quote.get(side+'_ask_size')
                    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (ask,size)): continue
                    if not 0<ask<1 or size<1/(ask+fee_allowance): continue
                    chance=p if side=='yes' else 1-p
                    conservative=low if side=='yes' else 1-high
                    options.append((cash_ev(conservative,ask,1,fee_allowance),side,ask,chance,conservative))
                if not options: reject('No fresh price with available size');continue
                ev,side,ask,chance,conservative=max(options)
                record.update(p_yes=p,conservative_ev_usd=ev,side=side)
                if ev<.05: reject('Edge too small after uncertainty and assumed fees');continue
                item=dict(forecast,**{k:quote.get(k) for k in ('market_ticker','venue','market_line','retrieved_at_utc','question')},
                    has_contract=True,suggested_side=side,comparator=rule,suggested_price=ask,quote_is_fresh=fresh,
                    suggested_fee=fee_allowance,p_win=chance,p_win_lower=conservative,conservative_ev_usd=ev,
                    suggestion_version=VERSION,model_promoted=False,promotion_eligible=False,
                    reason=f"Combined-model chance {chance:.1%}; research-adjusted chance {conservative:.1%}; price {ask:.0%} plus assumed fee {fee_allowance*100:g} cents.",
                    limitation='Experimental. Listed starter; verify final active status and venue DNP terms. Fee is an assumption.')
                rows.append(item)
    # One contract per player across both lists; at most three from the same game.
    rows.sort(key=lambda r:(-r['conservative_ev_usd'],r['game_id'],r['player_id'],r['market_ticker']))
    chosen=[];players=set();games=Counter();counts=Counter()
    for row in rows:
        group='td' if row['prop_family']=='anytime_td' else 'regular'
        if row['player_id'] in players or games[row['game_id']]>=3 or counts[group]>=(5 if group=='td' else 7):
            rejects['Shortlist concentration or display limit']+=1;continue
        row['suggestion_group']=group; chosen.append(row);players.add(row['player_id']);games[row['game_id']]+=1;counts[group]+=1
    snapshot=dict(version=VERSION,source_run=context.folder.name,source_manifest_sha256=core.digest(context.folder/'manifest.json'),
        source_code_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        built_at_utc=now.isoformat(),day=day,window=window,fee_allowance=fee_allowance,
        selected=[dict(forecast_id=r['forecast_id'],ticker=r['market_ticker'],side=r['suggested_side'],line=r['market_line'],
                       price=r['suggested_price'],quote_observed_at_utc=r['retrieved_at_utc'],p_win=r['p_win'],conservative_ev_usd=r['conservative_ev_usd']) for r in chosen],
        universe=universe,rejection_counts=dict(rejects),promotion_eligible=False,live_orders_armed=False,
        contains_expired_prices=any(not r['quote_is_fresh'] for r in chosen),
        market_capture=getattr(context,'market_capture',None))
    snapshot['board_id']=hashlib.sha256(core.encoded(snapshot)).hexdigest()
    for row in chosen: row['suggestion_snapshot']=snapshot
    return chosen,snapshot
