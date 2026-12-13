"""Explicit game practice selections and exact-event results. Historical files are never rewritten."""
import json
import hashlib
import math
import uuid
import numpy as np
import pandas as pd
from forecast_v2.evidence import now, digest, write_json
from . import store, markets
from .models import metric_rows
from .contract_payoffs import probability,settlement_value


def context(root):
    path,meta=store.read(root,'forecasts')
    if path is None:raise ValueError('No game forecasts available. Refresh current data.')
    return path,meta,pd.read_parquet(path/'forecasts.parquet'),np.load(path/'draws.npy',allow_pickle=False)


def comparisons(root, day=None, method='reference', period='game', game_id=None,*,snapshot=None):
    if snapshot is None:
        path,meta,f,draws=context(root);quotes,_=markets.quotes(root);stamp=pd.Timestamp(now())
    else:path,meta,f,draws,quotes,stamp=snapshot
    all_models=f
    f=f.loc[f.model.eq(method)&f.period.eq(period)&pd.to_datetime(f.kickoff_utc,utc=True).gt(stamp)]
    if day:f=f.loc[pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).eq(day)]
    if game_id:f=f.loc[f.game_id.eq(game_id)]
    rows=[]
    for r in f.to_dict('records'):
        r['model_identity']=meta['model_identity']
        hits=[q for q in quotes if q['game_id']==r['game_id'] and q['period']==period]
        for q in hits:
            ps=probability(draws[r['draw_index']],q['category'],q['market_line'],q['team_side'],q['comparator'],q['equality'])
            peers=all_models.loc[all_models.game_id.eq(r['game_id'])&all_models.period.eq(period)]
            if 'research_checks' in peers:peers=peers.loc[peers.research_checks.map(lambda checks:bool(checks.get(q['category'],False)))]
            peer_prob=[probability(draws[int(peer['draw_index'])],q['category'],q['market_line'],q['team_side'],q['comparator'],q['equality']) for peer in peers.to_dict('records')]
            for side in ('yes','no'):
                price=q.get(side+'_ask');size=q.get(side+'_size');observed=pd.Timestamp(q['observed_at_utc'])
                fresh=stamp-pd.Timedelta(minutes=5)<=observed<=stamp
                lower=min((p[side] for p in peer_prob),default=ps[side]);upper=max((p[side] for p in peer_prob),default=ps[side])
                payout_lower=min((p[side+'_value'] for p in peer_prob),default=ps[side+'_value'])
                from forecast_research.fees import taker
                fee=taker(q,price) if price is not None else None
                margin=r.get('policy_margins',{}).get(q['category'],{}).get(side)
                edge=payout_lower-float(price)-fee-margin if price is not None and fee is not None and margin is not None else None
                reason='Experimental: not model-approved'
                if not r.get('research_checks',{}).get(q['category'],False):reason='Game category validation has not passed'
                elif not r['input_health_valid']:reason='Football data incomplete or stale'
                elif not r.get('starting_qbs_listed',False):reason='Starting quarterbacks need verification'
                elif stamp-pd.Timestamp(r['as_of_utc'])>pd.Timedelta(hours=30):reason='Forecast expired; refresh current data'
                elif q['status'] not in {'open','active'}:reason='Market is not open'
                elif not fresh:reason='Price expired; refresh prices'
                elif price is None or not 0<float(price)<1:reason='No available ask'
                elif size is None or size<1:reason='Available size unverified'
                elif not q['contract_verified']:reason='Exact contract rules need verification'
                elif fee is None:reason='Current fee terms need verification'
                elif edge is None or edge<.08:reason='Does not clear the research margin'
                eligible=reason=='Experimental: not model-approved'
                reviewable=bool(r.get('research_checks',{}).get(q['category'],False) and r['input_health_valid'] and r.get('starting_qbs_listed',False) and
                    stamp-pd.Timestamp(r['as_of_utc'])<=pd.Timedelta(hours=30) and q['status'] in {'open','active'} and
                    price is not None and 0<float(price)<1 and size is not None and size>=1 and q['contract_verified'] and edge is not None and edge>=.08)
                rows.append(dict(r,**q,side=side,model_probability=ps[side],expected_payout=ps[side+'_value'],tie_probability=ps['tie'],push_probability=ps['push'],price=price,size=size,edge=edge,fee_per_contract=fee,
                    probability_min=lower,probability_max=upper,suggested=eligible,reviewable=reviewable,price_status='Fresh' if fresh else 'Expired — outcome-only practice',reason=reason,forecast_run=path.name))
    return rows


def suggestions(root,day,method='reference',include_stale=False,*,candidates=None):
    from forecast_research.suggestion_holds import current,reason
    if reason(current(root)[0],'GAME','*'):return []
    all_rows=comparisons(root,day,method) if candidates is None else candidates
    canonical={}
    for r in all_rows:
        if r['category']=='winner' or r['side']!='yes' or r['price'] is None:continue
        key=(r['game_id'],r['category'],r['team_side'],r['venue'])
        if key not in canonical or abs(r['price']-.5)<abs(canonical[key]['price']-.5):canonical[key]=r
    rows=[r for r in all_rows if (r['suggested'] or include_stale and r['reviewable']) and not r['future_roster_scenario'] and
          (r['category']=='winner' or canonical.get((r['game_id'],r['category'],r['team_side'],r['venue']),{}).get('ticker')==r['ticker'])]
    rows.sort(key=lambda r:-r['edge']);selected=[];games=set()
    for r in rows:
        if r['game_id'] in games:continue
        selected.append(r);games.add(r['game_id'])
        if len(selected)==6:break
    return selected


def freeze_boards(root):
    from paper_experiments.core import safe_json
    path,meta,f,draws=context(root);q,qm=markets.quotes(root)
    snapshot=(path,meta,f,draws,q,pd.Timestamp(now()))
    ids={r['game_id'] for r in q};dates=sorted(pd.to_datetime(f.loc[f.game_id.isin(ids),'kickoff_utc'],utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).unique())
    boards=[]
    for day in dates:
        candidates=comparisons(root,day,snapshot=snapshot)
        boards.append(dict(day=day,selected=suggestions(root,day,candidates=candidates),universe=candidates,reference_method='reference'))
    out=store.folder(root,'suggestions');write_json(out/'boards.json',safe_json(boards))
    policy_files={name:digest(root/'scripts/game_research'/name) for name in ['journal.py','contract_payoffs.py','contract_validation.py','contract_reviews.py']}
    policy_identity=hashlib.sha256(json.dumps(policy_files,sort_keys=True).encode()).hexdigest()
    store.publish(root,out,policy_sha256=policy_identity,policy_files=policy_files,forecast_manifest_sha256=digest(path/'manifest.json'),quote_created_at_utc=qm.get('created_at_utc'),
        rule_review_policy='EXPLICIT_CONTRACT_REVIEW_V1',
        policy='Validated historical category; minimum probability across game models minus captured ask and captured fee >= 8 points; exact reviewed contract; main line; one per game; at most six. Experimental only.')
    return out


def save(root, forecast_id, *, category, line, team_side='home', side='yes', comparator='over', equality='push',stake=1.,quote_ticker=None,notes=''):
    from paper_experiments.core import ledger_lock,safe_json
    with ledger_lock(root):
        path,meta,f,draws=context(root);match=f.loc[f.forecast_id.eq(forecast_id)]
        if len(match)!=1:raise ValueError('Forecast changed. Close this ticket and select the game again.')
        r=match.iloc[0].to_dict();stamp=pd.Timestamp(now())
        if not pd.Timestamp(meta['created_at_utc'])<=stamp<pd.Timestamp(r['kickoff_utc']):raise ValueError('Only published pregame predictions may be saved')
        if stamp-pd.Timestamp(r['as_of_utc'])>pd.Timedelta(hours=30) or not r['input_health_valid']:raise ValueError('Refresh football data before saving this game pick')
        if not math.isfinite(float(line)) or not -100<float(line)<200:raise ValueError('Invalid line')
        if not math.isfinite(float(stake)) or not 0<float(stake)<=100:raise ValueError('Practice amount must be $0.01–$100')
        if side not in {'yes','no'}:raise ValueError('Select Yes or No')
        quote=None;price=None;fee=0.
        if quote_ticker:
            quotes,_=markets.quotes(root)
            hits=[q for q in quotes if q['ticker']==quote_ticker and q['game_id']==r['game_id'] and q['period']==r['period'] and q['category']==category and q['market_line']==float(line) and q['team_side']==team_side and q['comparator']==comparator and q['equality']==equality]
            if len(hits)!=1:raise ValueError('Exact market evidence unavailable. Save an unpriced practice prediction instead.')
            quote=hits[0];price=quote.get(side+'_ask');size=quote.get(side+'_size')
            if not stamp-pd.Timedelta(minutes=5)<=pd.Timestamp(quote['observed_at_utc'])<=stamp:raise ValueError('Price expired. Refresh prices or use an unpriced prediction.')
            if quote['status'] not in {'open','active'} or not quote['contract_verified'] or price is None or not 0<float(price)<1 or size is None or size<1:raise ValueError('Rules or available price/size unverified. Use an unpriced prediction.')
            from forecast_research.fees import taker
            fee=taker(quote,price)
            if fee is None:raise ValueError('Captured fee terms unavailable. Use outcome-only practice.')
            if float(stake)/float(price)>float(size):raise ValueError('Practice amount exceeds observed available size')
        ps=probability(draws[int(r['draw_index'])],category,line,team_side,comparator,equality)
        key=uuid.uuid4().hex
        entry=safe_json(dict(practice_id=key,forecast_id=forecast_id,forecast_run=path.name,forecast_manifest_sha256=digest(path/'manifest.json'),
            forecast=r,display_name=r['away_team']+' at '+r['home_team'],game_id=r['game_id'],kickoff_utc=r['kickoff_utc'],period=r['period'],model=r['model'],
            prop_family='game_'+category,category=category,line=float(line),team_side=team_side,side=side,comparator=comparator,equality=equality,
            model_probability=ps[side],expected_payout=ps[side+'_value'],tie_probability=ps['tie'],stake_usd=float(stake),scenario_entry_price=price,scenario_fee=fee,
            quote=quote,notes=notes,recorded_at_utc=stamp.isoformat(),actual_fill=False,promotion_eligible=False,live_orders_armed=False))
        base=root/'data/game-research/picks';base.mkdir(parents=True,exist_ok=True)
        # Single immutable receipt, exclusive creation; refresh never inserts a pick.
        with (base/(key+'.json')).open('x',encoding='utf-8') as stream:json.dump(entry,stream,indent=2,allow_nan=False)
        (base/(key+'.sha256')).write_text(digest(base/(key+'.json')),encoding='ascii')
        return entry


def grade(entry, outcomes, settlements=None):
    result=dict(status='PENDING',actual=None,scenario_pnl=None,explanation='Waiting for an exact-game final outcome.')
    hit=outcomes.loc[outcomes.game_id.eq(entry['game_id'])&outcomes.period.eq(entry['period'])&outcomes.event_final]
    if len(hit)!=1:return result
    r=hit.iloc[0];h,a=float(r.home_points),float(r.away_points)
    category=entry['category'];value=h-a if category in {'winner','spread'} else h+a if category=='total' else h if entry['team_side']=='home' else a
    if category in {'winner','spread'} and entry['team_side']=='away':value=-value
    result['actual']=value
    q=entry.get('quote')
    if q:
        settlement=(settlements or {}).get(q['ticker'])
        payout=settlement_value(settlement)
        if payout is None:
            result['explanation']='Game final; waiting for the exact venue contract to settle.';return result
        payout=payout if entry['side']=='yes' else 1-payout
        status='WIN' if payout==1 else 'LOSS' if payout==0 else 'PARTIAL_PAYOUT'
    else:
        ps=probability(np.array([[h,a]]),category,entry['line'],entry['team_side'],entry['comparator'],entry['equality'])
        status='TIE' if ps['tie'] else 'PUSH' if ps['push'] else 'WIN' if ps[entry['side']]==1 else 'LOSS'
        payout=ps[entry['side']+'_value']
    price=entry.get('scenario_entry_price');fee=entry.get('scenario_fee',0.)
    profit=None if price is None else (0. if status=='PUSH' else entry['stake_usd']/(price+fee)*payout-entry['stake_usd'])
    result['cash_payout_per_contract']=payout if q else None
    result.update(status=status,scenario_pnl=profit,explanation='Exact-game final result; practice only.' if not q else 'Exact venue settlement; hypothetical captured-price result with fee allowance.')
    return result


def results(root):
    cf,_=store.read(root,'context');outcomes=pd.read_parquet(cf/'features.parquet') if cf else pd.DataFrame(columns=['game_id','period','event_final'])
    sf,_=store.read(root,'settlements');settlements=json.loads((sf/'contracts.json').read_text()) if sf else {}
    rows=[]
    for p in (root/'data/game-research/picks').glob('*.json'):
        if not p.with_suffix('.sha256').exists() or p.with_suffix('.sha256').read_text()!=digest(p):raise ValueError('Saved game pick changed; review original evidence')
        r=json.loads(p.read_text())
        if any(r.get(k) is not False for k in ['actual_fill','promotion_eligible','live_orders_armed']):raise ValueError('Invalid paper authority')
        r['result']=grade(r,outcomes,settlements);rows.append(r)
    return sorted(rows,key=lambda r:r['recorded_at_utc'],reverse=True)


def grade_forecasts(root):
    cf,cm=store.read(root,'context')
    if cf is None:return
    labels=pd.read_parquet(cf/'features.parquet');labels=labels.loc[labels.event_final]
    rows=[]
    for manifest in sorted((root/'data/game-research/forecasts').glob('*/manifest.json')):
        meta=json.loads(manifest.read_text());p=manifest.parent
        if any(digest(p/n)!=sha for n,sha in meta['files'].items()):raise ValueError('Archived forecast changed')
        f=pd.read_parquet(p/'forecasts.parquet');samples=np.load(p/'draws.npy',allow_pickle=False)
        deadline=pd.to_datetime(f.kickoff_utc,utc=True)-pd.Timedelta(minutes=15)
        f=f.loc[(deadline>=pd.Timestamp(meta['created_at_utc']))&f.input_health_valid.eq(True)&(pd.to_datetime(f.as_of_utc,utc=True)<=deadline)]
        f=f.drop(columns=['home_points','away_points','event_final']).merge(labels[['game_id','period','home_points','away_points']],on=['game_id','period'],validate='many_to_one')
        for (period,method),g in f.groupby(['period','model']):
            scored=metric_rows(g,samples[g.draw_index.to_numpy()],method,period)
            scored['forecast_created_at_utc']=meta['created_at_utc'];scored['model_identity']=meta['model_identity'];rows.append(scored)
    frame=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    if len(frame):frame=frame.sort_values('forecast_created_at_utc').drop_duplicates(['game_id','period','method','model_identity'],keep='last')
    path=store.folder(root,'grades');frame.to_parquet(path/'forecast-results.parquet',index=False)
    summary=[]
    if len(frame):
        for (period,method,identity),g in frame.groupby(['period','method','model_identity']):
            summary.append(dict(period=period,method=method,model_identity=identity,games=len(g),**{c:float(g[c].mean()) for c in ['margin_error','total_error','winner_brier']}))
    write_json(path/'summary.json',dict(scores=summary,promotion_eligible=False,minimum_unique_games=100,reason='Requires paired prospective evaluation and uncertainty checks; no automatic promotion'))
    store.publish(root,path,context_manifest_sha256=digest(cf/'manifest.json'),selection='Last valid pregame forecast per game, period, method and model identity')
    return path
