"""Adapter to the existing immutable practice journal, without changing its permissions."""
import json
import numpy as np
import pandas as pd
from .pipeline import read

def load_context(root):
    from paper_experiments.core import Context
    from forecast_v2.operations import market_book
    folder,meta=read(root,'forecasts')
    if folder is None:raise ValueError('No football research forecasts have been published yet')
    from .invalidations import reason
    finding=reason(root,folder)
    if finding:raise ValueError('Research build excluded after validation: '+finding)
    from .suggestion_holds import current
    holds,hold_sha=current(root)
    meta=dict(meta,active_suggestion_holds=holds,suggestion_hold_manifest_sha256=hold_sha)
    # A frozen forecast keeps its original evidence, but today's recommendations
    # must also match the currently verified recipe and workload artifact.
    from .distribution_audit import eligibility
    from forecast_v2.evidence import digest
    wp,wm=read(root,'workload-models')
    cal,_=read(root,'final-calibration')
    if (wp and cal and meta.get('workload_model_identity')==wm.get('model_identity')
            and meta.get('workload_model_manifest_sha256')==digest(wp/'manifest.json')
            and meta.get('final_calibration_sha256')==digest(cal/'manifest.json')):
        meta['suggestion_validation']=eligibility(root,meta.get('fitted_model_identity'))
    else:meta['suggestion_validation']=dict(eligible_categories=[],eligible_slices=[],reason='Forecast workload identity needs a current rebuild',promoted=False)
    from .policy_uncertainty import margins
    error_margins,margin_sha=margins(root)
    meta.update(policy_error_margins={'|'.join(k):v for k,v in error_margins.items()},policy_error_manifest_sha256=margin_sha)
    quotes,_=market_book(root)
    return Context(folder,meta,pd.read_parquet(folder/'forecasts.parquet'),quotes,{'__football_draws__':folder/'draws.npy'})

def probability(ctx,forecast,line,comparator):
    if comparator not in {'at_least','over'}:raise ValueError('Unknown threshold rule')
    archive=np.load(ctx.models['__football_draws__'],allow_pickle=False,mmap_mode='r')
    draws=archive[int(forecast['draw_index'])]
    return float(np.mean(draws>=line if comparator=='at_least' else draws>line))

def suggestions(ctx,day,window,now,with_evidence=False):
    """Research ranking only; each quote remains separately attributable."""
    from paper_experiments.suggestions import contract_matches,comparator,window_for
    from gui_desktop.presentation import starter_rows
    f=starter_rows(ctx.forecasts,now)
    f=f.loc[f.profile.eq('core') & f.period.eq('game')]
    f=f.loc[pd.to_datetime(f.kickoff_utc,utc=True).gt(now)&pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).eq(day)]
    if window!='all':f=f.loc[f.kickoff_utc.map(window_for).eq(window)]
    # A mean-model backtest does not validate the distribution used by this board.
    allowed=ctx.manifest.get('suggestion_validation',{}).get('eligible_categories',[])
    slices={(r['stat'],r['position']) for r in ctx.manifest.get('suggestion_validation',{}).get('eligible_slices',[])}
    passed=f.stat.isin(allowed)&pd.Series([(r.stat,r.position) in slices for r in f.itertuples()],index=f.index,dtype=bool)&f.get('workload_supported',pd.Series(False,index=f.index)).eq(True)
    from .suggestion_holds import reason as hold_reason
    holds=ctx.manifest.get('active_suggestion_holds',[])
    reasons=pd.Series([hold_reason(holds,r.position,r.stat) for r in f.itertuples()],index=f.index,dtype=str)
    passed &= reasons.eq('') & f.input_health_valid.eq(True)
    universe=[dict(forecast_id=r.forecast_id,player_id=r.player_id,game_id=r.game_id,stat=r.stat,quoted_options=0,accepted_options=0,
        reason=reasons.loc[r.Index] or 'Final distribution check or individual workload support unresolved') for r in f.loc[~passed].itertuples()]
    f=f.loc[passed];result=[]
    for r in f.to_dict('records'):
        if r['stat'] in {'first_td','team_first_td'}:continue
        record=dict(forecast_id=r['forecast_id'],player_id=r['player_id'],game_id=r['game_id'],stat=r['stat'],quoted_options=0,accepted_options=0)
        universe.append(record)
        if ctx.quotes.empty:continue
        quotes=ctx.quotes.loc[ctx.quotes.player_id.eq(r['player_id'])&ctx.quotes.prop_family.eq(r['prop_family'])]
        matched=[q for q in quotes.to_dict('records') if contract_matches(r,q) and q.get('status') in {'active','open'} and comparator(q) is not None]
        record['quoted_options']=len(matched)
        for q in primary_lines(matched):
            rule=comparator(q)
            if rule is None:continue
            stamp=pd.to_datetime(q.get('retrieved_at_utc'),utc=True,errors='coerce')
            if pd.isna(stamp) or stamp>now or stamp<now-pd.Timedelta(minutes=5):
                record['reason']='Current executable quote unavailable; archived prices are historical evidence'
                continue
            p=probability(ctx,r,float(q['market_line']),rule)
            for side in (['yes'] if r['stat']=='anytime_td' else ['yes','no']):
                price=q.get(side+'_ask');size=q.get(side+'_ask_size')
                if not isinstance(price,(int,float)) or not 0<price<1 or not isinstance(size,(int,float)):continue
                from .fees import taker
                fee=taker(q,price)
                margin=ctx.manifest.get('policy_error_margins',{}).get('|'.join([r['stat'],r['position'],side]))
                if fee is None or margin is None:
                    record['reason']='Captured fee terms or held-out probability error allowance unavailable';continue
                if size<1/(price+fee):continue
                chance=p if side=='yes' else 1-p
                from .policy_uncertainty import participation_safe_win_bound
                payoff=participation_safe_win_bound(ctx,r,float(q['market_line']),rule,side)
                if payoff is None:
                    record['reason']='Participation-aware payoff evidence unavailable';continue
                edge=payoff['win_probability_lower']-margin-price-fee
                if edge<.05:continue
                record['accepted_options']+=1
                result.append(dict(r,market_line=q['market_line'],venue=q['venue'],market_ticker=q.get('market_ticker'),
                    side=side,comparator=rule,probability=chance,price=price,edge=edge,**payoff,fee_per_contract=fee,fee_evidence_sha256=q.get('fee_series_sha256'),available_size=size,
                    quote_source_sha256=q.get('quote_source_sha256'),
                    probability_error_allowance=margin,policy_error_manifest_sha256=ctx.manifest.get('policy_error_manifest_sha256'),
                    price_status='Fresh' if stamp>=now-pd.Timedelta(minutes=5) else 'Expired',
                    quote_observed_at_utc=stamp.isoformat(),has_contract=True,
                    explanation='Experimental distribution; captured fees and historical probability error allowance. Edge excludes all no-work scenarios to avoid treating a possible DNP/void as an Under win. Contract review still required.'))
    result.sort(key=lambda r:-r['edge']);chosen=[];players=set();games={};groups={}
    for r in result:
        group='Anytime TD' if r['stat']=='anytime_td' else 'Regular prop'
        if r['player_id'] in players or games.get(r['game_id'],0)>=3 or groups.get(group,0)>=(5 if group=='Anytime TD' else 7):continue
        from .policy_uncertainty import too_correlated
        if too_correlated(ctx,r,chosen):continue
        r['suggestion_group']=group;groups[group]=groups.get(group,0)+1
        players.add(r['player_id']);games[r['game_id']]=games.get(r['game_id'],0)+1;chosen.append(r)
        if len(chosen)>=12:break
    for record in universe:
        if record.get('reason'):continue
        record['reason']='Selected' if any(r['forecast_id']==record['forecast_id'] for r in chosen) else 'No eligible matched quote' if not record['accepted_options'] else 'Concentration or shortlist limit'
    return (chosen,universe) if with_evidence else chosen


def freeze_boards(root):
    from .pipeline import new_folder,publish
    from forecast_v2.evidence import now,write_json,digest
    from paper_experiments.core import safe_json
    ctx=load_context(root);stamp=pd.Timestamp(now());folder=new_folder(root,'suggestions');boards=[]
    days=sorted(pd.to_datetime(ctx.forecasts.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).unique())
    for day in days:
        for window in ['early','late','night','other']:
            chosen,universe=suggestions(ctx,day,window,stamp,with_evidence=True)
            boards.append(dict(day=day,window=window,selected=chosen,universe=universe))
    write_json(folder/'boards.json',safe_json(boards))
    ctx.quotes.to_parquet(folder/'quotes.parquet',index=False)
    publish(root,folder,dict(source_run=ctx.folder.name,source_manifest_sha256=digest(ctx.folder/'manifest.json'),
        policy='football-workload-screen-v4',policy_sha256=digest(__file__),fee_recipe_sha256=digest(__import__('pathlib').Path(__file__).with_name('fees.py')),
        policy_uncertainty_sha256=digest(__import__('pathlib').Path(__file__).with_name('policy_uncertainty.py')),
        policy_error_manifest_sha256=ctx.manifest.get('policy_error_manifest_sha256'),minimum_edge=.05,correlation_cap=.6,
        active_suggestion_holds=ctx.manifest.get('active_suggestion_holds',[]),suggestion_hold_manifest_sha256=ctx.manifest.get('suggestion_hold_manifest_sha256'),
        line_policy='One primary line per venue/player/category, nearest quoted Yes price to 50%; no maximum-edge alternate-line search',promoted=False))
    return folder


def primary_lines(quotes):
    """Market information selects the comparison contract only, never model inputs."""
    by_venue={}
    for q in quotes:
        price=q.get('yes_ask')
        if not isinstance(price,(int,float)) or not 0<price<1:continue
        key=q['venue'];old=by_venue.get(key)
        if old is None or (abs(price-.5),str(q.get('market_ticker')))<(abs(old['yes_ask']-.5),str(old.get('market_ticker'))):by_venue[key]=q
    return list(by_venue.values())


_history_cache={}
def market_history(root,forecast):
    """Every archived quote for this exact event; never reconstruct a closing line."""
    from pathlib import Path
    from forecast_v2.evidence import digest
    from paper_experiments.suggestions import contract_matches
    pointer=Path(root)/'data/market-evidence/latest.json'
    key=(str(root),forecast['player_id'],forecast['game_id'],forecast['prop_family'],pointer.stat().st_mtime_ns if pointer.exists() else 0)
    if key in _history_cache:return _history_cache[key]
    frames=[]
    for manifest in (Path(root)/'data/market-evidence').glob('*/manifest.json'):
        meta=json.loads(manifest.read_text());path=manifest.parent/'quotes.parquet'
        if not path.exists() or meta.get('quotes_sha256')!=digest(path):continue
        q=pd.read_parquet(path)
        if not {'player_id','prop_family'}.issubset(q):continue
        q=q.loc[q.player_id.eq(forecast['player_id'])&q.prop_family.eq(forecast['prop_family'])]
        matches=[v for v in q.to_dict('records') if contract_matches(forecast,v)]
        if matches:frames.append(pd.DataFrame(matches))
    result=pd.concat(frames,ignore_index=True).sort_values('retrieved_at_utc') if frames else pd.DataFrame()
    if len(_history_cache)>32:_history_cache.clear()
    _history_cache[key]=result
    return result
