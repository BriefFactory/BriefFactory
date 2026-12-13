"""Decision-only market adapter and prospective scorekeeping, outside features."""
import json
import pandas as pd
from .evidence import digest
from .evaluation import metrics,paired_comparison,promotion_gate
from .distributions import probability
from .policies import recommend


def market_book(root):
    pointer=root/'data/market-evidence/latest.json'
    if pointer.exists():
        folder=root/json.loads(pointer.read_text())['capture_dir']
        manifest=json.loads((folder/'manifest.json').read_text())
        if digest(folder/'quotes.parquet')!=manifest['quotes_sha256']:
            raise ValueError('Market capture checksum mismatch')
        return pd.read_parquet(folder/'quotes.parquet'),[folder/'manifest.json',folder/'quotes.parquet']
    frames=[]; paths=[]
    # These are audited sources. No international Gamma book is silently substituted.
    for venue,name in [('kalshi','kalshi-player-props.parquet'),('polymarket_us','polymarket-us-player-props.parquet')]:
        path=root/'data/canonical'/name
        if path.exists():
            df=pd.read_parquet(path); df['venue']=venue
            df['quote_source_sha256']=digest(path)
            frames.append(df); paths.append(path)
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()),paths


def decisions(forecasts,quotes,models,rules,evidence,ledger,asof,model_identity,policy=None,policy_qualified=False):
    from .calibration import probability_bounds
    import hashlib
    policy=policy or dict(version='lane06-selection-v2',model='ensemble',stake_usd=1.,minimum_net_ev_per_dollar=.05,
        maximum_total_usd=25.,maximum_game_usd=5.,maximum_player_usd=2.,live_orders_armed=False)
    if policy.get('live_orders_armed') is not False: raise ValueError('Paper policy cannot arm live orders')
    policy_hash=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
    decisions=[]; eligible=[]
    if forecasts.empty or quotes.empty:
        return pd.DataFrame(),pd.DataFrame()
    # Exact mapping must be a reviewed contract record; dates/names are insufficient.
    by_market={r.get('market_ticker'):dict(r,rule_id=key) for key,r in rules.items() if r.get('market_ticker')}
    exposures={'total':0.0}; existing=set()
    if not ledger.empty:
        for row in ledger.loc[ledger.status.eq('OPEN')].to_dict('records'):
            stake=pd.to_numeric(row.get('stake_usd'),errors='coerce')
            if pd.isna(stake): stake=1.0
            exposures['total']+=stake
            for key in ('game_id','player_id'):
                if row.get(key): exposures[row[key]]=exposures.get(row[key],0)+stake
            existing.add(row.get('market_ticker'))
    index=forecasts.set_index(['player_id','game_id','prop_family','model'])
    for q in quotes.to_dict('records'):
        ticker=q.get('market_ticker',q.get('market_id'))
        if q.get('market_scope')!='game':
            decisions.append({'market_ticker':ticker,'venue':q['venue'],'eligible':False,
                              'blockers':['SEASON_CHALLENGER_NOT_PROMOTED']})
            continue
        rule=by_market.get(ticker,{})
        if not rule or not rule.get('game_id'):
            decisions.append({'market_ticker':ticker,'venue':q['venue'],'eligible':False,
                              'blockers':['EXACT_EVENT_CONTRACT_MAPPING_UNVERIFIED']})
            continue
        family=q.get('prop_family'); player=q.get('player_id')
        for name in ('baseline','learned_shrinkage','opportunity','opportunity_coherent','catboost','ensemble'):
            key=(player,rule['game_id'],family,name)
            if key not in index.index: continue
            f=index.loc[key].to_dict(); f.update(player_id=player,game_id=rule['game_id'],prop_family=family,model=name)
            quote=dict(q,game_id=rule['game_id'],observed_at_utc=q.get('retrieved_at_utc'))
            model=models.get(family)
            try:
                f['p_yes']=probability(family,f['predicted_mean'],f['predictive_variance'],float(q['market_line']),
                                       rule['comparator'],model.residuals[name] if model else None)
                if model and name in getattr(model,'distributions',{}):
                    f['p_yes']=model.distributions[name].probability(f['predicted_mean'],float(q['market_line']),rule['comparator'])
            except (ValueError,KeyError,TypeError):
                f['p_yes']=None
            ready=promotion_gate(evidence.get(f'{family}:{name}',{}),model_identity)
            bounds=probability_bounds(model,name,f['p_yes']) if model and f['p_yes'] is not None else (None,None)
            result=recommend(f,quote,rule,ready,exposures,asof,stake=policy['stake_usd'],
                probability_interval=bounds,limits=policy,min_ev=policy['minimum_net_ev_per_dollar'])
            if not policy_qualified:
                result.update(eligible=False,blockers=result['blockers']+['POLICY_NOT_QUALIFIED'])
            if name!=policy['model']:
                result.update(eligible=False,blockers=result['blockers']+['POLICY_MODEL_NOT_SELECTED'])
            if any(rule.get(k) is not None and rule[k]!=quote.get(k) for k in ('player_id','prop_family','market_line','venue')):
                result.update(eligible=False,blockers=result['blockers']+['EXACT_CONTRACT_MISMATCH'])
            if quote.get('status') not in {'active','open'}:
                result.update(eligible=False,blockers=result['blockers']+['MARKET_NOT_OPEN'])
            if ticker in existing:
                result.update(eligible=False,blockers=result['blockers']+['EXISTING_POSITION'])
            record=dict(f,**result,market_ticker=ticker,rule_id=rule.get('rule_id'),
                        market_line=q.get('market_line'),market_scope='game',
                        quote_source_sha256=q['quote_source_sha256'],quote_observed_at_utc=quote['observed_at_utc'],
                        venue=q.get('venue'),policy_sha256=policy_hash,policy_version=policy['version'],
                        p_yes_lower=bounds[0],p_yes_upper=bounds[1],selection_asof_utc=str(asof),
                        decision_stage='FROZEN_POLICY_REVIEW',quote_snapshot_json=json.dumps(q,default=str),
                        contract_snapshot_json=json.dumps(rule,sort_keys=True))
            record['shadow_candidate']=set(result['blockers']) <= {'MODEL_NOT_PROMOTED','POLICY_NOT_QUALIFIED'}
            decisions.append(record)
    # Allocate only after every candidate has been reviewed. Input order cannot choose the model or side.
    ranked=sorted([r for r in decisions if r.get('eligible') or r.get('shadow_candidate')],key=lambda r:(-r['cash_ev_usd'],str(r.get('venue')),r['market_ticker']))
    for rank,record in enumerate(ranked,1):
        record['policy_rank']=rank
        ticker=record['market_ticker']; stake=record['stake_usd']
        if ticker in existing:
            record.update(eligible=False,blockers=record['blockers']+['EXISTING_POSITION'])
        elif any(exposures.get(k,0)+stake>limit for k,limit in (
            ('total',policy['maximum_total_usd']),(record['game_id'],policy['maximum_game_usd']),
            (record['player_id'],policy['maximum_player_usd']))):
            record.update(eligible=False,blockers=record['blockers']+['PORTFOLIO_EXPOSURE_CAP'])
        else:
            record['shadow_selected']=True
            if record['eligible']: eligible.append(record)
            existing.add(ticker)
            for k in ('total',record['player_id'],record['game_id']): exposures[k]=exposures.get(k,0)+stake
    for record in decisions:
        record.setdefault('policy_sha256',policy_hash); record.setdefault('policy_version',policy['version'])
        record.setdefault('selection_asof_utc',str(asof)); record.setdefault('live_orders_armed',False)
    return pd.DataFrame(decisions),pd.DataFrame(eligible)


def prospective_score(root,history,expected_identity=None):
    frames=[]; rejected=[]; verified_receipts=set()
    for path in sorted((root/'data/forecast-runs').glob('*/manifest.json')):
        try:
            meta=json.loads(path.read_text()); folder=path.parent
            if not meta.get('complete') or any(digest(folder/name)!=sha for name,sha in meta['files'].items()):
                raise ValueError('FORECAST_HASH_MISMATCH')
            f=pd.read_parquet(folder/'forecasts.parquet')
            if f.empty: continue
            cutoff=pd.to_datetime(f.kickoff_utc,utc=True)-pd.Timedelta(minutes=30)
            valid=(pd.to_datetime(f.as_of_utc,utc=True)<=cutoff)
            # Frozen evaluation policy: last complete publication at/before T-30 minutes.
            valid &= pd.Timestamp(meta['created_at_utc'])<=cutoff
            f=f.loc[valid].copy()
            f['source_run']=folder.name
            f['feature_contract_verified']=meta.get('prices_in_features') is False
            frames.append(f)
            review_path=folder/'decision-review.parquet'; rules_path=folder/'contract-rules.json'
            if review_path.exists() and rules_path.exists():
                review=pd.read_parquet(review_path)
                rules=json.loads(rules_path.read_text())
                from .policies import adjudicate
                permitted={'MODEL_NOT_PROMOTED','EXISTING_POSITION','PORTFOLIO_EXPOSURE_CAP','INSUFFICIENT_NET_EV'}
                for receipt in review.to_dict('records'):
                    blockers=receipt.get('blockers',[])
                    if not isinstance(blockers,(list,tuple)):
                        try: blockers=list(blockers)
                        except TypeError: continue
                    if set(blockers)-permitted or not receipt.get('forecast_id'): continue
                    result=adjudicate(receipt,history,rules)
                    if result['status'] in {'SETTLED','VOID'}:
                        verified_receipts.add(receipt['forecast_id'])
        except (ValueError,KeyError,OSError) as exc:
            rejected.append({'run':path.parent.name,'reason':type(exc).__name__})
    if not frames:
        return {'n_settled_forecasts':0,'promotions':{},'rejected_runs':rejected}
    frozen=pd.concat(frames,ignore_index=True).sort_values('as_of_utc').drop_duplicates(
        ['player_id','game_id','prop_family','model','model_identity'],keep='last')
    observed=history.loc[history.event_final & history.official_outcome.notna(),['player_id','game_id','prop_family','official_outcome']]
    merged=frozen.merge(observed,on=['player_id','game_id','prop_family'],how='inner',validate='many_to_one')
    result={}; promotions={}
    for (identity,family,name),rows in merged.groupby(['model_identity','prop_family','model']):
        from .features import BINARY
        score=metrics(rows.official_outcome,rows.predicted_mean,family in BINARY)
        score['slices']={}
        for column in ('position','role_status','status'):
            if column in rows:
                score['slices'][column]={str(k):metrics(g.official_outcome,g.predicted_mean,family in BINARY) for k,g in rows.groupby(column)}
        baseline=merged.loc[(merged.model_identity==identity)&(merged.prop_family==family)&(merged.model=='baseline')]
        pairs=rows.merge(baseline[['player_id','game_id','predicted_mean']],on=['player_id','game_id'],suffixes=('','_baseline'))
        if not pairs.empty:
            score['paired']=paired_comparison(pairs,pairs.predicted_mean.to_numpy(),pairs.predicted_mean_baseline.to_numpy(),family in BINARY)
        expected=frozen.loc[(frozen.model_identity==identity)&(frozen.prop_family==family)&
                            (frozen.model==name)&frozen.game_id.isin(set(history.loc[history.event_final,'game_id']))]
        complete=len(expected)==len(rows) and bool(expected.get('pregame_population_validated',pd.Series(False,index=expected.index)).fillna(False).all())
        receipts=int(rows.forecast_id.isin(verified_receipts).sum())
        coverage=False
        if 'p10' in rows and 'p90' in rows:
            usable=rows.p10.notna()&rows.p90.notna()
            if usable.mean()>=.95:
                coverage_value=float(((rows.official_outcome>=rows.p10)&(rows.official_outcome<=rows.p90)).mean())
                score['interval_80_coverage']=coverage_value
                coverage=.74<=coverage_value<=.86
        calibration=(score.get('ece',1)<=.05) if family in BINARY else abs(score['bias'])<=.1*max(float(rows.official_outcome.std()),1)
        evidence={'model_identity':identity,'n_games':rows.game_id.nunique(),'n_weeks':rows.week.nunique(),
                  'prospective':True,'complete_population':complete,'cutoffs_valid':True,
                  'quotes_valid':receipts>=200,'rules_verified':receipts>=200,'settlement_verified':receipts>=200,
                  'calibration_pass':calibration,'coverage_pass':calibration if family in BINARY else coverage,
                  'no_leakage':bool(rows.feature_contract_verified.all()),
                  'paired_improvement':score.get('paired',{}).get('cluster_95_ci',[0,1])[1]<0}
        gate=promotion_gate(evidence,identity)
        score.update(model_identity=identity,n_games=rows.game_id.nunique(),n_weeks=rows.week.nunique(),
                     prospective=True,cutoffs_valid=True,promoted=gate['promoted'],
                     n_verified_quote_settlements=receipts,n_expected=len(expected),gate=gate)
        result[f'{identity}:{family}:{name}']=score
        if gate['promoted'] and identity==expected_identity:
            promotions[f'{family}:{name}']=evidence
    return {'n_settled_forecasts':len(merged),'scores':result,'promotions':promotions,'rejected_runs':rejected,
            'live_orders_armed':False}


def forecast_intervals(frame,models):
    from scipy.stats import nbinom,poisson,bernoulli
    from .features import BINARY,COUNTS
    import numpy as np
    out=frame.copy(); bounds=[]
    for row in out.to_dict('records'):
        family=row['prop_family']; mean=row['predicted_mean']; variance=row['predictive_variance']
        model=models.get(family)
        distribution=getattr(model,'distributions',{}).get(row['model'])
        from .distributions import prediction_interval
        bounds.append(prediction_interval(family,mean,variance,distribution))
    out['p10']=[b[0] for b in bounds]; out['p90']=[b[1] for b in bounds]
    for _,indexes in out.groupby('game_id').groups.items():
        states=out.loc[indexes,'status']
        out.loc[indexes,'pregame_population_validated']=bool(states.isin(['ACTIVE','STARTER','INACTIVE']).all())
    return out
