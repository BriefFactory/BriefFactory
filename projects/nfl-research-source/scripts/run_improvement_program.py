"""Build an immutable current-season run, or fit/evaluate all research challengers."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



from pathlib import Path
import argparse
import json
import uuid
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import now, identity, write_json, publish, run_lock, digest
from forecast_v2.ingestion import load_inputs,current_inactives
from forecast_v2.features import transform, future_candidates, BINARY
from forecast_v2.models import FamilyModels, attach_training_targets
from forecast_v2.evaluation import evaluate_family, promotion_gate
from forecast_v2.policies import availability, adjudicate
from forecast_v2.distributions import competing_probabilities
from forecast_v2.season import remaining_season
from forecast_v2.operations import market_book,decisions,prospective_score,forecast_intervals
from forecast_v2.opportunity import TeamBudgets,coherent_challenger
from forecast_v2.evaluation import metrics,paired_comparison

ROOT = Path(__file__).resolve().parents[1]


def research(root, history, paths):
    source_before,_ = identity(root)
    folder = root / 'data/model-research' / (now().replace(':','').replace('+','_')+'-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    historic = history.loc[(history.season<=2025)&(history.season_type=='REG')].copy()
    from box_score_baseline import FORECAST_POSITIONS
    eligible = [pos in FORECAST_POSITIONS.get(fam,{pos}) or (fam=='anytime_td' and pos=='QB')
                for fam,pos in zip(historic.prop_family,historic.position)]
    historic = historic.loc[eligible].copy()
    print(f'Building shared replay features for {len(historic)} rows',flush=True)
    features = attach_training_targets(transform(historic))
    features.to_parquet(folder / 'replay-features.parquet',index=False)
    results = {}; models = {}; prediction_rows = []
    for family, rows in features.groupby('prop_family'):
        train = rows.loc[rows.season<=2023]
        calibration = rows.loc[rows.season==2024]
        evaluate = rows.loc[rows.season==2025]
        if min(len(train),len(calibration),len(evaluate))<100:
            results[family] = {'status':'INSUFFICIENT_CHRONOLOGICAL_DATA','promoted':False}
            continue
        model = FamilyModels(family).fit(train,calibration)
        score, preds = evaluate_family(evaluate,model)
        results[family] = score
        models[family] = model
        for name,pred in preds.items():
            f = evaluate[['player_id','game_id','team','prop_family','season','week','official_outcome']].copy()
            f['model'] = name; f['predicted_mean'] = pred
            prediction_rows.append(f)
        print(f'{family}: trained 5 methods; evaluation n={len(evaluate)}',flush=True)
    budgets=TeamBudgets().fit(features)
    models['__team_budgets__']=budgets
    combined=pd.concat(prediction_rows,ignore_index=True)
    coherent=coherent_challenger(combined,features.loc[features.season==2025],budgets)
    calibration_predictions=[]
    for family,rows in features.loc[features.season==2024].groupby('prop_family'):
        if family not in models: continue
        f=rows[['player_id','game_id','team','prop_family','official_outcome','kickoff_utc']].copy()
        f['predicted_mean']=models[family].predict(rows)['opportunity']; f['model']='opportunity'
        calibration_predictions.append(f)
    calibrated_coherent=coherent_challenger(pd.concat(calibration_predictions,ignore_index=True),
                                          features.loc[features.season==2024],budgets)
    for family,rows in calibrated_coherent.groupby('prop_family'):
        from forecast_v2.calibration import chronological_blocks,reliability_uncertainty
        _,fit_rows,validation=chronological_blocks(rows)
        residual=(validation.official_outcome-validation.predicted_mean).to_numpy(float)
        if family in BINARY:
            models[family].probability_uncertainty['opportunity_coherent']=reliability_uncertainty(validation.game_id,validation.predicted_mean,validation.official_outcome)
        models[family].residuals['opportunity_coherent']=residual.tolist()
        models[family].variance['opportunity_coherent']=float(np.mean(residual**2))
        from forecast_v2.features import COUNTS
        if family not in BINARY and family not in COUNTS:
            from forecast_v2.distributions import HurdleResidualDistribution
            models[family].distributions['opportunity_coherent']=HurdleResidualDistribution().fit(fit_rows.predicted_mean,fit_rows.official_outcome,
                lower_bound=0 if family in {'longest_rush','longest_reception','passing_yards'} else None).calibrate_interval(validation.predicted_mean,validation.official_outcome)
    for family,rows in coherent.groupby('prop_family'):
        base=combined.loc[(combined.prop_family==family)&(combined.model=='baseline')]
        joined=rows.merge(base[['player_id','game_id','predicted_mean']],on=['player_id','game_id'],suffixes=('','_baseline'))
        score=metrics(joined.official_outcome,joined.predicted_mean,family in BINARY)
        score['vs_baseline']=paired_comparison(joined,joined.predicted_mean.to_numpy(),joined.predicted_mean_baseline.to_numpy(),family in BINARY)
        from forecast_v2.distributions import prediction_interval
        bounds=np.array([prediction_interval(family,float(mu),models[family].variance['opportunity_coherent'],
            models[family].distributions.get('opportunity_coherent')) for mu in joined.predicted_mean])
        score['interval_80_coverage']=float(np.mean((joined.official_outcome>=bounds[:,0])&(joined.official_outcome<=bounds[:,1])))
        score['interval_80_mean_width']=float(np.mean(bounds[:,1]-bounds[:,0]))
        score['calibration_blocks']=models[family].calibration_blocks
        results[family]['models']['opportunity_coherent']=score
    model_path = folder / 'models.joblib'
    if identity(root)[0]!=source_before:
        raise RuntimeError('Source changed during training; incomplete run was not published')
    joblib.dump(models,model_path)
    pd.concat([combined,coherent],ignore_index=True).to_parquet(folder/'evaluation-predictions.parquet',index=False)
    model_identity, inventory = identity(root,paths+[model_path])
    write_json(folder/'evaluation.json', {'model_identity':model_identity,'families':results,
        'live_orders_armed':False,'all_challengers':True,'fit_seasons':[2022,2023],
        'calibration_season':2024,'developmental_evaluation_season':2025,
        'prospective_evaluation_season':2026,'feature_prices_used':False})
    write_json(folder/'manifest.json',{'model_identity':model_identity,'inventory':inventory,
        'models_sha256':digest(model_path),'created_at_utc':now()})
    write_json(root/'data/model-research/latest.json',{'run_dir':str(folder.relative_to(root))})
    return models,folder


def load_models(root):
    pointer = root/'data/model-research/latest.json'
    if not pointer.exists():
        return {},None
    folder = (root/json.loads(pointer.read_text())['run_dir']).resolve()
    if not folder.is_relative_to((root/'data/model-research').resolve()):
        raise ValueError('Invalid model path')
    meta = json.loads((folder/'manifest.json').read_text())
    if digest(folder/'models.joblib')!=meta['models_sha256']:
        raise ValueError('Model checksum mismatch')
    for name in ('features','models','distributions','opportunity','labels','ingestion','calibration','event_sources'):
        relative=f'scripts/forecast_v2/{name}.py'
        if meta['inventory'].get(relative)!=digest(root/relative):
            raise ValueError('Forecast engine changed; refit challengers before refreshing')
    return joblib.load(folder/'models.joblib'),folder


def run(args):
    root = ROOT
    with run_lock(root):
        source_before,_ = identity(root)
        history,games,rosters,health,paths = load_inputs(root,args.season,args.capture)
        models,research_dir = research(root,history,paths) if args.train else load_models(root)
        # Source availability and event completion are both required for true forward inputs.
        asof = now()
        cutoff = pd.Timestamp(asof)
        prior = history.loc[(pd.to_datetime(history.kickoff_utc,utc=True)+pd.Timedelta(hours=8)<cutoff)&
                            (history.season_type=='REG')].copy()
        if 'source_available_at_utc' in prior:
            available = pd.to_datetime(prior.source_available_at_utc,utc=True,errors='coerce')
            prior = prior.loc[available.isna() | (available<=cutoff)]
        future = future_candidates(prior,games,rosters,asof,args.season)
        inactive_path = root/'data/canonical/nfl-inactives.parquet'
        inactives = pd.read_parquet(inactive_path) if inactive_path.exists() else pd.DataFrame()
        from forecast_v2.event_sources import read_reports
        captured_inactives, health['event_availability'] = read_reports(root,games,rosters,asof)
        if not captured_inactives.empty:
            inactives=pd.concat([inactives,captured_inactives],ignore_index=True)
        paths += [inactive_path]
        override_path = root/'ops/event-availability.json'
        overrides = json.loads(override_path.read_text()).get('players',[]) if override_path.exists() else []
        if override_path.exists(): paths.append(override_path)
        from forecast_v2.roles import load_depth, role_for, retain_starting_qbs
        depth, depth_record = load_depth(root, asof)
        availability_cache = {}
        candidate_review = []
        if not future.empty:
            for row in future.drop_duplicates(['player_id', 'game_id']).to_dict('records'):
                key = (row['player_id'], row['game_id'])
                state = availability(row['player_id'], row, rosters, inactives, asof, overrides)
                state.update(role_for(row, depth, depth_record, state, asof))
                availability_cache[key] = state
                candidate_review.append({**{k:row.get(k) for k in ('player_id','display_name','game_id','team','position')},
                                         **state, 'qb_forecast_included':row['position'] != 'QB' or state['listed_starter']})
        future = retain_starting_qbs(future, availability_cache)
        for item in candidate_review:
            item.update(availability_cache[(item['player_id'], item['game_id'])])
            item['qb_forecast_included'] = item['position'] != 'QB' or item['listed_starter']
        health['starter_roles'] = {'source': depth_record, 'candidate_players': len(candidate_review),
            'listed_starters': sum(bool(s['listed_starter']) for s in availability_cache.values()),
            'qb_candidates_withheld': sum(r['position']=='QB' and not r['qb_forecast_included'] for r in candidate_review)}
        features = transform(prior,future)
        future_features = features.loc[features.is_future].copy()
        print(f'Future candidates: {len(future_features)}',flush=True)
        if research_dir: paths += [research_dir/'manifest.json',research_dir/'models.joblib']
        run_identity,inventory = identity(root,paths)
        model_identity = json.loads((research_dir/'manifest.json').read_text())['model_identity'] if research_dir else run_identity
        forecasts = []
        for family,rows in future_features.groupby('prop_family'):
            model = models.get(family)
            predictions = model.predict(rows) if model else {'baseline':rows.baseline.to_numpy(float)}
            for name,pred in predictions.items():
                for i,row in enumerate(rows.to_dict('records')):
                    key = (row['player_id'],row['game_id'])
                    if key not in availability_cache:
                        availability_cache[key] = availability(row['player_id'],row,rosters,inactives,asof,overrides)
                    state = availability_cache[key]
                    variance = model.variance[name] if model else max(float(row['recent_std'])**2,1)
                    forecasts.append({**{k:row.get(k) for k in ['player_id','display_name','game_id','prop_family','team','opponent','kickoff_utc','position','season','week','prior_n','feature_max_kickoff']},
                        'model':name,'predicted_mean':float(pred[i]),'predictive_variance':variance,
                        'as_of_utc':asof,'forecast_id':uuid.uuid4().hex,'model_identity':model_identity,'input_snapshot_identity':run_identity,
                        'evidence_class':'PROSPECTIVE_FORECAST','forecast_status':'RESEARCH_ONLY',
                        'forecast_condition':'CONDITIONAL_ON_LISTED_QB_STARTER' if row['position']=='QB' else 'HISTORICAL_BOX_APPEARANCE_POPULATION',
                        'pregame_population_validated':False,**state})
        frame = pd.DataFrame(forecasts)
        health['game_availability']={
            'unique_player_events':len(availability_cache),
            'confirmed_game_active':sum(bool(s.get('game_active')) for s in availability_cache.values()),
            'confirmed_inactive':sum(s.get('status')=='INACTIVE' for s in availability_cache.values()),
            'captured_exact_event_inactive_rows':len(captured_inactives),
            'unconfirmed':sum(s.get('status') not in {'ACTIVE','STARTER','INACTIVE'} for s in availability_cache.values())}
        if not frame.empty and '__team_budgets__' in models:
            coherent=coherent_challenger(frame,future_features,models['__team_budgets__'])
            coherent['forecast_id']=[uuid.uuid4().hex for _ in range(len(coherent))]
            coherent['predictive_variance']=[models[f].variance['opportunity_coherent'] for f in coherent.prop_family]
            frame=pd.concat([frame,coherent],ignore_index=True)
        if not frame.empty:
            for family,keys in [('first_td',['game_id','model']),('team_first_td',['game_id','team','model'])]:
                mask = frame.prop_family==family
                for _,idx in frame.loc[mask].groupby(keys).groups.items():
                    # Explicit unlisted/no-TD reserve. Still an unvalidated probability challenger.
                    model=models.get(family)
                    other_mass=model.other_probability if model else .10
                    probs,other = competing_probabilities(frame.loc[idx,'predicted_mean'],other_mass)
                    frame.loc[idx,'predicted_mean'] = probs
                    frame.loc[idx,'other_no_td_probability'] = other
        ledger_path = root/'data/canonical/paper-ledger-history.parquet'
        if not frame.empty: frame=forecast_intervals(frame,models)
        ledger = pd.read_parquet(ledger_path) if ledger_path.exists() else pd.DataFrame()
        paths.append(ledger_path)
        rules_path = root/'ops/verified-contract-rules.json'
        rules = json.loads(rules_path.read_text()).get('rules',{}) if rules_path.exists() else {}
        adjudications = [adjudicate(row,history,rules) for row in ledger.to_dict('records')
                        if row.get('status')=='OPEN']
        ready = promotion_gate({},run_identity)
        ready['blockers'] += health['blockers']
        ready['honest_status'] = 'RESEARCH_ONLY_VALIDATION_PENDING'
        ready['forecast_quality_status']='DEVELOPMENTAL_CHALLENGERS'
        ready['current_recommendation_status']='BLOCKED_PENDING_VALIDATION_AND_EXECUTABLE_CONTRACT_EVIDENCE'
        ready['order_permission']='DISABLED'
        if future.empty:
            ready['blockers'].append('NO_EXACT_WEEK_FUTURE_CANDIDATES')
        if not models: ready['blockers'].append('CHALLENGERS_NOT_FITTED')
        folder = root/'data/forecast-runs'/(now().replace(':','').replace('+','_')+'-'+uuid.uuid4().hex[:6])
        folder.mkdir(parents=True)
        pd.DataFrame(candidate_review).to_parquet(folder/'candidate-role-review.parquet', index=False)
        if args.capture:
            from forecast_v2.market_capture import capture_quotes
            quotes,venues,quote_folder=capture_quotes(root)
            quote_paths=[quote_folder/'manifest.json',quote_folder/'quotes.parquet']
            health['market_venues']=venues
        else:
            quotes,quote_paths=market_book(root)
            market_manifest=next((p for p in quote_paths if p.name=='manifest.json'),None)
            health['market_venues']=(json.loads(market_manifest.read_text()).get('venues',{}) if market_manifest
                                    else {'status':'ARCHIVED_CANONICAL_QUOTES_ONLY'})
        if not quotes.empty and 'retrieved_at_utc' in quotes:
            timestamps=pd.to_datetime(quotes.retrieved_at_utc,utc=True,errors='coerce')
            health['quote_freshness']={'latest_observation_utc':str(timestamps.max()),
                'rows_with_observation_time':int(timestamps.notna().sum()),
                'rows_within_five_minutes':int(((pd.Timestamp.now(tz='UTC')-timestamps)<=pd.Timedelta(minutes=5)).sum())}
        prospective=prospective_score(root,history,model_identity)
        if not frame.empty: frame['input_health_valid']=not health['blockers']
        decision_asof=now()
        from forecast_v2.selection_evaluation import evaluate_selection
        import hashlib
        policy=json.loads((root/'ops/paper-selection-policy.json').read_text())
        policy_hash=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
        selection_evaluation=evaluate_selection(root,history)
        policy_qualified=policy_hash+':'+model_identity in selection_evaluation['qualified_policy_keys']
        review,recs=decisions(frame,quotes,models,rules,prospective['promotions'],ledger,decision_asof,model_identity,policy,policy_qualified)
        ready['selection_policy_qualified']=policy_qualified
        ready['validated_models']=sorted(prospective['promotions'])
        ready['promoted']=bool(prospective['promotions'])
        if ready['promoted']:
            ready['forecast_quality_status']='PROSPECTIVELY_VALIDATED_MODELS_AVAILABLE'
            ready['blockers']=health['blockers']
            ready['honest_status']='PAPER_RECOMMENDATIONS_AVAILABLE' if len(recs) else 'VALIDATED_MODEL_CURRENT_ENTRY_GATES_BLOCKED'
            ready['current_recommendation_status']='AVAILABLE' if len(recs) else 'BLOCKED'
        for path in [*quote_paths,ledger_path,rules_path]:
            if path.exists(): inventory[str(path.relative_to(root)).replace('\\','/')]=digest(path)
        history.to_parquet(folder/'outcomes.parquet',index=False)
        frame.to_parquet(folder/'forecasts.parquet',index=False)
        # Current recommendations never derive from the open ledger.
        if recs.empty:
            recs=pd.DataFrame(columns=['forecast_id','player_id','game_id','paper_side','stake_usd'])
        recs.to_csv(folder/'recommendations.csv',index=False)
        review.to_parquet(folder/'decision-review.parquet',index=False)
        quotes.to_parquet(folder/'quotes.parquet',index=False)
        write_json(folder/'prospective-evaluation.json',prospective)
        write_json(folder/'contract-rules.json',rules)
        write_json(folder/'selection-policy.json',policy)
        write_json(folder/'selection-evaluation.json',selection_evaluation)
        ledger.to_parquet(folder/'historical-positions.parquet',index=False)
        write_json(folder/'settlement-review.json',{'adjudications':adjudications,
            'legacy_settlements':'PRESERVED_UNVERIFIED_NOT_PROMOTION_EVIDENCE'})
        seasons = remaining_season(frame,prior,games,args.season,asof)
        seasons.to_parquet(folder/'remaining-season.parquet',index=False)
        write_json(folder/'data-health.json',health)
        write_json(folder/'readiness.json',ready)
        if research_dir:
            (folder/'evaluation.json').write_bytes((research_dir/'evaluation.json').read_bytes())
        if identity(root)[0]!=source_before:
            raise RuntimeError('Source changed during refresh; previous complete run remains published')
        publish(root,folder,{'created_at_utc':now(),'forecast_as_of_utc':asof,'model_identity':model_identity,
            'decision_as_of_utc':decision_asof,
            'prices_in_features':False,'prospective_selection_policy':'LAST_COMPLETE_RUN_AT_OR_BEFORE_KICKOFF_MINUS_30_MINUTES',
            'source_inventory':inventory,'n_forecasts':len(frame),'n_recommendations':len(recs),
            'n_history_positions':len(ledger),'n_current_outcome_rows':health['current_outcome_rows'],
            'n_remaining_season_scenarios':len(seasons),'promoted':ready['promoted'],'ready':ready})
        print(json.dumps({'run':str(folder),'n_forecasts':len(frame),'live_orders_armed':False,'promoted':False}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season',type=int,default=pd.Timestamp.now().year)
    parser.add_argument('--capture',action='store_true')
    parser.add_argument('--train',action='store_true')
    from forecast_v2.evidence import RefreshBusy
    try:
        run(parser.parse_args())
    except RefreshBusy:
        print('Another Lane 06 update is already running. Showing saved data; no duplicate update was started.',flush=True)
        raise SystemExit(75)
