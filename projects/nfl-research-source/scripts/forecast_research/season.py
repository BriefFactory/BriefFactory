"""Schedule-specific remaining-season simulations, with explicit availability sensitivities."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import now,digest
from . import context
from .pipeline import read,new_folder,publish,future_roster
from .models import STATS
from .catalog import PROPS

LONGEST_PARENTS={'longest_rush':'rushing_attempts','longest_reception':'receptions','longest_completion':'completions'}


def accumulate(total,values):
    for j,s in enumerate(STATS):
        if PROPS[s].kind=='longest':
            parent=STATS.index(LONGEST_PARENTS[s]);observed=np.where(values[:,parent]>0,values[:,j],-np.inf)
            total[:,j]=np.maximum(total[:,j],observed)
        else:total[:,j]+=values[:,j]


def empty_totals(n):
    total=np.zeros((n,len(STATS)))
    for s in LONGEST_PARENTS:total[:,STATS.index(s)]=-np.inf
    return total


def observed_totals(history):
    actual=history.groupby('player_id')[STATS].sum()
    for stat,parent in LONGEST_PARENTS.items():
        actual[stat]=history[stat].where(history[parent]>0).groupby(history.player_id).max().fillna(0.)
    return actual


def normalized_schedule(rows):
    rows=rows.copy()
    for column in ['kickoff_utc','current_event_kickoff']:
        if column in rows:rows[column]=pd.to_datetime(rows[column],utc=True,errors='raise')
    if 'rest_days' in rows:rows['rest_days']=pd.to_numeric(rows.rest_days,errors='raise').astype(float)
    return rows

def run(root,season,simulations=128):
    calculation_files={'season.py':Path(__file__),'sources.py':Path(root)/'scripts/forecast_research/sources.py'}
    calculation_inventory={name:digest(path) for name,path in calculation_files.items()}
    season_recipe=__import__('hashlib').sha256(json.dumps(calculation_inventory,sort_keys=True).encode()).hexdigest()
    cf,_=read(root,'context');mf,meta=read(root,'models')
    if cf is None or mf is None:raise ValueError('Context and frozen models are required')
    if any(digest(root/p)!=sha for p,sha in meta['source_inventory'].items()):raise ValueError('Model code identity changed')
    asof=now();history=pd.read_parquet(cf/'player-periods.parquet')
    history=history.loc[history.source_reconciled & pd.to_datetime(history.source_available_at_utc,utc=True).le(pd.Timestamp(asof)) &
        (pd.to_datetime(history.kickoff_utc,utc=True)+pd.Timedelta(hours=8)).lt(pd.Timestamp(asof))]
    future,_=future_roster(root,season,asof,all_games=True)
    future=normalized_schedule(future)
    from .sources import load
    assets,_=load(root,season,names=('schedule',))
    regular=set(assets['schedule'].loc[assets['schedule'].game_type.eq('REG'),'game_id'])
    future=future.loc[future.game_id.isin(regular)]
    from .forward_features import build as forward_features
    features=normalized_schedule(forward_features(history,pd.read_parquet(cf/'features.parquet'),future))
    models=joblib.load(mf/'models.joblib');folder=new_folder(root,'season');rows=[]
    from .simulation import simulate
    from .sources import scorer_rates as other_scorer_rates
    from .joint_calibration import build as calibrate_joint
    variances=json.loads((calibrate_joint(root)/'team-variance.json').read_text())
    other_rates,_=other_scorer_rates(root,cf)
    from .workload import prepare,AnchoredBudget,panel
    population=panel(root,cf)
    from .workload import recipe
    wp,wm=read(root,'workload-models')
    final_path,_=read(root,'final-calibration')
    if final_path is None:raise ValueError('Final simulation calibration required')
    source_recipe=recipe(root);final_sha=digest(final_path/'manifest.json')
    forecast_identity=__import__('hashlib').sha256(json.dumps(dict(mean=meta['model_identity'],workload=wm['model_identity'],recipe=source_recipe,season_recipe=season_recipe,final_calibration=final_sha),sort_keys=True).encode()).hexdigest()
    current=history.loc[history.season.eq(season)&history.period.eq('game')&history.game_id.isin(regular)]
    actual=observed_totals(current)
    for profile,model in models.items():
        totals={};games={};identity={}
        total_games=features.game_id.nunique()
        for game_number,(game,g) in enumerate(features.groupby('game_id',sort=True),1):
            g=g.reset_index(drop=True)
            g['seasonal_scenario']=True
            # Rest follows scheduled games, even without future outcomes.
            for team,idx in g.groupby('team').groups.items():
                schedule=future.loc[future.team.eq(team),['game_id','kickoff_utc']].drop_duplicates().sort_values('kickoff_utc')
                prior=schedule.loc[schedule.kickoff_utc.lt(g.kickoff_utc.iloc[0])]
                if len(prior):g.loc[idx,'rest_days']=min(21.,(g.kickoff_utc.iloc[0]-prior.kickoff_utc.iloc[-1]).total_seconds()/86400)
            g,means,budgets,fractions,_,_=prepare(root,g,model.predict(g)['ensemble'],model,population=population)
            from .final_calibration import apply
            means=apply(root,g,means,profile,model)
            # Independent future games must not reuse identical simulation paths.
            game_seed=int.from_bytes(__import__('hashlib').sha256(str(game).encode()).digest()[:4],'little')
            scenario_draws={}
            for availability in ['Fitted usage','Delayed return sensitivity']:
                scenario=g.copy()
                if availability=='Delayed return sensitivity' and 'current_event_status' in scenario:
                    delay=scenario.current_event_status.eq('INACTIVE') & scenario.kickoff_utc.le(pd.to_datetime(scenario.current_event_kickoff,utc=True)+pd.Timedelta(days=14))
                    scenario.loc[delay,'status']='INACTIVE'
                scenario_draws[availability]=simulate(scenario,means,AnchoredBudget(model,budgets,fractions),n=simulations,seed=game_seed,other_rates=other_rates,team_variances=variances[profile])
            for i,r in g.loc[g.period.eq('game')].iterrows():
                pid=r.player_id;identity[pid]=r;games[pid]=games.get(pid,0)+1
                for availability,draws in scenario_draws.items():
                    values=draws[i];key=(pid,availability)
                    if key not in totals:totals[key]=empty_totals(simulations)
                    accumulate(totals[key],values)
            if game_number%10==0 or game_number==total_games:
                print(f'Remaining-season scenarios: {profile} / {game_number} of {total_games} games',flush=True)
        # Preserve historical participants even when they no longer appear on the current roster.
        for pid,r in current.drop_duplicates('player_id',keep='last').set_index('player_id',drop=False).iterrows():
            if pid not in identity:
                identity[pid]=r;games[pid]=0
                for availability in ['Fitted usage','Delayed return sensitivity']:totals[pid,availability]=empty_totals(simulations)
        for (pid,availability),values in totals.items():
            r=identity[pid]
            for j,s in enumerate(STATS):
                if PROPS[s].kind=='binary' or r.position not in PROPS[s].positions:continue
                sofar=float(actual.loc[pid,s]) if pid in actual.index else 0.
                if PROPS[s].kind=='longest':
                    observed=pid in actual.index and float(actual.loc[pid,LONGEST_PARENTS[s]])>0
                    total=np.maximum(values[:,j],sofar if observed else -np.inf);total=np.where(np.isfinite(total),total,0.)
                else:total=values[:,j]+sofar
                rows.append(dict(player_id=pid,display_name=r.display_name,team=r.team,prop_family=s,profile=profile,
                    season=season,as_of_utc=asof,actual_to_date=sofar,remaining_games=games[pid],availability_scenario=availability,
                    predicted_mean=float(total.mean()),p10=float(np.quantile(total,.1)),p50=float(np.quantile(total,.5)),p90=float(np.quantile(total,.9)),
                    model_identity=forecast_identity,model_promoted=False,live_orders_armed=False,
                    scenario_note='Fitted historical offensive usage and shortened exposure within joint game scenarios. Delayed return adds a stated two-week absence sensitivity; no injury-recovery diagnosis. Current roster held fixed.'))
    pd.DataFrame(rows).to_parquet(folder/'season-forecasts.parquet',index=False)
    if recipe(root)!=source_recipe or any(digest(path)!=calculation_inventory[name] for name,path in calculation_files.items()):raise ValueError('Season implementation changed during generation')
    publish(root,folder,dict(model_identity=forecast_identity,mean_model_identity=meta['model_identity'],workload_model_identity=wm['model_identity'],as_of_utc=asof,context_manifest=str(cf.relative_to(root)),
        workload_manifest_sha256=digest(wp/'manifest.json'),final_calibration_manifest=str(final_path.relative_to(root)),final_calibration_sha256=final_sha,
        recipe=source_recipe,season_recipe_sha256=season_recipe,calculation_inventory=calculation_inventory,simulations=simulations,
        population='Current roster and historical participants retained',forecast_count=len(rows),promoted=False))
    return folder
