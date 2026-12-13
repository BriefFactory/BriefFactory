"""Operator-selected absence sensitivities, isolated from the current forecast and journal."""
import json
import joblib
import numpy as np
import pandas as pd
from .pipeline import read,new_folder,publish
from .simulation import simulate
from .models import STATS
from .catalog import PROPS

def absence(root,player_id):
    ff,fm=read(root,'forecasts');mf,mm=read(root,'models')
    if ff is None or mf is None or fm['fitted_model_identity']!=mm['model_identity']:raise ValueError('Matching current forecast/model required')
    _,workload=read(root,'workload-models')
    if workload is None or fm.get('workload_model_identity')!=workload['model_identity']:raise ValueError('Matching frozen workload model required for a comparable absence scenario')
    features=pd.read_parquet(ff/'features.parquet');original=pd.read_parquet(ff/'forecasts.parquet')
    hit=features.loc[features.player_id.eq(player_id)]
    if hit.empty:raise ValueError('Player is not in the frozen roster')
    if pd.to_datetime(hit.kickoff_utc,utc=True).le(pd.Timestamp.now(tz='UTC')).any():raise ValueError('Scenario game has started')
    g=features.loc[features.game_id.isin(hit.game_id)].reset_index(drop=True)
    g.loc[g.player_id.eq(player_id),'status']='INACTIVE'
    model=joblib.load(mf/'models.joblib')['core'];rates=json.loads((ff/'other-scorer-rates.json').read_text())['rates']
    from forecast_v2.evidence import digest
    calibration=root/fm['joint_calibration_manifest']
    if digest(calibration/'manifest.json')!=fm['joint_calibration_sha256']:raise ValueError('Frozen joint calibration changed')
    variances=json.loads((calibration/'team-variance.json').read_text())['core']
    from .workload import prepare,AnchoredBudget
    population=pd.read_parquet(ff/'workload-population.parquet')
    g,means,budgets,fractions,_,_=prepare(root,g,model.predict(g)['ensemble'],model,population=population)
    from .final_calibration import apply
    means=apply(root,g,means,'core',model)
    a=simulate(g,means,AnchoredBudget(model,budgets,fractions),other_rates=rates,team_variances=variances);rows=[]
    for i,r in g.loc[g.period.eq('game')].iterrows():
        for j,s in enumerate(STATS):
            if r.position not in PROPS[s].positions:continue
            base=original.loc[original.player_id.eq(r.player_id)&original.game_id.eq(r.game_id)&original.stat.eq(s)&original.period.eq('game')&original.profile.eq('core')]
            rows.append(dict(player_id=r.player_id,display_name=r.display_name,team=r.team,game_id=r.game_id,stat=s,
                original_mean=float(base.predicted_mean.iloc[0]) if len(base) else None,scenario_mean=float(a[i,:,j].mean()),
                p10=float(np.quantile(a[i,:,j],.1)),p90=float(np.quantile(a[i,:,j],.9))))
    folder=new_folder(root,'scenarios');pd.DataFrame(rows).to_parquet(folder/'absence.parquet',index=False)
    publish(root,folder,dict(absent_player_id=player_id,source_forecast=str(ff.relative_to(root)),promoted=False,
        assumption='Selected player inactive; team budget redistributed across remaining roster. Sensitivity only, not a learned injury effect.'))
    return folder
