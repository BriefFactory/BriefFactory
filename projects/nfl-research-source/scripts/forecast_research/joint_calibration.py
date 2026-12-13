"""Freeze period-specific team-count dispersion on the held-out calibration block."""
import json
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json
from .pipeline import read,new_folder,publish

def observed_team_count(group, stat):
    """Use independent team counts when available, then observed player counts.

    A non-overtime game has empty OT source totals but zero observed OT plays.
    Do not allow that missing source value to poison the fitted variance.
    """
    column='team_actual_'+stat
    if column in group:
        values=pd.to_numeric(group[column],errors='coerce').dropna()
        if len(values) and np.isfinite(values.iloc[0]):return float(values.iloc[0])
    values=pd.to_numeric(group[stat],errors='coerce')
    total=float(values.sum(min_count=1))
    if not np.isfinite(total):raise ValueError(f'No observed team count for {stat}')
    return total

def build(root):
    mf,mm=read(root,'models')
    if mf is None:raise ValueError('Frozen fitting artifact required')
    old,meta=read(root,'calibration')
    if old and meta.get('fitted_model_identity')==mm['model_identity'] and meta.get('recipe_sha256')==digest(__file__):return old
    context=None
    for p in (root/'data/football-research/context').glob('*/manifest.json'):
        if digest(p)==mm['context_manifest_sha256']:context=p.parent;break
    if context is None:raise ValueError('Original fitting context missing')
    cm=json.loads((context/'manifest.json').read_text())
    if digest(context/'features.parquet')!=cm['files']['features.parquet']:raise ValueError('Calibration features changed')
    f=pd.read_parquet(context/'features.parquet');f=f.loc[f.season.eq(2025)]
    days=np.array(sorted(f.kickoff_utc.dt.normalize().unique()));last=np.array_split(days,3)[1]
    f=f.loc[f.kickoff_utc.dt.normalize().isin(last)]
    models=joblib.load(mf/'models.joblib');result={}
    for profile,model in models.items():
        errors={}
        for (_,_,period),g in f.groupby(['game_id','team','period']):
            prediction=model.team_budget(g)
            for s in ['attempts','rushing_attempts','targets']:
                observed=observed_team_count(g,s)
                errors.setdefault((period,s),[]).append((observed-prediction[s])**2)
        result[profile]={period:{s:float(np.mean(errors[period,s])) for s in ['attempts','rushing_attempts','targets']} for period in f.period.unique()}
    folder=new_folder(root,'calibration');write_json(folder/'team-variance.json',result)
    publish(root,folder,dict(fitted_model_identity=mm['model_identity'],context_manifest_sha256=mm['context_manifest_sha256'],
        recipe_sha256=digest(__file__),calibration_start=str(f.kickoff_utc.min()),calibration_end=str(f.kickoff_utc.max()),promoted=False))
    return folder

class PeriodBudget:
    def __init__(self,model,variances):self.model=model;self.variances=variances;self.team_variance=model.team_variance
    def __getattr__(self,key):return getattr(self.model,key)
    def team_budget(self,group):
        self.team_variance=self.variances.get(group.period.iloc[0],self.model.team_variance)
        return self.model.team_budget(group)
