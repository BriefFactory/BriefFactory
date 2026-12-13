"""Calibration of final simulated scoring rates on a disjoint historical date block."""
import json
import numpy as np
import pandas as pd
from functools import lru_cache
from pathlib import Path
from .models import STATS
from .pipeline import read,new_folder,publish
from forecast_v2.evidence import digest,write_json


def fit(root):
    from .distribution_audit import run
    replay=run(root,2025,calibration_mode=True)
    f=pd.read_parquet(replay/'player-results.parquet');dates=np.array(sorted(f.kickoff_utc.dt.normalize().unique()));fit_dates=np.array_split(dates,2)[0]
    fit=f.loc[f.kickoff_utc.dt.normalize().isin(fit_dates)&f.period.eq('game')]
    # Scalar rate calibration acts before scoring plays are sampled; binary
    # probabilities are derived from those same calibrated count scenarios.
    adjustments=[]
    for (profile,position,stat),g in fit.groupby(['profile','position','stat']):
        if stat not in ['rushing_tds','receiving_tds']:continue
        expected=float(g.prediction.sum());actual=float(g.actual.sum())
        adjustments.append(dict(profile=profile,position=position,stat=stat,factor=(actual+10)/(expected+10),games=int(g.game_id.nunique())))
    p=new_folder(root,'final-calibration');write_json(p/'adjustments.json',adjustments)
    mp,mm=read(root,'models');wp,wm=read(root,'workload-models')
    publish(root,p,dict(mean_model_identity=mm['model_identity'],workload_manifest_sha256=digest(wp/'manifest.json'),
        replay_manifest_sha256=digest(replay/'manifest.json'),fit_dates=[str(x) for x in fit_dates],
        reserved_validation_dates=[str(x) for x in np.array_split(dates,2)[1]],recipe_sha256=digest(__file__),promoted=False))
    return p


@lru_cache(maxsize=8)
def _load(root,identities):
    root=Path(root)
    p,m=read(root,'final-calibration')
    if p is None:raise ValueError('Final simulation calibration required')
    _,mm=read(root,'models');wp,_=read(root,'workload-models')
    if m['mean_model_identity']!=mm['model_identity'] or m['workload_manifest_sha256']!=digest(wp/'manifest.json') or m['recipe_sha256']!=digest(__file__):raise ValueError('Final calibration identity mismatch')
    return json.loads((p/'adjustments.json').read_text())


def apply(root,rows,means,profile,model):
    # Validate immutable artifacts once per pointer generation in this process.
    keys=tuple((Path(root)/'data/football-research'/k/'latest.json').read_text() for k in ['final-calibration','models','workload-models'])
    adjustments=_load(str(root),keys)
    result=means.copy()
    for a in adjustments:
        if a['profile']==profile:
            mask=rows.position.eq(a['position']).to_numpy();j=STATS.index(a['stat']);delta=result[mask,j]*(a['factor']-1)
            result[mask,j]*=a['factor'];result[mask,STATS.index('scored_tds')]+=delta
    return result
