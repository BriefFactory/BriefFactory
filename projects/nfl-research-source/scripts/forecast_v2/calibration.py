"""Chronological calibration, correlated blends, and held-out uncertainty diagnostics."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def chronological_blocks(rows):
    days=pd.to_datetime(rows.kickoff_utc,utc=True).dt.normalize()
    unique=np.sort(days.unique())
    if len(unique)<3: raise ValueError('Calibration requires at least three distinct kickoff dates')
    a=max(1,len(unique)//3); b=max(a+1,2*len(unique)//3)
    return tuple(rows.loc[mask].copy() for mask in (days<unique[a],(days>=unique[a])&(days<unique[b]),days>=unique[b]))


def fit_blend(predictions, actual, names):
    x=np.column_stack([predictions[n] for n in names]); y=np.asarray(actual,float)
    scale=max(float(np.var(y)),1e-6); prior=np.full(len(names),1/len(names))
    result=minimize(lambda w: np.mean((x@w-y)**2)/scale+.05*np.sum((w-prior)**2),prior,
        method='SLSQP',bounds=[(0,1)]*len(names),constraints={'type':'eq','fun':lambda w:w.sum()-1},
        options={'ftol':1e-10,'maxiter':300})
    if not result.success: raise ValueError('Constrained forecast blend failed')
    residual=x-y[:,None]
    correlation=pd.DataFrame(residual,columns=names).corr().fillna(0).to_dict()
    return result.x/result.x.sum(),correlation


def reliability_uncertainty(games,predicted,actual):
    frame=pd.DataFrame({'game':np.asarray(games),'p':predicted,'y':actual})
    bins=[]
    for lo in np.arange(0,1,.1):
        group=frame.loc[(frame.p>=lo)&(frame.p<min(lo+.100000001,1.00000001))]
        error=(group.p-group.y).groupby(group.game).mean()
        margin=None if len(error)<15 else min(1.,abs(float(error.mean()))+1.96*float(error.std(ddof=1))/np.sqrt(len(error)))
        bins.append(dict(low=float(lo),high=float(lo+.1),n=len(group),n_games=len(error),margin=margin,
                         method='held-out game-cluster calibration error; research bound'))
    return bins


def probability_bounds(model,name,p):
    for row in getattr(model,'probability_uncertainty',{}).get(name,[]):
        if row['low']<=p<=row['high'] and row['margin'] is not None:
            return max(0.,p-row['margin']),min(1.,p+row['margin'])
    # Continuous CDF uncertainty requires enough independent calibration games.
    if not getattr(model,'binary',True):
        n=getattr(model,'calibration_blocks',{}).get('uncertainty',{}).get('n_games',0)
        if n>=30:
            margin=np.sqrt(np.log(40)/(2*n))
            return max(0.,p-margin),min(1.,p+margin)
    return None,None
