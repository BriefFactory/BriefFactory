"""Historical game-cluster error allowances, separate from future skill claims."""
import json
import numpy as np
import pandas as pd
from .pipeline import read


def margins(root):
    p,m=read(root,'distribution-holdout')
    if p is None:return {},None
    from forecast_v2.evidence import digest
    _,mm=read(root,'models');wp,wm=read(root,'workload-models');cp,_=read(root,'final-calibration')
    from .workload import recipe
    from . import distribution_audit
    if (wp is None or cp is None or m.get('mean_model_identity')!=mm.get('model_identity')
        or m.get('workload_model_identity')!=wm.get('model_identity')
        or m.get('final_calibration_sha256')!=digest(cp/'manifest.json')
        or m.get('recipe')!=recipe(root) or m.get('audit_sha256')!=digest(distribution_audit.__file__)):
        return {},None
    f=pd.read_parquet(p/'player-results.parquet');result={}
    for (stat,position),g in f.loc[f.profile.eq('core')&f.period.eq('game')].groupby(['stat','position']):
        for side in ['yes','no']:
            errors=[]
            for r in g.itertuples():
                cases=json.loads(r.side_cases) if isinstance(r.side_cases,str) else r.side_cases
                for c in cases:
                    if c['side']==side:errors.append(dict(game=r.game_id,error=c['probability']-c['won']))
            if not errors:continue
            d=pd.DataFrame(errors).groupby('game').error.mean().to_numpy()
            if len(d)<20:continue
            rng=np.random.default_rng(606);boot=d[rng.integers(0,len(d),size=(2000,len(d)))].mean(axis=1)
            result[stat,position,side]=max(0.,float(np.quantile(boot,.975)))
    return result,digest(p/'manifest.json')


def too_correlated(ctx,candidate,chosen,limit=.6):
    same=[r for r in chosen if r['game_id']==candidate['game_id']]
    if not same:return False
    draws=np.load(ctx.models['__football_draws__'],mmap_mode='r')
    def wins(r):
        a=draws[int(r['draw_index'])];v=a>=r['market_line'] if r['comparator']=='at_least' else a>r['market_line']
        return v if r['side']=='yes' else ~v
    a=wins(candidate).astype(float)
    for r in same:
        b=wins(r).astype(float)
        if a.std()>0 and b.std()>0 and np.corrcoef(a,b)[0,1]>limit:return True
    return False


def participation_safe_win_bound(ctx,forecast,line,comparator,side):
    """A conservative payoff bound when zero usage does not establish DNP.

    A pass attempt, carry, target or scored TD proves participation in a draw.
    All other draws contribute zero to the payoff bound, regardless of whether
    the eventual contract treats DNP as a void or a zero. This is deliberately a
    lower bound, not a claim that every player with no touches did not play.
    """
    f=ctx.forecasts
    match=f.player_id.eq(forecast['player_id'])&f.game_id.eq(forecast['game_id'])&f.period.eq(forecast['period'])&f.profile.eq(forecast['profile'])
    proof=f.loc[match&f.stat.isin(['attempts','rushing_attempts','targets','scored_tds'])]
    if proof.empty:return None
    draws=np.load(ctx.models['__football_draws__'],allow_pickle=False,mmap_mode='r')
    played=np.any(draws[proof.draw_index.to_numpy(dtype=int)]>0,axis=0)
    values=draws[int(forecast['draw_index'])]
    yes=values>=line if comparator=='at_least' else values>line
    win=yes if side=='yes' else ~yes
    return dict(win_probability_lower=float((win&played).mean()),no_work_probability=float((~played).mean()))
