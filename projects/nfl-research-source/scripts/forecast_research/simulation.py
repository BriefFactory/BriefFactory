"""Complete scorer competition and explicit zero-work inactive scenarios."""
import json
import numpy as np
import pandas as pd
from .catalog import INTERNAL_PERIODS
from .models import STATS
from .joint_distribution import joint_draws
from .sources import read_asset

def other_scorer_rates(root,context_folder):
    health=json.loads((context_folder/'source-health.json').read_text());totals={p:0 for p in INTERNAL_PERIODS};games=0;inventory={}
    for year in ['2022','2023','2024']:
        assets=health[year]['assets'];pbp=read_asset(root,assets['pbp']);stats=read_asset(root,assets['stats'])
        inventory.update({assets[k]['path']:assets[k]['sha256'] for k in ['pbp','stats']})
        ids=set(stats.loc[stats.position.isin({'QB','RB','HB','FB','WR','TE'}),'player_id'].dropna())
        games+=pbp.game_id.nunique()*2
        td=pbp.loc[pbp.touchdown.eq(1)&~pbp.play_type.eq('no_play')&~pbp.td_player_id.isin(ids)]
        for p,quarters in INTERNAL_PERIODS.items():totals[p]+=int(td.qtr.isin(quarters).sum())
    return {p:v/max(games,1) for p,v in totals.items()},inventory

def simulate(rows,means,model,n=512,seed=606,other_rates=None,team_variances=None):
    rows=rows.reset_index(drop=True);result=np.zeros((len(rows),n,len(STATS)))
    if team_variances:
        from .joint_calibration import PeriodBudget
        model=PeriodBudget(model,team_variances)
    active=~rows.get('status',pd.Series('',index=rows.index)).eq('INACTIVE')
    selected=rows.loc[active].copy();selected_means=means[active.to_numpy()].copy()
    extra=[];extra_means=[]
    for (game,team,period),g in selected.groupby(['game_id','team','period']):
        r=g.iloc[0].to_dict();r.update(player_id='OTHER_'+team,display_name='Other scorers',position='OTHER',
            role_status='ROLE_UNKNOWN',status='ACTIVE',lag_two_points=0.,opportunity_probability=1.,shortened_probability=0.,shortened_fraction=1.)
        extra.append(r);mu=np.zeros(len(STATS));mu[STATS.index('scored_tds')]=(other_rates or {}).get(period,0.);extra_means.append(mu)
        extra.append(dict(r,player_id='UNLISTED_QB_'+team,display_name='Unlisted replacement passer',position='QB_OTHER'))
        extra_means.append(np.zeros(len(STATS)))
    extended=pd.concat([selected,pd.DataFrame(extra)],ignore_index=True)
    for c,default in [('opportunity_probability',1.),('shortened_probability',0.),('shortened_fraction',1.)]:
        if c in extended:extended[c]=pd.to_numeric(extended[c],errors='coerce').fillna(default)
    if 'lag_two_points' in extended:extended['lag_two_points']=extended.lag_two_points.fillna(0)
    mu=np.concatenate([selected_means,np.asarray(extra_means)]) if extra else selected_means
    if len(extended):
        # Only simulate primitive periods; avoid independent full-game/half scenarios.
        primitive=extended.period.isin(['q1','q2','q3','q4','ot'])
        if primitive.any():
            draws=np.zeros((len(extended),n,len(STATS)))
            import hashlib
            for game,indexes in extended.loc[primitive].groupby('game_id').groups.items():
                ix=np.asarray(indexes)
                game_seed=int.from_bytes(hashlib.sha256((str(seed)+'|'+str(game)).encode()).digest()[:4],'little')
                draws[ix]=joint_draws(extended.loc[ix].reset_index(drop=True),mu[ix],model,n=n,seed=game_seed)
            draws=aggregate_periods(extended,draws)
        else:draws=joint_draws(extended,mu,model,n=n,seed=seed)
        result[active]=draws[:len(selected)]
    return result


def aggregate_periods(rows,draws):
    """Vectorized chronological first-scorer competition, including the other-player bucket."""
    out=draws.copy();index=rows.reset_index(drop=True)
    periods=[('h1',['q1','q2']),('h2',['q3','q4']),('game',['q1','q2','q3','q4','ot'])]
    for _,ix in index.groupby(['game_id','player_id']).indices.items():
        lookup={index.iloc[i].period:i for i in ix}
        for parent,children in periods:
            if parent not in lookup or not all(p in lookup for p in children):continue
            dest=lookup[parent];parts=out[[lookup[p] for p in children]];out[dest]=parts.sum(axis=0)
            for stat,count in [('longest_completion','completions'),('longest_reception','receptions'),('longest_rush','rushing_attempts')]:
                v=np.where(parts[:,:,STATS.index(count)]>0,parts[:,:,STATS.index(stat)],-np.inf).max(axis=0)
                out[dest,:,STATS.index(stat)]=np.where(np.isfinite(v),v,0)
            out[dest,:,STATS.index('anytime_td')]=out[dest,:,STATS.index('scored_tds')]>0
            for stat in ['first_td','team_first_td']:out[dest,:,STATS.index(stat)]=0
    for parent,children in periods:
        for keys,stat in [(['game_id'],'first_td'),(['game_id','team'],'team_first_td')]:
            j=STATS.index(stat)
            for _,ix in index.groupby(keys).indices.items():
                g=index.iloc[ix];dest=g.loc[g.period.eq(parent)]
                if dest.empty:continue
                targets=dict(zip(dest.player_id,dest.index));seen=np.zeros(out.shape[1],dtype=bool)
                for child in children:
                    cg=g.loc[g.period.eq(child)];winners=out[cg.index,:,j]>0
                    for k,(i,r) in enumerate(cg.iterrows()):
                        if r.player_id in targets:out[targets[r.player_id],:,j]+=winners[k]&~seen
                    seen |= winners.any(axis=0)
    return out
