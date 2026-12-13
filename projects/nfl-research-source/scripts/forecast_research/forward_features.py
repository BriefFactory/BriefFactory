"""Equivalent prospective features without recomputing every historical forecast."""
import numpy as np
import pandas as pd
from .context import CORE,ADVANCED,RATE_PARENTS


def read_history_features(path):
    """Load the small historical slice needed for forward feature construction."""
    ratecols=list(dict.fromkeys([*RATE_PARENTS,*RATE_PARENTS.values()]))
    columns=['player_id','game_id','period','kickoff_utc','opponent','position','role_cohort',*ratecols,*['lag_'+c for c in ratecols]]
    return pd.read_parquet(path,columns=list(dict.fromkeys(columns)))

def build(history,historical_features,future,development=False):
    h=history.copy().sort_values(['kickoff_utc','game_id','player_id','period'])
    f=historical_features.copy()
    valid=h[['player_id','game_id','period']]
    f=f.merge(valid,on=['player_id','game_id','period'],validate='one_to_one')
    columns=CORE+ADVANCED
    for c in columns:
        if c not in h:h[c]=np.nan
    from .priors import exposure_records,cohort
    players={k:g for k,g in h.groupby(['player_id','period'])}
    eligible=h.loc[h.get('full_game_participation',pd.Series('PLAYED',index=h.index)).eq('PLAYED')]
    priors=eligible.groupby(['position','period'])[columns].mean().fillna(0)
    role_lookup=f[['player_id','game_id','period','role_cohort']] if 'role_cohort' in f else None
    role_priors=eligible.merge(role_lookup,on=['player_id','game_id','period']).groupby(['role_cohort','period'])[columns].mean().fillna(0) if role_lookup is not None else priors
    volumes=['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']
    team=h.groupby(['kickoff_utc','game_id','team','period'])[volumes].sum().reset_index().sort_values('kickoff_utc')
    for c in volumes:
        if 'team_actual_'+c in h:
            actual=h.groupby(['kickoff_utc','game_id','team','period'])['team_actual_'+c].first().reset_index()
            team=team.merge(actual,on=['kickoff_utc','game_id','team','period'],validate='one_to_one')
            team[c]=team.pop('team_actual_'+c).fillna(team[c])
    team_lookup=team.groupby(['team','period']).tail(8).groupby(['team','period'])[volumes].mean()
    opp=h.assign(**{c:h[c].fillna(0) for c in volumes}).groupby(['kickoff_utc','game_id','opponent','period','position'])[volumes].mean().reset_index().sort_values('kickoff_utc')
    opp_lookup=opp.groupby(['opponent','period','position']).tail(8).groupby(['opponent','period','position'])[volumes].mean()
    ratecols=list(dict.fromkeys([*RATE_PARENTS,*RATE_PARENTS.values()]))
    defense=f.groupby(['kickoff_utc','game_id','opponent','period','position'])[[*ratecols,*['lag_'+c for c in ratecols]]].sum().reset_index().sort_values('kickoff_utc')
    defense={k:g.tail(8) for k,g in defense.groupby(['opponent','period','position'])}
    personal={};opponent_rates={}
    for pid,period,position in future[['player_id','period','position']].drop_duplicates().itertuples(index=False,name=None):
        past=players.get((pid,period),h.iloc[:0]);role=cohort(position,past.to_dict('records'))
        records=exposure_records(past.to_dict('records'),position)
        recent=pd.DataFrame(records) if records else h.iloc[:0]
        key=(position,period);prior=priors.loc[key].to_numpy(float) if key in priors.index else np.zeros(len(columns))
        if (role,period) in role_priors.index:prior=role_priors.loc[role,period].to_numpy(float)
        values=recent[columns].to_numpy(float);counts=np.isfinite(values).sum(axis=0)
        avg=(np.nansum(values,axis=0)+5*prior)/(counts+5)
        values={'lag_'+c:float(avg[i]) for i,c in enumerate(columns)}
        values.update({'missing_'+c:int(counts[i]==0) for i,c in enumerate(columns)})
        values['role_cohort']=role
        last=past.kickoff_utc.iloc[-1] if len(past) else None
        observed=pd.to_datetime(recent.source_available_at_utc,utc=True).max() if len(recent) else None
        personal[pid,period,position]=(values,len(recent),last,observed)
    for key,d in defense.items():
        values={}
        for child,parent in RATE_PARENTS.items():
            actual=d[child]/d[parent].clip(lower=1);expected=d['lag_'+child]/d['lag_'+parent].clip(lower=1)
            values['opponent_rate_delta_'+child]=float(((actual-expected)*d[parent]).sum()/(d[parent].sum()+50))
            values['opponent_rate_n_'+child]=float(d[parent].sum())
        opponent_rates[key]=values
    team_lookup=team_lookup.to_dict('index');opp_lookup=opp_lookup.to_dict('index')
    empty_rates={prefix+c:0. for c in RATE_PARENTS for prefix in ['opponent_rate_delta_','opponent_rate_n_']}
    output=[];latest_history=h.kickoff_utc.max()
    for r in future.to_dict('records'):
        cutoff=pd.Timestamp(r['as_of_utc']);kickoff=pd.Timestamp(r['kickoff_utc'])
        if latest_history>=min(cutoff,kickoff):raise ValueError('Future features include an uncompleted game')
        values,n,last,observed=personal[r['player_id'],r['period'],r['position']]
        if not development and observed is not None and observed>cutoff:raise ValueError('Future features include data captured after cutoff')
        r.update(values);r['prior_n']=n;r['rest_days']=min(365,(kickoff-pd.Timestamp(last)).days) if last is not None else 365
        tk=(r['team'],r['period']);ok=(r['opponent'],r['period'],r['position'])
        for c in volumes:
            r['team_'+c]=float(team_lookup.get(tk,{}).get(c,0.))
            r['opponent_'+c]=float(opp_lookup.get(ok,{}).get(c,0.))
            r['share_'+c]=r['lag_'+c]/r['team_'+c] if r['team_'+c]>0 else 0.
        r.update(opponent_rates.get(ok,empty_rates))
        r.update(is_future=True,feature_contract_verified=not development,feature_max_kickoff=last)
        output.append(r)
    return pd.DataFrame(output)
