"""Point-in-time football context and auditable descriptive research tables."""
import numpy as np
import pandas as pd
from .catalog import PROPS
from .outcomes import numeric

CORE=['attempts','completions','passing_yards','passing_tds','interceptions','rushing_attempts','rushing_yards',
      'rushing_tds','targets','receptions','receiving_yards','receiving_tds','scored_tds','fumbles_lost',
      'redzone_carries','inside10_carries','goal_line_carries','redzone_targets','inside10_targets','goal_line_targets',
      'endzone_targets','air_yards','target_air_yards','yac','scrambles','kneels','dropbacks','sacks']
CORE += [c for c in PROPS if c not in CORE]+['two_points']
RATE_PARENTS={'passing_yards':'attempts','rushing_yards':'rushing_attempts','receiving_yards':'targets','receptions':'targets'}
ADVANCED=['offense_pct','passing_bad_throw_pct','times_pressured_pct','rushing_yards_after_contact_avg',
          'rushing_yards_before_contact_avg','rushing_broken_tackles','receiving_broken_tackles','receiving_drop',
          'avg_time_to_throw','completion_percentage_above_expectation','avg_separation','avg_cushion',
          'avg_yac_above_expectation','rush_yards_over_expected_per_att','percent_attempts_gte_eight_defenders',
          'motion_rate','play_action_rate','screen_rate','box_count','blitzers','catchable_rate','contested_rate']

def enrich(wide, assets):
    d=wide.copy()
    # PFR crosswalk is derived only from exact-game snap/stats identifiers, never names.
    stats=assets.get('roster',pd.DataFrame()).rename(columns={'gsis_id':'player_id'});cross=None
    if {'player_id','pfr_id'}.issubset(stats):
        cross=stats[['player_id','pfr_id']].dropna().drop_duplicates().rename(columns={'pfr_id':'pfr_player_id'})
        cross=cross.drop_duplicates('pfr_player_id',keep=False)
    for name in ['snaps','pfr_pass','pfr_rush','pfr_rec','ngs_pass','ngs_rush','ngs_rec']:
        a=assets.get(name,pd.DataFrame()).copy()
        if a.empty: continue
        a=a.rename(columns={'player_gsis_id':'player_id','team_abbr':'team'})
        if 'player_id' not in a and cross is not None and 'pfr_player_id' in a:
            a=a.merge(cross,on='pfr_player_id',validate='many_to_one')
        if 'player_id' not in a: continue
        keys=['player_id','game_id'] if 'game_id' in a else ['player_id','season','week']
        if not set(keys).issubset(a): continue
        if name.startswith('ngs'): a=a.loc[a.week.gt(0)]
        cols=[c for c in ADVANCED if c in a and a[c].notna().any()]
        if not cols: continue
        a=a[keys+cols].drop_duplicates(keys,keep=False)
        overlap=[c for c in cols if c in d]
        d=d.merge(a,on=keys,how='left',validate='many_to_one',suffixes=('','__source'))
        for c in overlap:
            d[c]=d[c].combine_first(d.pop(c+'__source'))
    p=assets.get('pbp',pd.DataFrame()); f=assets.get('ftn',pd.DataFrame())
    if not p.empty and not f.empty:
        f=f.rename(columns={'nflverse_game_id':'game_id','nflverse_play_id':'play_id'})
        joined=p[['game_id','play_id','posteam']].merge(f,on=['game_id','play_id'],validate='one_to_one')
        mapping={'is_motion':'motion_rate','is_play_action':'play_action_rate','is_screen_pass':'screen_rate',
                 'n_defense_box':'box_count','n_blitzers':'blitzers','is_catchable_ball':'catchable_rate','is_contested_ball':'contested_rate'}
        for col in mapping:
            if col in joined: joined[col]=pd.to_numeric(joined[col],errors='coerce').astype(float)
        cols=[c for c in mapping if c in joined]
        # Passing-only concepts use passing plays as denominator, not every offensive snap.
        for col in ['is_play_action','is_screen_pass','is_catchable_ball','is_contested_ball']:
            if col in joined:
                passing=p[['game_id','play_id','pass_attempt']]
                if 'pass_attempt' not in joined: joined=joined.merge(passing,on=['game_id','play_id'],validate='one_to_one')
                joined.loc[~joined.pass_attempt.eq(1),col]=np.nan
        a=joined.groupby(['game_id','posteam'])[cols].mean().reset_index().rename(columns=dict(mapping,posteam='team'))
        d=d.merge(a,on=['game_id','team'],how='left',validate='many_to_one')
    for c in ADVANCED:
        if c not in d: d[c]=np.nan
    return d

def feature_rows(history, future=None, prospective=False):
    """Development uses reconstructed history; prospective requires observed-before-cutoff rows."""
    from array import array
    from pandas.api.extensions import ExtensionDtype
    from pandas.core.dtypes.cast import maybe_box_native
    from pandas.core.internals.construction import convert_object_array
    hist=history.copy(deep=False);hist['is_future']=False
    if future is not None:
        fut=future.copy(deep=False);fut['is_future']=True
        work=pd.concat([hist,fut],ignore_index=True)
    else: work=hist
    work['kickoff_utc']=pd.to_datetime(work.kickoff_utc,utc=True)
    work=work.sort_values(['kickoff_utc','game_id','player_id','period'])
    del hist
    if future is not None:del fut
    player={};teams={};opponents={};positions={};defense={};out={}
    output_columns=None;output_rows=array('q')
    columns=CORE+ADVANCED
    # Store only fields whose output formulas already fix their scalar types.
    float_fields={'lag_'+c for c in columns}|{p+c for p in ['team_','opponent_','share_']
        for c in ['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']}|{
        'opponent_rate_delta_'+c for c in RATE_PARENTS}
    int_fields={'missing_'+c for c in columns}|{'prior_n','rest_days'}
    count_fields={'opponent_rate_n_'+c for c in RATE_PARENTS}
    float_counts={c:False for c in count_fields}
    derived_fields=float_fields|int_fields|count_fields|{'role_cohort','feature_max_kickoff','feature_contract_verified'}
    # Match installed pandas record boxing, using the same columnar backing as Series iteration.
    boxed={c for c,dtype in zip(work.columns,work.dtypes) if dtype==object or isinstance(dtype,ExtensionDtype)}
    row_getters={}
    for c,series in work.items():
        values=series._values
        getter=values.item if isinstance(values,np.ndarray) else values.__getitem__
        row_getters[c]=(lambda row,getter=getter:maybe_box_native(getter(row))) if c in boxed else getter
    class HistoryRow:
        __slots__=('index',)
        def __init__(self,row):self.index=row
        def keys(self):return row_getters.keys()
        def __getitem__(self,key):return row_getters[key](self.index)
        def get(self,key,default=None):
            getter=row_getters.get(key)
            return default if getter is None else getter(self.index)
    volumes=['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']
    played_columns=['team','opponent','period','position',*volumes,*['team_actual_'+c for c in volumes]]
    played_source=work.loc[:,[c for c in played_columns if c in work]]
    rate_columns=list(dict.fromkeys(['opponent','period','position','is_future',*RATE_PARENTS,*RATE_PARENTS.values(),
        *['lag_'+c for c in RATE_PARENTS],*['lag_'+c for c in RATE_PARENTS.values()]]))
    # Group positions avoid GroupBy's full-width sorted frame copy. Raw history is never truncated.
    for indices in work.groupby(work.kickoff_utc.dt.normalize(),sort=True).indices.values():
        block_records=[];raw_rows=[]
        for row in indices:
            raw=HistoryRow(int(row));r=dict(raw)
            if not r['is_future']:raw_rows.append(raw)
            past=player.get((r['player_id'],r['period']),[])
            cutoff=pd.Timestamp(r.get('as_of_utc')) if r['is_future'] else r['kickoff_utc']
            if r['is_future']:
                past=[v for v in past if pd.notna(v.get('source_available_at_utc')) and pd.Timestamp(v['source_available_at_utc'])<=cutoff]
            from .priors import exposure_records,cohort
            recent=exposure_records(past,r['position']);n=len(recent)
            r['role_cohort']=cohort(r['position'],past)
            r['prior_n']=n
            r['rest_days']=min(365,(r['kickoff_utc']-pd.Timestamp(past[-1]['kickoff_utc'])).days) if past else 365
            sums,counts=positions.get((r['role_cohort'],r['period']),positions.get((r['position'],r['period']),(np.zeros(len(columns)),np.zeros(len(columns)))))
            prior=np.divide(sums,counts,out=np.zeros(len(columns)),where=counts>0)
            vals=np.array([[v.get(c,np.nan) for c in columns] for v in recent],float).reshape(-1,len(columns))
            count=np.isfinite(vals).sum(axis=0)
            avg=(np.nansum(vals,axis=0)+5*prior)/(count+5)
            r.update({'lag_'+c:float(avg[i]) for i,c in enumerate(columns)})
            r.update({'missing_'+c:int(count[i]==0) for i,c in enumerate(columns)})
            for c in ['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']:
                t=teams.get((r['team'],r['period'],c),[])[-8:]
                o=opponents.get((r['opponent'],r['period'],r['position'],c),[])[-8:]
                r['team_'+c]=float(np.mean(t)) if t else 0.
                r['opponent_'+c]=float(np.mean(o)) if o else 0.
                r['share_'+c]=r['lag_'+c]/r['team_'+c] if r['team_'+c]>0 else 0.
            r['feature_max_kickoff']=past[-1]['kickoff_utc'] if past else None
            for child,parent in RATE_PARENTS.items():
                games=defense.get((r['opponent'],r['period'],r['position'],child),[])[-8:]
                r['opponent_rate_delta_'+child]=sum(delta*n for delta,n in games)/(sum(n for _,n in games)+50)
                r['opponent_rate_n_'+child]=sum(n for _,n in games)
            r['feature_contract_verified']=True
            block_records.append({c:r[c] for c in rate_columns if c in r})
            if future is None or r['is_future']:
                if output_columns is None:
                    output_columns=list(r)
                    out={c:array('d') if c in float_fields|count_fields else array('q') if c in int_fields or c=='feature_max_kickoff'
                        else array('b') if c=='feature_contract_verified' else [] for c in r if c in derived_fields}
                output_rows.append(raw.index)
                for c,values in out.items():
                    if c=='feature_max_kickoff':values.append(past[-1].index if past else -1)
                    else:
                        values.append(r[c])
                        if c in count_fields and isinstance(r[c],float):float_counts[c]=True
        played=played_source.iloc[[r.index for r in raw_rows]]
        predicted=pd.DataFrame(block_records)
        predicted=predicted.loc[~predicted.is_future]
        for (opp,period,pos),g in predicted.groupby(['opponent','period','position']):
            for child,parent in RATE_PARENTS.items():
                n=float(g[parent].sum())
                expected=float(g['lag_'+child].sum())/max(float(g['lag_'+parent].sum()),1)
                actual=float(g[child].sum())/max(n,1)
                defense.setdefault((opp,period,pos,child),[]).append((actual-expected,n))
        for r in raw_rows:
            player.setdefault((r['player_id'],r['period']),[]).append(r)
            if r.get('full_game_participation','PLAYED')=='PLAYED':
                key=cohort(r['position'],player[(r['player_id'],r['period'])][:-1])
                for group in set([r['position'],key]):
                    sums,counts=positions.setdefault((group,r['period']),(np.zeros(len(columns)),np.zeros(len(columns))))
                    values=np.array([r.get(c,np.nan) for c in columns],float)
                    sums+=np.nan_to_num(values);counts+=np.isfinite(values)
        for (team,opp,period),g in played.groupby(['team','opponent','period']):
            for c in ['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']:
                actual='team_actual_'+c
                teams.setdefault((team,period,c),[]).append(float(g[actual].iloc[0]) if actual in g and pd.notna(g[actual].iloc[0]) else float(g[c].sum()))
                for pos,pg in g.groupby('position'):
                    opponents.setdefault((opp,period,pos,c),[]).append(float(pg[c].sum())/max(len(pg),1))
    if output_columns is None:return pd.DataFrame()
    data={}
    for c in output_columns:
        if c in float_fields|count_fields:
            data[c]=np.frombuffer(out[c],dtype=np.float64)
            if c in count_fields and not float_counts[c]:data[c]=data[c].astype(np.int64)
        elif c in int_fields:data[c]=np.frombuffer(out[c],dtype=np.int64)
        elif c=='feature_contract_verified':data[c]=np.frombuffer(out[c],dtype=np.bool_)
        else:
            if c=='feature_max_kickoff':
                getter=row_getters['kickoff_utc']
                values=(None if row<0 else getter(row) for row in out[c])
            elif c in out:values=iter(out[c])
            else:values=map(row_getters[c],output_rows)
            # Same per-column inference as the original list-of-records constructor, one scratch column at a time.
            objects=np.fromiter(values,dtype=object,count=len(output_rows))
            data[c]=convert_object_array([objects],dtype=None)[0]
    # Keep typed buffers as views; do not consolidate the full derived matrix.
    return pd.DataFrame(data,columns=output_columns,copy=False)

def feature_columns(profile='core'):
    cols=CORE+(ADVANCED if profile=='enhanced' else [])
    return ['position','period','home','week','prior_n','rest_days']+[p+c for c in cols for p in ['lag_','missing_']]+[
        p+c for c in ['attempts','rushing_attempts','targets','redzone_carries','redzone_targets'] for p in ['team_','opponent_','share_']]+[
        prefix+c for c in RATE_PARENTS for prefix in ['opponent_rate_delta_','opponent_rate_n_']]


def applicable_advanced(position):
    common=['offense_pct','motion_rate','play_action_rate','screen_rate','box_count','blitzers']
    passing=['passing_bad_throw_pct','times_pressured_pct','avg_time_to_throw','completion_percentage_above_expectation']
    rushing=['rushing_yards_after_contact_avg','rushing_yards_before_contact_avg','rushing_broken_tackles']
    receiving=['receiving_broken_tackles','receiving_drop','avg_separation','avg_cushion','avg_yac_above_expectation','catchable_rate','contested_rate']
    return common+(passing+rushing if position=='QB' else rushing+['rush_yards_over_expected_per_att','percent_attempts_gte_eight_defenders']+receiving if position in {'RB','HB','FB'} else receiving)


def missing_fraction(row):
    return float(np.mean([row.get('missing_'+c,1) for c in applicable_advanced(row['position'])]))

def zones(pbp):
    frames=[]
    for role,pid in [('receiving','receiver_player_id'),('passing','passer_player_id'),('rushing','rusher_player_id')]:
        p=pbp.loc[pbp[pid].notna() & numeric(pbp,'rush_attempt' if role=='rushing' else 'pass_attempt').eq(1) & ~numeric(pbp,'two_point_attempt').eq(1)].copy()
        p=p.loc[~p.get('play_type',pd.Series('',index=p.index)).eq('no_play')]
        p['depth']=pd.cut(pd.to_numeric(p.air_yards,errors='coerce'),[-np.inf,0,10,20,np.inf],right=False,
                      labels=['Behind line','0–9 yards','10–19 yards','20+ yards']).astype('object')
        p['location']=p.get('run_location',pd.Series(None,index=p.index)) if role=='rushing' else p.pass_location
        if role=='rushing':p['depth']=p.get('run_gap',pd.Series(None,index=p.index)).fillna('Unspecified gap')
        p['caught']=numeric(p,'rush_attempt' if role=='rushing' else 'complete_pass')
        p['yards']=numeric(p,'rushing_yards' if role=='rushing' else 'receiving_yards')
        d=p.groupby(['game_id',pid,'defteam','location','depth'],dropna=False).agg(
            targets=('play_id','size'),catches=('caught','sum'),yards=('yards','sum')).reset_index().rename(columns={pid:'player_id'})
        d['role']=role;frames.append(d)
    return pd.concat(frames,ignore_index=True)
