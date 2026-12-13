"""Pregame opportunity models fitted on roster populations, including zero-use players.

Weekly historical rosters are retrospective evidence, never claimed point-in-time.
Official game availability remains a separate gate from predicted offensive usage.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from forecast_v2.evidence import digest,write_json
from .models import STATS

VOLUMES=['rushing_attempts','targets','attempts']
NUMERIC=[f'{s}_{k}' for s in VOLUMES for k in ['last','mean3','mean8','nonzero8']]+['prior_games','usage8','package_rush8','starter_role','role_known']
NUMERIC += [f'{s}_conditional_mean{n}' for s in VOLUMES for n in [3,8]]
NUMERIC += ['played_games8','snap_share8','rest_days','home','team_attempts','team_rushing_attempts','team_targets','opponent_attempts','opponent_rushing_attempts','opponent_targets','designed8','scrambles8','kneels8']
COLUMNS=['position']+NUMERIC


def lagged(panel):
    panel=panel.sort_values(['kickoff_utc','game_id','player_id']).copy()
    group=panel.groupby('player_id',sort=False)
    panel['prior_games']=group.cumcount().clip(upper=8)
    for stat in VOLUMES:
        previous=group[stat].shift()
        panel[stat+'_last']=previous.fillna(0)
        for n in [3,8]:
            panel[stat+f'_mean{n}']=previous.groupby(panel.player_id).transform(lambda x:x.rolling(n,min_periods=1).mean()).fillna(0)
        panel[stat+'_nonzero8']=previous.gt(0).where(previous.notna()).groupby(panel.player_id).transform(lambda x:x.rolling(8,min_periods=1).mean()).fillna(0)
    panel['usage']=(panel[VOLUMES].sum(axis=1)>0).astype(int)
    panel['package_rush']=panel.rushing_attempts.where(panel.attempts.eq(0),0)
    for stat in ['usage','package_rush']:
        previous=panel.groupby('player_id')[stat].shift()
        panel[stat+'8']=previous.groupby(panel.player_id).transform(lambda x:x.rolling(8,min_periods=1).mean()).fillna(0)
    # Conditional workload histories exclude verified zero-exposure games, while
    # usage8 retains them for the separate participation model.
    for s in VOLUMES:
        observed=panel[s].where(panel.usage.eq(1))
        prev=observed.groupby(panel.player_id).shift()
        for n in [3,8]:panel[s+f'_conditional_mean{n}']=prev.groupby(panel.player_id).transform(lambda x:x.rolling(n,min_periods=1).mean()).fillna(0)
    share=panel.get('offense_pct',pd.Series(np.nan,index=panel.index))
    panel['snap_share8']=share.where(panel.usage.eq(1)).groupby(panel.player_id).transform(lambda x:x.shift().rolling(8,min_periods=1).median()).fillna(0)
    panel['played_games8']=panel.usage.groupby(panel.player_id).transform(lambda x:x.shift().rolling(8,min_periods=1).sum()).fillna(0)
    for c in ['scrambles','kneels']:panel[c]=pd.to_numeric(panel.get(c,pd.Series(0,index=panel.index)),errors='coerce').fillna(0)
    panel['designed']=(panel.rushing_attempts-panel.scrambles-panel.kneels).clip(lower=0)
    for c in ['designed','scrambles','kneels']:
        panel[c+'8']=panel[c].where(panel.usage.eq(1)).groupby(panel.player_id).transform(lambda x:x.shift().rolling(8,min_periods=1).mean()).fillna(0)
    for c in NUMERIC:
        if c not in panel:panel[c]=0.
    return panel


def panel(root,context_folder):
    from .sources import read_asset
    history=pd.read_parquet(context_folder/'player-periods.parquet')
    h=history.loc[history.period.eq('game')].copy()
    health=json.loads((context_folder/'source-health.json').read_text());parts=[]
    # A failed reconciliation cannot silently turn an unknown outcome into a zero.
    bad_games=set(h.loc[~h.source_reconciled,'game_id'])
    for year,meta in health.items():
        roster=read_asset(root,meta['assets']['roster']).rename(columns={'gsis_id':'player_id','full_name':'display_name'})
        schedule=read_asset(root,meta['assets']['schedule'])
        games=h.loc[h.season.eq(int(year))&~h.game_id.isin(bad_games),['game_id','season','week','kickoff_utc','home_team','away_team']].drop_duplicates()
        if 'game_type' in schedule:games=games.loc[games.game_id.isin(schedule.loc[schedule.game_type.eq('REG'),'game_id'])]
        teams=pd.concat([games.assign(team=games.home_team),games.assign(team=games.away_team)])
        roster=roster.loc[roster.position.isin(['QB','RB','HB','FB','WR','TE'])].dropna(subset=['player_id'])
        if 'game_type' in roster:roster=roster.loc[roster.game_type.eq('REG')]
        roster=roster[['season','week','team','player_id','position','display_name']].drop_duplicates(['season','week','team','player_id'])
        d=roster.merge(teams,on=['season','week','team'],validate='many_to_one')
        d=d.merge(h[['game_id','player_id']+VOLUMES+[c for c in ['offense_pct','scrambles','kneels'] if c in h]],on=['game_id','player_id'],how='left',validate='many_to_one')
        if d.duplicated(['game_id','player_id']).any():raise ValueError('Ambiguous weekly roster identity')
        d[VOLUMES]=d[VOLUMES].fillna(0)
        d['opponent']=np.where(d.team.eq(d.home_team),d.away_team,d.home_team)
        d['home']=d.team.eq(d.home_team).astype(int)
        depth=read_asset(root,meta['assets']['depth'])
        if 'formation' in depth:
            depth=depth.loc[depth.formation.eq('Offense')].rename(columns={'club_code':'team','gsis_id':'player_id'})
            depth['depth_team']=pd.to_numeric(depth.depth_team,errors='coerce')
            ranks=depth.groupby(['season','week','team','player_id']).depth_team.min().rename('rank')
            d=d.merge(ranks,on=['season','week','team','player_id'],how='left',validate='many_to_one')
            d['role_known']=d['rank'].notna().astype(int);d['starter_role']=d['rank'].eq(1).astype(int)
        else:
            d=historical_roles(d,depth)
            d['role_known']=d.role_status.ne('ROLE_UNKNOWN').astype(int);d['starter_role']=d.role_status.eq('LISTED_STARTER').astype(int)
        parts.append(d)
    result=lagged(pd.concat(parts,ignore_index=True))
    cols=[c for c in NUMERIC if c.startswith(('team_','opponent_')) or c=='rest_days']
    features=pd.read_parquet(context_folder/'features.parquet',columns=['game_id','player_id',*cols],filters=[('period','=','game')])
    result=result.drop(columns=cols,errors='ignore').merge(features[['game_id','player_id']+[c for c in cols if c in features]],on=['game_id','player_id'],how='left',validate='one_to_one')
    for c in NUMERIC:result[c]=pd.to_numeric(result.get(c,pd.Series(0,index=result.index)),errors='coerce').fillna(0)
    return result


def recipe(root):
    return {name:digest(Path(root)/'scripts/forecast_research'/name) for name in
        ['workload.py','simulation.py','joint_distribution.py','allocation.py','joint_calibration.py','forward_features.py','exposure.py','priors.py']}


def fit(root):
    from .pipeline import read,new_folder,publish
    source_recipe=recipe(root)
    cp,cm=read(root,'context');data=panel(root,cp);train=data.loc[data.season.le(2024)].copy()
    x=train[COLUMNS];bundle={}
    options=dict(iterations=160,depth=4,learning_rate=.05,l2_leaf_reg=15,thread_count=4,random_seed=606,verbose=False,allow_writing_files=False)
    usage=CatBoostClassifier(loss_function='Logloss',**options).fit(x,train.usage,cat_features=['position'])
    bundle['usage']=usage
    used=train.usage.eq(1)
    normal=train.snap_share8.replace(0,np.nan).fillna(train.position.eq('QB').astype(float)).clip(lower=.1)
    actual=train.offense_pct.fillna(normal)
    fraction=(actual/normal).clip(.1,1.)
    shortened=used&fraction.lt(.6)
    bundle['shortened']=CatBoostClassifier(loss_function='Logloss',**options).fit(x.loc[used],shortened.loc[used].astype(int),cat_features=['position'])
    bundle['short_fraction']=float(fraction.loc[shortened].mean()) if shortened.any() else .4
    for stat in ['rushing_attempts','targets']:
        bundle[stat]=CatBoostRegressor(loss_function='Poisson',**options).fit(x.loc[used],train.loc[used,stat]/fraction.loc[used],cat_features=['position'])
    qb=used & train.position.eq('QB')
    for stat in ['designed','scrambles','kneels']:
        bundle[stat]=CatBoostRegressor(loss_function='Poisson',**options).fit(x.loc[qb],train.loc[qb,stat]/fraction.loc[qb],cat_features=['position'])
    # Quarter weights are learned from earlier outcomes, not independently forecast totals.
    h=pd.read_parquet(cp/'player-periods.parquet');h=h.loc[h.season.le(2024)&h.source_reconciled]
    totals=h.groupby('period')[VOLUMES].sum();fractions={}
    for stat in VOLUMES:
        v=np.array([totals.loc[p,stat] for p in ['q1','q2','q3','q4','ot']],float)
        fractions[stat]=dict(zip(['q1','q2','q3','q4','ot'],(v/v.sum()).tolist()))
    bundle['position_fractions']={}
    for position,g in h.groupby('position'):
        t=g.groupby('period')[VOLUMES].sum();bundle['position_fractions'][position]={}
        for stat in VOLUMES:
            v=np.array([t.loc[p,stat] for p in ['q1','q2','q3','q4','ot']],float)
            if v.sum()>0:bundle['position_fractions'][position][stat]=dict(zip(['q1','q2','q3','q4','ot'],(v/v.sum()).tolist()))
    # Fit overdispersion in allocation against lagged expected shares using only
    # training games; counts retain a single team budget in each scenario.
    from scipy.special import gammaln
    bundle['allocation_concentration']={}
    for stat in ['rushing_attempts','targets']:
        scores={k:0. for k in [5.,10.,20.,40.,80.,160.]}
        for _,g in train.groupby(['game_id','team']):
            counts=g[stat].to_numpy();prior=g[stat+'_conditional_mean8'].to_numpy()+.1
            if counts.sum()<1:continue
            weights=prior/prior.sum()
            for k in scores:
                alpha=weights*k;scores[k]+=float(gammaln(k)-gammaln(k+counts.sum())+(gammaln(alpha+counts)-gammaln(alpha)).sum())
        bundle['allocation_concentration'][stat]=max(scores,key=scores.get)
    out=new_folder(root,'workload-models');joblib.dump(bundle,out/'models.joblib');data.to_parquet(out/'population.parquet',index=False)
    write_json(out/'period-fractions.json',fractions)
    if source_recipe!=recipe(root):raise ValueError('Workload implementation changed during fitting; candidate not published')
    publish(root,out,dict(recipe=source_recipe,context_manifest_sha256=digest(cp/'manifest.json'),train_through=2024,
        rows=len(train),zero_use_rows=int(train.usage.eq(0).sum()),model_identity=digest(out/'models.joblib'),
        evidence_class='HISTORICAL_ROSTER_RECONSTRUCTION',promoted=False))
    return out


def future_inputs(population,rows):
    """All rolling denominators include roster games with zero offensive usage."""
    result=[]
    for r in rows.to_dict('records'):
        cutoff=min(pd.Timestamp(r['kickoff_utc']),pd.Timestamp(r.get('as_of_utc',r['kickoff_utc'])))
        past=population.loc[population.player_id.eq(r['player_id'])&population.kickoff_utc.lt(cutoff)].tail(8)
        role=r.get('role_status','ROLE_UNKNOWN')
        f={'position':r['position'],'prior_games':len(past),'starter_role':int(role in ['LISTED_STARTER','CONFIRMED_STARTER']),
           'role_known':int(role in ['LISTED_STARTER','CONFIRMED_STARTER','BACKUP'])}
        for stat in VOLUMES:
            v=past[stat]
            conditional=v.where(past.usage.eq(1))
            f.update({stat+'_last':float(v.iloc[-1]) if len(v) else 0.,stat+'_mean3':float(v.tail(3).mean()) if len(v) else 0.,
                stat+'_mean8':float(v.mean()) if len(v) else 0.,stat+'_conditional_mean3':float(conditional.tail(3).mean()) if conditional.tail(3).notna().any() else 0.,stat+'_conditional_mean8':float(conditional.mean()) if conditional.notna().any() else 0.,stat+'_nonzero8':float(v.gt(0).mean()) if len(v) else 0.})
        f['usage8']=float(past.usage.mean()) if len(past) else 0.
        f['package_rush8']=float(past.package_rush.mean()) if len(past) else 0.
        f['played_games8']=int(past.usage.sum())
        shares=past.get('offense_pct',pd.Series(np.nan,index=past.index)).where(past.usage.eq(1)).dropna()
        f['snap_share8']=float(shares.median()) if len(shares) else 0.
        for c in ['designed','scrambles','kneels']:
            v=past.get(c,pd.Series(0.,index=past.index)).where(past.usage.eq(1)).dropna();f[c+'8']=float(v.mean()) if len(v) else 0.
        for c in NUMERIC:
            if c not in f:f[c]=float(r.get(c,0) or 0)
        result.append(f)
    return pd.DataFrame(result,index=rows.index)


def prepare(root,rows,means,base_model,population=None):
    """Anchor additive period means to a role-aware full-game opportunity forecast."""
    from .pipeline import read
    path,meta=read(root,'workload-models')
    if path is None or meta['recipe']!=recipe(root):raise ValueError('Fit the current workload recipe before forecasting')
    population=population if population is not None else pd.read_parquet(path/'population.parquet')
    bundle=joblib.load(path/'models.joblib');fractions=json.loads((path/'period-fractions.json').read_text())
    rows=rows.reset_index(drop=True).copy();adjusted=means.copy();full=rows.loc[rows.period.eq('game')].copy()
    inputs=future_inputs(population,full);p=bundle['usage'].predict_proba(inputs[COLUMNS])[:,1]
    # A depth-chart role is a predictor, not certainty of playing. Keep the fitted
    # probability for named QBs as well as other players; inactive evidence is
    # enforced separately by the joint simulator.
    full['opportunity_probability']=p
    full['workload_supported']=inputs.played_games8.ge(3).to_numpy()
    targets={stat:np.maximum(bundle[stat].predict(inputs[COLUMNS],prediction_type='Exponent'),0)*p for stat in ['rushing_attempts','targets']}
    short=bundle['shortened'].predict_proba(inputs[COLUMNS])[:,1] if 'shortened' in bundle else np.zeros(len(full))
    severity=bundle.get('short_fraction',.4);exposure_mean=1-short*(1-severity)
    targets={s:v*exposure_mean for s,v in targets.items()}
    if all(c in bundle for c in ['designed','scrambles','kneels']):
        components={c:np.maximum(bundle[c].predict(inputs[COLUMNS],prediction_type='Exponent'),0)*p*exposure_mean for c in ['designed','scrambles','kneels']}
        is_qb=full.position.eq('QB').to_numpy()
        targets['rushing_attempts']=np.where(is_qb,sum(components.values()),targets['rushing_attempts'])
        for c,v in components.items():
            for k,(_,r) in enumerate(full.iterrows()):rows.loc[rows.game_id.eq(r.game_id)&rows.player_id.eq(r.player_id),'expected_'+c]=v[k] if is_qb[k] else 0.
    raw_work=targets.copy()
    for stat in targets:
        allowed=full.position.isin(['QB','RB','HB','FB','WR','TE'] if stat=='rushing_attempts' else ['RB','HB','FB','WR','TE']).to_numpy()
        targets[stat]=np.where(allowed,targets[stat],0)
    if 'role_status' in full:
        backups=full.position.eq('QB')&~full.role_status.isin(['LISTED_STARTER','CONFIRMED_STARTER'])
        # Backup passing history is not evidence of a current designed rushing package.
        targets['rushing_attempts']=np.where(backups,inputs.package_rush8.to_numpy(),targets['rushing_attempts'])
    budgets={};diagnostics=[]
    for key,g in full.groupby(['game_id','team']):budgets[key]=base_model.team_budget(g)
    for stat in targets:
        rows['allocation_concentration_'+stat]=bundle.get('allocation_concentration',{}).get(stat,40.)
        for key,g in full.groupby(['game_id','team']):
            positions=full.index.get_indexer(g.index);total=targets[stat][positions].sum();budget=budgets[key].get(stat,total)
            if total>budget and total>0:targets[stat][positions]*=budget/total
    for k,(i,r) in enumerate(full.iterrows()):
        indexes=rows.index[rows.game_id.eq(r.game_id)&rows.player_id.eq(r.player_id)]
        rows.loc[indexes,'opportunity_probability']=p[k]
        rows.loc[indexes,'shortened_probability']=short[k]
        rows.loc[indexes,'shortened_fraction']=severity
        rows.loc[indexes,'workload_supported']=bool(full.at[i,'workload_supported'])
        for stat,children in [('rushing_attempts',['rushing_yards','rushing_tds']),('targets',['receptions','receiving_yards','receiving_tds'])]:
            old=max(float(means[i,STATS.index(stat)]),0);new=float(targets[stat][k])
            adjusted[i,STATS.index(stat)]=new
            # Preserve the frozen model's efficiency estimate; no market adjustment.
            for child in children:
                prior=base_model.position_mean.get((r.position,'game'),{})
                rate=means[i,STATS.index(child)]/old if old>1e-8 else prior.get(child,0)/max(prior.get(stat,0),1e-8)
                adjusted[i,STATS.index(child)]=rate*new
        for q in indexes:
            period=rows.at[q,'period']
            if period not in ['q1','q2','q3','q4','ot']:continue
            for stat in ['attempts','completions','passing_yards','passing_tds','interceptions','rushing_attempts','rushing_yards','rushing_tds','targets','receptions','receiving_yards','receiving_tds','fumbles_lost','scored_tds']:
                parent='rushing_attempts' if stat.startswith('rushing') else 'targets' if stat in ['targets','receptions','receiving_yards','receiving_tds'] else 'attempts'
                pf=bundle.get('position_fractions',{}).get(r.position,{}).get(parent,fractions[parent])
                adjusted[q,STATS.index(stat)]=adjusted[i,STATS.index(stat)]*pf[period]
            # Scored TDs must use the adjusted rushing/receiving rates, not stale original totals.
            j=lambda s:STATS.index(s)
            extra=max(means[i,j('scored_tds')]-means[i,j('rushing_tds')]-means[i,j('receiving_tds')],0)
            adjusted[q,j('scored_tds')]=adjusted[q,j('rushing_tds')]+adjusted[q,j('receiving_tds')]+extra*fractions['targets'][period]
        diagnostics.append(dict(player_id=r.player_id,game_id=r.game_id,team=r.team,display_name=r.get('display_name',r.player_id),
            role=r.get('role_status','UNKNOWN'),prior_games=int(inputs.loc[i,'prior_games']),opportunity_probability=float(p[k]),supported=bool(full.at[i,'workload_supported']),
            original_rushing_attempts=float(means[i,STATS.index('rushing_attempts')]),adjusted_rushing_attempts=float(targets['rushing_attempts'][k]),
            original_targets=float(means[i,STATS.index('targets')]),adjusted_targets=float(targets['targets'][k])))
    return rows,adjusted,budgets,fractions,diagnostics,meta['model_identity']


class AnchoredBudget:
    def __init__(self,model,budgets,fractions):self.model=model;self.budgets=budgets;self.fractions=fractions
    def __getattr__(self,key):return getattr(self.model,key)
    def team_budget(self,group):
        r=group.iloc[0];budget=self.budgets[r.game_id,r.team]
        return {stat:float(value)*self.fractions[stat].get(r.period,1.) for stat,value in budget.items()}


def historical_roles(full,depth):
    """Same per-formation-slot rank convention as live role inference."""
    depth=depth.loc[depth.pos_abb.isin(['QB','RB','HB','FB','WR','TE'])].copy()
    depth['dt']=pd.to_datetime(depth.dt,utc=True);rows=full.copy();roles={}
    for (_,team),g in rows.groupby(['game_id','team']):
        cutoff=g.kickoff_utc.min()-pd.Timedelta(minutes=15)
        d=depth.loc[depth.team.eq(team)&depth.dt.le(cutoff)&depth.dt.ge(cutoff-pd.Timedelta(days=7))].copy()
        if len(d):
            d=d.loc[d.dt.eq(d.dt.max())].copy()
            keys=['pos_abb','pos_slot']+(['pos_grp_id'] if 'pos_grp_id' in d else [])
            d['rank']=d.groupby(keys).pos_rank.rank(method='dense')
            # Conflicting first choices stay unknown, consistent with the live gate.
            counts=d.loc[d['rank'].eq(1)].groupby(keys).gsis_id.nunique()
            ambiguous=set()
            for key,count in counts.items():
                if count>1:
                    hit=np.ones(len(d),bool)
                    for col,value in zip(keys,key if isinstance(key,tuple) else (key,)):hit &= d[col].eq(value)
                    ambiguous.update(d.loc[hit,'gsis_id'])
            rank=d.groupby('gsis_id')['rank'].min().to_dict()
            qbs=d.loc[d.pos_abb.eq('QB')&d['rank'].eq(1),'gsis_id'].unique()
            if len(qbs)>1:ambiguous.update(qbs)
        else:rank={};ambiguous=set()
        for i,r in g.iterrows():roles[i]='ROLE_UNKNOWN' if r.player_id in ambiguous else 'LISTED_STARTER' if rank.get(r.player_id)==1 else 'BACKUP' if r.player_id in rank else 'ROLE_UNKNOWN'
    rows['role_status']=pd.Series(roles);return rows
