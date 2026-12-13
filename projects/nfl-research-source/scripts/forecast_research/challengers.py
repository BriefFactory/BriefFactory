"""Registered, full-game workload/efficiency experiments. Never a promotion path.

All model inputs are an explicit football-only allowlist. Outcome exposure is a
training label, never a pregame feature; every prediction marginalizes its states.
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from .context import feature_columns
from .models import STATS
from .catalog import PROPS
from .workload import lagged, future_inputs, NUMERIC, VOLUMES

VERSION = 'role-workload-v2'
ARMS = ('recent_baseline', 'specialist', 'specialist_recent')
FOCUS = ('attempts', 'completions', 'passing_yards', 'passing_tds',
         'rushing_attempts', 'rushing_yards', 'rushing_tds', 'targets',
         'receptions', 'receiving_yards', 'receiving_tds', 'anytime_td')
CATS = ['position', 'role_cohort']
EXTRA = list(NUMERIC)
COLUMNS = list(dict.fromkeys(CATS + [c for c in feature_columns('enhanced')
                                   if c not in {'position', 'period'}] + EXTRA))
PARENTS = {'completions': 'attempts', 'passing_yards': 'completions',
           'passing_tds': 'completions', 'interceptions': 'attempts',
           'receptions': 'targets', 'receiving_yards': 'receptions',
           'receiving_tds': 'receptions', 'rushing_yards': 'rushing_attempts',
           'rushing_tds': 'rushing_attempts'}


def matrix(rows):
    x = rows.reindex(columns=COLUMNS).copy()
    for c in COLUMNS:
        x[c] = (x[c].fillna('UNKNOWN').astype(str) if c in CATS else
                pd.to_numeric(x[c], errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0))
    return x


def history_inputs(frame):
    """Only reconciled outcomes establish zeros. No missing roster row imputation."""
    f = frame.loc[frame.period.eq('game') & frame.event_final.eq(True) &
                  frame.source_reconciled.eq(True) & frame.stat_observed.eq(True)].copy()
    if f.duplicated(['game_id', 'player_id']).any():
        raise ValueError('Duplicate exact-event outcome')
    f['kickoff_utc'] = pd.to_datetime(f.kickoff_utc, utc=True)
    f = f.sort_values(['kickoff_utc', 'game_id', 'player_id']).reset_index(drop=True)
    population = lagged(f[['game_id', 'player_id', 'kickoff_utc', 'position',
                          'offense_pct', 'scrambles', 'kneels', *VOLUMES]].copy())
    role=f.get('role_status',pd.Series('ROLE_UNKNOWN',index=f.index))
    f['starter_role']=role.isin(['LISTED_STARTER','CONFIRMED_STARTER']).astype(int)
    f['role_known']=role.isin(['LISTED_STARTER','CONFIRMED_STARTER','BACKUP']).astype(int)
    for c in EXTRA:
        if c not in f: f[c] = population[c].to_numpy()
    f['designed'] = (f.rushing_attempts-f.scrambles-f.kneels).clip(lower=0)
    for c in ['designed','scrambles','kneels']:
        f.loc[f.rushing_attempts.eq(0),c]=0.
    # Missing snaps remain unknown exposure. Low share means reduced role, not injury.
    normal = f.snap_share8.replace(0, np.nan)
    normal = normal.fillna(pd.Series(np.where(f.position.eq('QB'), 1., np.nan), index=f.index))
    snap = pd.to_numeric(f.offense_pct, errors='coerce')
    f['exposure_state'] = np.where(f.full_game_participation.eq('DNP') | snap.eq(0), 0,
                                  np.where(snap.gt(0) & normal.notna() & snap.lt(.6*normal), 1,
                                           np.where(snap.gt(0), 2, -1)))
    return f, population


def attach_historical_roles(root, context_path, rows):
    """Timestamped depth snapshots when available; weekly legacy data stays reconstructed."""
    import json
    from .sources import read_asset
    from .workload import historical_roles
    health=json.loads((context_path/'source-health.json').read_text())
    output=rows.copy();output['role_status']='ROLE_UNKNOWN'
    for season,g in output.groupby('season'):
        record=health[str(season)].get('assets',{}).get('depth')
        if not record or not record.get('path'):continue
        depth=read_asset(root,record)
        if 'formation' in depth:
            d=depth.loc[depth.formation.eq('Offense')].rename(columns={'club_code':'team','gsis_id':'player_id'}).copy()
            d['depth_team']=pd.to_numeric(d.depth_team,errors='coerce')
            ranks=d.groupby(['season','week','team','player_id']).depth_team.min()
            # Conflicting starting quarterbacks never become a confident role input.
            qb_ids=set(g.loc[g.position.eq('QB'),'player_id'])
            first=d.loc[d.player_id.isin(qb_ids)&d.depth_team.eq(1)]
            ambiguous=set(first.groupby(['season','week','team']).player_id.nunique().loc[lambda v:v>1].index)
            role=[]
            for r in g.itertuples():
                key=(r.season,r.week,r.team,r.player_id);rank=ranks.get(key)
                role.append('ROLE_UNKNOWN' if (r.position=='QB' and key[:3] in ambiguous) or pd.isna(rank) else 'LISTED_STARTER' if rank==1 else 'BACKUP')
            output.loc[g.index,'role_status']=role
        elif {'pos_abb','dt','team','gsis_id','pos_slot','pos_rank'}.issubset(depth):
            for team,tg in g.groupby('team'):
                d=depth.loc[depth.team.eq(team)]
                result=historical_roles(tg,d)
                output.loc[tg.index,'role_status']=result.role_status
    return output


def forward_inputs(features, population):
    f = features.loc[features.period.eq('game')].copy().reset_index(drop=True)
    p = future_inputs(population, f)
    for c in EXTRA:
        if c not in f: f[c] = p[c].to_numpy()
    return f


def assert_order(train, calibration):
    if train.empty or calibration.empty:
        raise ValueError('Empty chronological training/calibration block')
    if pd.to_datetime(train.kickoff_utc, utc=True).max() >= pd.to_datetime(calibration.kickoff_utc, utc=True).min():
        raise ValueError('Training and calibration must be strictly chronological')


def _fit(x, y, weights, iterations, kind='count'):
    y = np.asarray(y, float); weights = np.asarray(weights, float)
    if not len(y) or not np.isfinite(y).all(): raise ValueError('Missing training labels')
    if np.ptp(y) < 1e-10 or len(y) < 30:
        if kind=='state':return np.bincount(y.astype(int),weights=weights,minlength=3)/weights.sum()
        return float(np.average(y, weights=weights))
    opts = dict(iterations=iterations, depth=4, learning_rate=.05, l2_leaf_reg=20,
                random_seed=606, thread_count=2, verbose=False, allow_writing_files=False)
    if kind == 'state': model = CatBoostClassifier(loss_function='MultiClass', **opts)
    else: model = CatBoostRegressor(loss_function='RMSE' if kind == 'rate' else 'Poisson', **opts)
    model.fit(x, y, sample_weight=weights, cat_features=[c for c in CATS if c in x])
    return model


def _predict(model, x, kind='count'):
    if isinstance(model, float): return np.full(len(x), model)
    return model.predict(x, prediction_type='RawFormulaVal' if kind == 'rate' else 'Exponent')


class Specialist:
    """Position models with learned exposure mixtures and exposure-weighted efficiency."""
    def __init__(self, recent=False, iterations=100):
        self.recent = recent; self.iterations = iterations

    def fit(self, train, calibration):
        assert_order(train, calibration)
        self.train_end = str(train.kickoff_utc.max())
        self.calibration_end = str(calibration.kickoff_utc.max())
        age = (train.kickoff_utc.max()-train.kickoff_utc).dt.total_seconds()/86400
        weights = np.power(.5, age/365.25).to_numpy() if self.recent else np.ones(len(train))
        x = matrix(train); self.states = {}; self.volumes = {}; self.rates = {}
        self.blends = {}; self.passing_blends = {}; self.variance = {}; self.residuals = {}; self.play_pools = {}; self.label_coverage = {}
        self.environment_sigma = (0., 0.); self.overtime_probability = 0.
        self.team_model = True; self.team_variance = {}; self.teams = {}
        self.position_mean = train.groupby(['position','period'])[STATS].mean().to_dict('index')
        for pos, ix in train.groupby('position').indices.items():
            g = train.iloc[ix]; xx = x.iloc[ix]; ww = weights[ix]
            known = g.exposure_state.ge(0).to_numpy()
            if not known.any(): continue
            self.states[pos] = _fit(xx.loc[known], g.loc[known,'exposure_state'], ww[known], self.iterations, 'state')
            usable = g.exposure_state.gt(0).to_numpy()
            sx = xx.loc[usable].copy(); sx['scenario'] = g.loc[usable,'exposure_state'].to_numpy()
            volume_stats = ['rushing_attempts'] + (['attempts','designed','scrambles','kneels'] if pos == 'QB' else ['targets'])
            for stat in volume_stats:
                valid=g.loc[usable,stat].notna().to_numpy()
                self.label_coverage[pos,stat]=dict(observed=int(valid.sum()),missing=int((~valid).sum()))
                if valid.any(): self.volumes[pos,stat] = _fit(sx.loc[valid], g.loc[usable,stat].loc[valid], ww[usable][valid], self.iterations)
            for stat, parent in PARENTS.items():
                if pos not in PROPS[stat].positions: continue
                use = usable & g[parent].gt(0).to_numpy() & g[stat].notna().to_numpy()
                if use.any():
                    # Parent-weighted ratio fitting gives an opportunity its proper weight.
                    self.rates[pos,stat] = _fit(xx.loc[use], g.loc[use,stat]/g.loc[use,parent],
                                                ww[use]*g.loc[use,parent], self.iterations, 'rate')
            for stat,parent in [('rushing_yards','rushing_attempts'),('receiving_yards','receptions')]:
                used = g[parent].gt(0) & g[stat].notna()
                self.play_pools[stat+':'+pos] = (g.loc[used,stat]/g.loc[used,parent]).to_numpy(float)
        self.team_columns = ['home','week','team_attempts','team_rushing_attempts','team_targets']
        for stat in VOLUMES:
            t = train.groupby(['game_id','team'])[self.team_columns].first()
            y = train.groupby(['game_id','team'])['team_actual_'+stat].first()
            dates = train.groupby(['game_id','team']).kickoff_utc.first()
            w = np.power(.5,(dates.max()-dates).dt.total_seconds()/86400/365.25) if self.recent else np.ones(len(t))
            valid = y.notna(); self.teams[stat] = _fit(t.loc[valid].fillna(0), y.loc[valid], np.asarray(w)[valid], self.iterations)
        # Separate calibration dates for blend selection and final error dispersion.
        dates = sorted(calibration.kickoff_utc.dt.normalize().unique())
        if len(dates) < 2: raise ValueError('Need two separate calibration dates')
        cut = max(1,len(dates)//2)
        blend = calibration.loc[calibration.kickoff_utc.dt.normalize().isin(dates[:cut])]
        residual = calibration.loc[calibration.kickoff_utc.dt.normalize().isin(dates[cut:])]
        raw, _ = self.predict(blend, blend=False); base = baseline(blend)
        # Cohort weights are shrunk toward position weights; sparse roles borrow strength.
        for pos, ix in blend.groupby('position').indices.items():
            for j,s in enumerate(STATS):
                if pos not in PROPS[s].positions: continue
                delta = raw[ix,j]-base[ix,j]; target = blend.iloc[ix][s].to_numpy()-base[ix,j]
                w = float(np.clip(np.dot(delta,target)/(np.dot(delta,delta)+100),0,1))
                self.blends[pos,s] = w
                for role, local in blend.iloc[ix].groupby('role_cohort').indices.items():
                    ii = ix[local]; d = raw[ii,j]-base[ii,j]; y = blend.iloc[ii][s].to_numpy()-base[ii,j]
                    strength = 100.*max(float(np.var(blend.iloc[ix][s])),1.)
                    self.blends[pos,role,s] = float(np.clip((np.dot(d,y)+strength*w)/(np.dot(d,d)+strength),0,1))
        # The joint kernel derives passing production from receptions. Learn how
        # much QB efficiency should inform that same receiving budget, rather than
        # fitting QB rates that the final simulation silently discards.
        raw,_=self.predict(blend)
        for passing,receiving in [('completions','receptions'),('passing_yards','receiving_yards'),('passing_tds','receiving_tds')]:
            pairs=[]
            for _,ix in blend.groupby(['game_id','team']).indices.items():
                qb=blend.iloc[ix].position.eq('QB').to_numpy()
                q=float(raw[ix[qb],STATS.index(passing)].sum());r=float(raw[ix[~qb],STATS.index(receiving)].sum())
                y=float(blend.iloc[ix][receiving].sum());pairs.append((q-r,y-r))
            d,y=np.asarray(pairs).T
            self.passing_blends[receiving]=float(np.clip(np.dot(d,y)/(np.dot(d,d)+100),0,1))
        pred,_ = self.predict(residual)
        for pos,ix in residual.groupby('position').indices.items():
            for j,s in enumerate(STATS):
                errors = residual.iloc[ix][s].to_numpy()-pred[ix,j]
                self.variance[s,'game',pos] = float(np.mean(errors**2))
        for stat in VOLUMES:
            t = residual.groupby(['game_id','team'])[self.team_columns].first().fillna(0)
            y = residual.groupby(['game_id','team'])['team_actual_'+stat].first()
            self.team_variance[stat] = float(np.nanmean((y-_predict(self.teams[stat],t))**2))
        self.blocks = dict(blend_end=str(blend.kickoff_utc.max()), dispersion_start=str(residual.kickoff_utc.min()))
        return self

    def probabilities(self, rows):
        x=matrix(rows); out=np.zeros((len(rows),3))
        for pos, ix in rows.groupby('position').indices.items():
            model=self.states.get(pos)
            if model is None: out[ix,0]=1.; continue
            if isinstance(model,np.ndarray):out[ix]=model
            elif isinstance(model,float): out[ix,int(round(model))]=1.
            else:
                p=model.predict_proba(x.iloc[ix])
                for j,c in enumerate(model.classes_): out[ix,int(c)]=p[:,j]
        return out

    def predict(self, rows, blend=True):
        x=matrix(rows); states=self.probabilities(rows); a=np.zeros((len(rows),len(STATS)))
        components=np.zeros((len(rows),3)); scenario_work=np.zeros((len(rows),2)); details=[]
        for pos,ix in rows.groupby('position').indices.items():
            xx=x.iloc[ix]
            for stat in ['attempts','targets','rushing_attempts','designed','scrambles','kneels']:
                model=self.volumes.get((pos,stat))
                if model is None: continue
                value=np.zeros(len(ix))
                for state in [1,2]:
                    sx=xx.copy(); sx['scenario']=state
                    conditional=np.maximum(_predict(model,sx),0)
                    value += conditional*states[ix,state]
                    if (pos=='QB' and stat=='attempts') or (pos!='QB' and stat in ['rushing_attempts','targets']):
                        scenario_work[ix,state-1]+=conditional
                if stat in STATS: a[ix,STATS.index(stat)]=value
                else: components[ix,['designed','scrambles','kneels'].index(stat)]=value
            if pos=='QB': a[ix,STATS.index('rushing_attempts')]=components[ix].sum(axis=1)
            for stat,parent in PARENTS.items():
                model=self.rates.get((pos,stat))
                if model is None: continue
                rate=_predict(model,xx,'rate')
                if stat in ['completions','receptions','passing_tds','receiving_tds','rushing_tds','interceptions']: rate=np.clip(rate,0,1)
                a[ix,STATS.index(stat)]=a[ix,STATS.index(parent)]*rate
        if blend and self.blends:
            b=baseline(rows)
            for i,r in enumerate(rows.itertuples()):
                for j,s in enumerate(STATS):
                    w=self.blends.get((r.position,r.role_cohort,s),self.blends.get((r.position,s),1.))
                    a[i,j]=w*a[i,j]+(1-w)*b[i,j]
        for child,parent in [('completions','attempts'),('receptions','targets'),('rushing_tds','rushing_attempts'),('receiving_tds','receptions')]:
            a[:,STATS.index(child)]=np.clip(a[:,STATS.index(child)],0,np.maximum(a[:,STATS.index(parent)],0))
        if blend and self.passing_blends:
            a=reconcile_passing(rows,a,self.passing_blends)
        for i,r in enumerate(rows.itertuples()):
            details.append(dict(player_id=r.player_id,game_id=r.game_id,position=r.position,
                p_no_work=float(states[i,0]),p_limited=float(states[i,1]),p_normal=float(states[i,2]),
                shortened_fraction=float(np.clip(scenario_work[i,0]/max(scenario_work[i,1],1e-8),.05,1.)),
                limited_work=float(scenario_work[i,0]),normal_work=float(scenario_work[i,1]),
                expected_designed=float(components[i,0]),expected_scrambles=float(components[i,1]),expected_kneels=float(components[i,2])))
        return derived(a), pd.DataFrame(details)

    def team_budget(self, group):
        x=group[self.team_columns].mean().to_frame().T.fillna(0)
        return {s:max(float(_predict(m,x)[0]),0) for s,m in self.teams.items()}


def reconcile_passing(rows, means, weights):
    """One learned passing/receiving expectation, preserving receiver relative shares."""
    a=means.copy();j=STATS.index
    for _,ix in rows.groupby(['game_id','team']).indices.items():
        qb=rows.iloc[ix].position.eq('QB').to_numpy();catch=rows.iloc[ix].position.isin(PROPS['receptions'].positions).to_numpy()
        qi=ix[qb];ri=ix[catch]
        if not len(qi) or not len(ri):continue
        for passing,receiving,parent in [('completions','receptions','targets'),('passing_yards','receiving_yards',None),('passing_tds','receiving_tds','receptions')]:
            current=float(a[ri,j(receiving)].sum());q=float(a[qi,j(passing)].sum());w=weights[receiving]
            target=max((1-w)*current+w*q,0.)
            if current>1e-8:a[ri,j(receiving)]*=target/current
            if parent:a[ri,j(receiving)]=np.minimum(a[ri,j(receiving)],a[ri,j(parent)])
            # QB assignment remains a game scenario; input means share its total.
            total=a[ri,j(receiving)].sum()
            if q>1e-8:a[qi,j(passing)]*=total/q
    return a


def derived(a):
    a=a.copy(); j=STATS.index
    for total,parts in [('scored_tds',['rushing_tds','receiving_tds']),
                        ('total_tds',['passing_tds','rushing_tds','receiving_tds']),
                        ('scrimmage_yards',['rushing_yards','receiving_yards']),
                        ('passing_rushing_yards',['passing_yards','rushing_yards'])]:
        a[:,j(total)]=sum(a[:,j(s)] for s in parts)
    a[:,j('anytime_td')]=-np.expm1(-np.maximum(a[:,j('scored_tds')],0))
    return a


def baseline(rows):
    """Recent conditional production, multiplied by historical offensive-use frequency."""
    a=np.column_stack([pd.to_numeric(rows.get('lag_'+s,pd.Series(0.,index=rows.index)),errors='coerce').fillna(0) for s in STATS])
    p=rows.usage8.to_numpy(float)
    a*=p[:,None]
    for j,s in enumerate(STATS):
        if PROPS[s].kind=='count': a[:,j]=np.maximum(a[:,j],0)
    return derived(a)


def simulate(model, rows, means, details, n=128):
    """Use the same team-budget and scorer-competition kernel as the incumbent."""
    from .simulation import simulate as joint_simulate
    from .evaluation import validate_draws
    prepared=rows.reset_index(drop=True).copy()
    prepared['opportunity_probability']=1-details.p_no_work.to_numpy()
    prepared['shortened_probability']=np.divide(details.p_limited,1-details.p_no_work,out=np.zeros(len(details)),where=(1-details.p_no_work)>0)
    prepared['shortened_fraction']=details.shortened_fraction.to_numpy()
    for c in ['expected_designed','expected_scrambles','expected_kneels']: prepared[c]=details[c].to_numpy()
    prepared['status']=prepared.get('status',pd.Series('ROSTER_MEMBER',index=prepared.index))
    # Retrospective participation labels must never become pregame inactive flags.
    output=np.zeros((len(rows),n,len(STATS)),dtype='float32'); checks=[]
    for gid,ix in prepared.groupby('game_id').indices.items():
        group=prepared.iloc[ix].reset_index(drop=True)
        draws=joint_simulate(group,means[ix],model,n=n)
        checks.append(dict(game_id=gid,**validate_draws(group,draws)))
        output[ix]=draws
    return output,checks
