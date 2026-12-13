"""Fixed-recipe multivariate challengers with chronological calibration blocks."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from .catalog import PROPS
from .context import feature_columns

STATS=list(PROPS)
METHODS=('baseline','learned_shrinkage','opportunity','catboost','ensemble')

class FootballModels:
    def __init__(self,profile='core'):
        self.profile=profile;self.columns=feature_columns(profile)

    def matrix(self,rows):
        x=rows[self.columns].copy()
        for c in self.columns:
            x[c]=x[c].fillna('UNKNOWN').astype(str) if c in {'position','period'} else pd.to_numeric(x[c],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0)
        return x

    def baseline(self,rows):
        return rows[['lag_'+s for s in STATS]].to_numpy(float).copy()

    def fit(self,train,calibration,iterations=100,play_pools=None):
        if train.empty or calibration.empty or train.kickoff_utc.max()>=calibration.kickoff_utc.min():
            raise ValueError('Overlapping or empty fitting/calibration blocks')
        x=self.matrix(train);y=train[STATS].to_numpy(float)
        self.play_pools=play_pools or {}
        self.scale=np.maximum(np.std(y,axis=0),1)
        self.position_mean=train.groupby(['position','period'])[STATS].mean().to_dict('index')
        base=self.baseline(train)
        prior=np.array([list(self.position_mean[(p,q)].values()) for p,q in zip(train.position,train.period)])
        delta=base-prior
        self.shrink=np.clip(np.sum((y-prior)*delta,axis=0)/(np.sum(delta**2,axis=0)+100),0,1)
        self.role_shrink={};self.role_mean={};self.role_strength={};self.role_gain={}
        if 'role_cohort' in train:
            for key,indices in train.reset_index(drop=True).groupby(['role_cohort','period']).indices.items():
                if len(indices)<30:continue
                self.role_mean[key]=np.mean(y[indices],axis=0)
                d=base[indices]-self.role_mean[key]
                self.role_shrink[key]=np.clip(np.sum((y[indices]-self.role_mean[key])*d,axis=0)/(np.sum(d*d,axis=0)+100),0,1)
                n=train.iloc[indices].prior_n.to_numpy(float)[:,None]
                target=y[indices]-self.role_mean[key];best=np.full(len(STATS),np.inf);strength=np.zeros(len(STATS));gain=np.ones(len(STATS))
                for k in [0.,1.,3.,5.,10.,20.]:
                    component=d*np.divide(n,n+k,out=np.zeros_like(n),where=(n+k)>0)
                    beta=np.clip(np.sum(target*component,axis=0)/(np.sum(component*component,axis=0)+100),0,3)
                    loss=np.mean((target-component*beta)**2,axis=0);improves=loss<best
                    best[improves]=loss[improves];strength[improves]=k;gain[improves]=beta[improves]
                self.role_strength[key]=strength;self.role_gain[key]=gain
        numeric=[c for c in self.columns if c not in {'position','period'}]
        self.linear=make_pipeline(ColumnTransformer([('num',StandardScaler(),numeric),
            ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['position','period'])]),Ridge(alpha=200))
        self.linear.fit(x,y/self.scale)
        self.team_columns=['home','week','team_attempts','team_rushing_attempts','team_targets']
        def team_data(frame):
            keys=['game_id','team','period']
            features=frame.groupby(keys)[self.team_columns].mean()
            features=pd.concat([features,pd.get_dummies(features.index.get_level_values('period'),prefix='period',dtype=float).set_axis(features.index)],axis=1)
            target=frame.groupby(keys)[['attempts','rushing_attempts','targets']].sum()
            for c in target:
                if 'team_actual_'+c in frame:target[c]=frame.groupby(keys)['team_actual_'+c].first().fillna(target[c])
            return features,target
        tx,ty=team_data(train);self.team_feature_names=list(tx)
        self.team_model=make_pipeline(StandardScaler(),Ridge(alpha=200)).fit(tx,ty)
        calibration_days=np.array(sorted(calibration.kickoff_utc.dt.normalize().unique()))
        dispersion_dates=np.concatenate(np.array_split(calibration_days,3)[:2])
        cx,cy=team_data(calibration.loc[calibration.kickoff_utc.dt.normalize().isin(dispersion_dates)]);cx=cx.reindex(columns=self.team_feature_names,fill_value=0)
        self.team_variance=dict(zip(cy.columns,np.mean((cy.to_numpy()-self.team_model.predict(cx))**2,axis=0)))
        ratios=(cy.to_numpy()+1)/(np.maximum(self.team_model.predict(cx),0)+1)
        log=np.log(ratios)
        self.environment_sigma=(float(np.std(log.mean(axis=1)))/2,float(np.std(log[:,2]-log[:,1]))/4)
        overtime=train.loc[train.period.eq('ot')].groupby('game_id')[['attempts','rushing_attempts']].sum()
        self.overtime_probability=float(overtime.sum(axis=1).gt(0).mean()) if len(overtime) else 0.
        self.cat=CatBoostRegressor(loss_function='MultiRMSE',iterations=iterations,depth=4,learning_rate=.05,
            l2_leaf_reg=12,random_seed=606,thread_count=4,verbose=False,allow_writing_files=False,allow_const_label=True)
        self.cat.fit(x,y/self.scale,cat_features=['position','period'])
        days=np.array(sorted(calibration.kickoff_utc.dt.normalize().unique()))
        if len(days)<9: raise ValueError('Too few independent calibration dates')
        blocks=np.array_split(days,3)
        self.blocks={str(i):[str(b[0]),str(b[-1])] for i,b in enumerate(blocks)}
        blend=calibration.loc[calibration.kickoff_utc.dt.normalize().isin(blocks[0])]
        fit=calibration.loc[calibration.kickoff_utc.dt.normalize().isin(blocks[1])]
        validation=calibration.loc[calibration.kickoff_utc.dt.normalize().isin(blocks[2])]
        from forecast_v2.calibration import fit_blend
        raw=self.predict(blend,calibrated=False);self.weights={}
        for j,s in enumerate(STATS):
            w,_=fit_blend({m:raw[m][:,j] for m in METHODS[:-1]},blend[s],METHODS[:-1]);self.weights[s]=w
        self.calibrators={};raw=self.predict(fit,calibrated=False)
        for m,values in raw.items():
            for j,s in enumerate(STATS):
                if PROPS[s].kind=='binary' and fit[s].nunique()>1:
                    logits=np.log(np.clip(values[:,j],1e-5,1-1e-5)/np.clip(1-values[:,j],1e-5,1))[:,None]
                    self.calibrators[(m,s)]=LogisticRegression(C=.1).fit(logits,fit[s])
        # Leave the final date block untouched for final-kernel rate calibration
        # and its disjoint validation block.
        validation=fit
        preds=self.predict(validation);self.residuals={};self.variance={}
        for m,values in preds.items():
            for period,indices in validation.reset_index(drop=True).groupby('period').indices.items():
                for j,s in enumerate(STATS):
                    residual=validation.iloc[indices][s].to_numpy()-values[indices,j]
                    self.residuals[(m,s,period)]=residual.astype('float32')
                    self.variance[(s,period)]=float(np.mean(residual**2))
                    for pos in validation.iloc[indices].position.unique():
                        mask=validation.iloc[indices].position.eq(pos).to_numpy()
                        self.variance[(s,period,pos)]=float(np.mean(residual[mask]**2))
        self.train_end=str(train.kickoff_utc.max());self.calibration_end=str(calibration.kickoff_utc.max())
        self.n_train=len(train);self.n_calibration=len(calibration)
        return self

    def predict(self,rows,calibrated=True):
        x=self.matrix(rows);base=self.baseline(rows)
        prior=np.array([[self.position_mean.get((p,q),{}).get(s,0) for s in STATS] for p,q in zip(rows.position,rows.period)])
        linear=self.linear.predict(x)*self.scale
        # Explicit opportunity/efficiency decomposition, using lagged rate shrinkage.
        for child,parent in {'passing_yards':'attempts','passing_tds':'attempts','completions':'attempts',
                             'receiving_yards':'targets','receptions':'targets','receiving_tds':'targets',
                             'rushing_yards':'rushing_attempts','rushing_tds':'rushing_attempts'}.items():
            j,k=STATS.index(child),STATS.index(parent)
            rate=np.divide(base[:,j],base[:,k],out=np.zeros(len(rows)),where=base[:,k]>0)
            linear[:,j]=np.maximum(linear[:,k],0)*rate
        shrink=np.broadcast_to(self.shrink,base.shape).copy()
        for i,r in enumerate(rows.to_dict('records')):
            key=(r.get('role_cohort'),r['period'])
            if key in getattr(self,'role_mean',{}):
                prior[i]=self.role_mean[key];shrink[i]=self.role_shrink[key]
                if key in getattr(self,'role_strength',{}):
                    n=float(r.get('prior_n',0));strength=self.role_strength[key]
                    shrink[i]=self.role_gain[key]*np.divide(n,n+strength,out=np.zeros_like(strength),where=(n+strength)>0)
        result=dict(baseline=base,learned_shrinkage=shrink*base+(1-shrink)*prior,
                    opportunity=linear,catboost=self.cat.predict(x)*self.scale)
        if hasattr(self,'weights'):
            result['ensemble']=np.column_stack([sum(w*result[m][:,j] for w,m in zip(self.weights[s],METHODS[:-1])) for j,s in enumerate(STATS)])
        for m,a in result.items():
            for j,s in enumerate(STATS):
                if PROPS[s].kind=='binary':
                    a[:,j]=np.clip(a[:,j],0,1)
                    if calibrated and (m,s) in getattr(self,'calibrators',{}):
                        p=np.clip(a[:,j],1e-5,1-1e-5);a[:,j]=self.calibrators[(m,s)].predict_proba(np.log(p/(1-p))[:,None])[:,1]
                elif PROPS[s].kind=='count': a[:,j]=np.maximum(a[:,j],0)
        return result

    def team_budget(self,group):
        x={c:float(group[c].mean()) for c in self.team_columns}
        x['period_'+str(group.period.iloc[0])]=1.
        frame=pd.DataFrame([x]).reindex(columns=self.team_feature_names,fill_value=0)
        return dict(zip(['attempts','rushing_attempts','targets'],np.maximum(self.team_model.predict(frame)[0],0)))

# Compatibility entry points use the same kernel as current forecasts.
def sample_count(*args, **kwargs):
    from .joint_distribution import sample_count as implementation
    return implementation(*args, **kwargs)

def joint_draws(*args, **kwargs):
    from .joint_distribution import joint_draws as implementation
    return implementation(*args, **kwargs)

def reconcile_periods(*args, **kwargs):
    from .joint_distribution import reconcile_periods as implementation
    return implementation(*args, **kwargs)
