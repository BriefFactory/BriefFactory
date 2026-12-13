"""Frozen score models with paired held-out residuals and coherent market probabilities."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from forecast_v2.evidence import now, digest, write_json
from .features import FEATURES, BASE_FEATURES
from . import store

METHODS = ('reference','matchup','catboost')
TARGETS = ['home_points','away_points']


def columns(method):return BASE_FEATURES if method=='reference' else FEATURES


def eligible_qbs(player, stamp):
    expiry=pd.to_datetime(player.role_expires_at_utc,utc=True,errors='coerce')
    return player.loc[player.position.eq('QB') & player.role_status.isin(['LISTED_STARTER','CONFIRMED_STARTER']) &
        player.roster_member.eq(True) & ~player.status.eq('INACTIVE') & expiry.gt(stamp)].drop_duplicates(['game_id','player_id'])


def fit_one(train, method):
    x=train[columns(method)].astype(float);y=train[TARGETS].astype(float)
    if method=='catboost':
        from catboost import CatBoostRegressor
        model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),CatBoostRegressor(iterations=180,depth=4,learning_rate=.04,loss_function='MultiRMSE',l2_leaf_reg=12,random_seed=606,verbose=False,allow_writing_files=False,thread_count=4))
    else:model=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=100. if method=='matchup' else 20.))
    model.fit(x,y)
    return model


def draws(model, frame, residuals, method, n=2048):
    if len(residuals)<50:raise ValueError('At least 50 independently held-out residual pairs required')
    estimates=model.predict(frame[columns(method)].astype(float));result=[]
    for i,r in enumerate(frame.to_dict('records')):
        seed=int(hashlib.sha256((str(r['game_id'])+str(r['period'])+method).encode()).hexdigest()[:8],16)
        rng=np.random.default_rng(seed)
        from .score_distribution import sample
        support=getattr(model,'score_support_',None)
        if support is None:raise ValueError('Football score calibration support required; refit game models')
        result.append(sample(support,estimates[i],rng,n))
    return np.asarray(result)


def probability(samples, market, line=0., team_side='home', comparator='over', equality='no'):
    if market not in {'winner','spread','total','team_total'}:raise ValueError('Unsupported game market')
    if team_side not in {'home','away'} or comparator not in {'over','at_least'} or equality not in {'no','yes','push'}:raise ValueError('Unsupported contract rule')
    h,a=samples[:,0],samples[:,1]
    value=h-a if market in {'winner','spread'} else h+a if market=='total' else h if team_side=='home' else a
    if market in {'winner','spread'} and team_side=='away':value=-value
    threshold=0. if market=='winner' else float(line)
    equal=value==threshold
    yes=value>=threshold if comparator=='at_least' else value>threshold
    if equality=='yes':yes|=equal
    elif equality in {'no','push'}:yes&=~equal
    push=float(equal.mean()) if equality=='push' else 0.
    p=float(yes.mean());return dict(yes=p,no=max(0.,1-p-push),push=push)


def trajectory_draws(bundle,frame,method,period,n=2048):
    """One production kernel shared by historical evaluation and forward forecasts."""
    from .score_distribution import sample
    selected=frame.loc[frame.period.eq(period)];result=[];ot=[]
    for r in selected.to_dict('records'):
        half=frame.loc[frame.game_id.eq(r['game_id'])&frame.period.eq('first_half')]
        full=frame.loc[frame.game_id.eq(r['game_id'])&frame.period.eq('game')]
        if len(half)!=1 or len(full)!=1:raise ValueError('Both game periods must match uniquely')
        estimate=np.r_[bundle['first_half',method]['model'].predict(half[columns(method)])[0],bundle['game',method]['model'].predict(full[columns(method)])[0]]
        rng=np.random.default_rng(int(hashlib.sha256((r['game_id']+method+'trajectory-v1').encode()).hexdigest()[:8],16))
        trajectory=sample(bundle[period,method]['trajectories'],estimate,rng,n)
        result.append(trajectory[:,:2] if period=='first_half' else trajectory[:,2:4])
        ot.append(float((trajectory[:,4]==trajectory[:,5]).mean()) if trajectory.shape[1]>=6 else None)
    return np.asarray(result),ot


def metric_rows(frame, samples, method, period):
    y=frame[TARGETS].to_numpy();pred=samples.mean(axis=1);p=(samples[:,:,0]>samples[:,:,1]).mean(axis=1)
    tie=y[:,0]==y[:,1];won=(y[:,0]>y[:,1]).astype(float)
    result=pd.DataFrame(dict(game_id=frame.game_id.to_numpy(),season=frame.season.to_numpy(),period=period,method=method,
        actual_total=y.sum(axis=1),predicted_total=pred.sum(axis=1),actual_margin=y[:,0]-y[:,1],predicted_margin=pred[:,0]-pred[:,1],
        home_probability=p,home_won=won,predicted_tie=(samples[:,:,0]==samples[:,:,1]).mean(axis=1),
        margin_error=np.abs((pred[:,0]-pred[:,1])-(y[:,0]-y[:,1])),total_error=np.abs(pred.sum(axis=1)-y.sum(axis=1)),
        home_score_error=np.abs(pred[:,0]-y[:,0]),away_score_error=np.abs(pred[:,1]-y[:,1]),
        winner_brier=(p-won)**2,winner_log_loss=-won*np.log(np.clip(p,.001,.999))-(1-won)*np.log(np.clip(1-p,.001,.999)),
        tie=tie))
    for category,values,actual,lines in [('total',samples.sum(axis=2),y.sum(axis=1),[20.5,24.5,28.5] if period=='first_half' else [35.5,45.5,55.5]),
                                        ('spread',samples[:,:,0]-samples[:,:,1],y[:,0]-y[:,1],[-7.5,.5,7.5])]:
        for k,line in enumerate(lines):result[f'{category}_p{k}']=(values>line).mean(axis=1);result[f'{category}_y{k}']=(actual>line).astype(float)
    return result


def train(root):
    cf,cm=store.read(root,'context')
    if cf is None:raise ValueError('Build shared game context first')
    frame=pd.read_parquet(cf/'features.parquet');frame=frame.loc[frame.event_final].dropna(subset=TARGETS)
    identity=store.recipe(root);bundle={};evals=[];development={2024:{},2025:{}}
    for period in ('game','first_half'):
        f=frame.loc[frame.period.eq(period)]
        for method in METHODS:
            print(f'Game model: {period} / {method}',flush=True)
            for test_year in (2024,2025):
                tr=f.loc[f.season.lt(test_year-1)];cal=f.loc[f.season.eq(test_year-1)];te=f.loc[f.season.eq(test_year)]
                if min(len(tr),len(cal),len(te))<50:continue
                m=fit_one(tr,method);res=cal[TARGETS].to_numpy()-m.predict(cal[columns(method)]);m.score_support_=cal[TARGETS].to_numpy()
                from .score_distribution import trajectories
                development[test_year][period,method]=dict(model=m,trajectories=trajectories(frame.loc[frame.season.eq(test_year-1)]))
            tr=f.loc[f.season.le(2024)];cal=f.loc[f.season.eq(2025)]
            if min(len(tr),len(cal))<50:raise ValueError('Insufficient chronological training/calibration coverage')
            m=fit_one(tr,method);res=cal[TARGETS].to_numpy()-m.predict(cal[columns(method)]);m.score_support_=cal[TARGETS].to_numpy()
            from .score_distribution import trajectories
            bundle[period,method]=dict(model=m,residuals=res,calibration_games=cal.game_id.tolist(),trajectories=trajectories(frame.loc[frame.season.eq(2025)]))
    for year,models in development.items():
        test=frame.loc[frame.season.eq(year)]
        for period,method in models:
            if ('game',method) not in models or ('first_half',method) not in models:continue
            samples,_=trajectory_draws(models,test,method,period,512)
            evals.append(metric_rows(test.loc[test.period.eq(period)],samples,method,period))
    path=store.folder(root,'models');joblib.dump(bundle,path/'models.joblib')
    scores=pd.concat(evals,ignore_index=True);scores.to_parquet(path/'development-rows.parquet',index=False)
    summaries=[]
    for (period,method),g in scores.groupby(['period','method']):
        base=scores.loc[scores.period.eq(period)&scores.method.eq('reference')]
        joined=g.merge(base,on=['game_id','period'],suffixes=('','_reference'),validate='one_to_one')
        summary=dict(period=period,method=method,games=len(g),**{c:float(g[c].mean()) for c in ['margin_error','total_error','winner_brier','winner_log_loss']})
        delta=(joined.total_error_reference-joined.total_error).to_numpy();rng=np.random.default_rng(606)
        means=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(500)]
        summary['paired_total_improvement']=float(delta.mean());summary['paired_total_ci95']=np.quantile(means,[.025,.975]).tolist()
        summary['seasons_total_better']=int(sum(gy.total_error.mean()<gy.total_error_reference.mean() for _,gy in joined.groupby('season')))
        bins=[]
        for lo in np.arange(0,1,.1):
            part=g.loc[g.home_probability.ge(lo)&g.home_probability.lt(lo+.100001)]
            if len(part)>=20:bins.append(float(abs(part.home_probability.mean()-part.home_won.mean())))
        enough=g.game_id.nunique()>=100
        summary['signed_total_bias']=float((g.predicted_total-g.actual_total).mean())
        summary['signed_margin_bias']=float((g.predicted_margin-g.actual_margin).mean())
        summary['tie_probability_error']=float(abs(g.predicted_tie.mean()-g.tie.mean()))
        summary['research_checks']=dict(winner=bool(enough and bins and max(bins)<=.1 and summary['tie_probability_error']<=.015),
            total=bool(enough and abs(summary['signed_total_bias'])<=3),spread=bool(enough and abs(summary['signed_margin_bias'])<=2),team_total=False)
        summary['policy_margins']={}
        for category in ['winner','total','spread']:
            delta=(g.home_probability-g.home_won).to_numpy() if category=='winner' else np.column_stack([(g[f'{category}_p{k}']-g[f'{category}_y{k}']).to_numpy() for k in range(3)]).mean(axis=1)
            rng=np.random.default_rng(606);boot=delta[rng.integers(0,len(delta),size=(2000,len(delta)))].mean(axis=1)
            summary['policy_margins'][category]=dict(yes=max(0.,float(np.quantile(boot,.975))),no=max(0.,float(np.quantile(-boot,.975))))
            if category!='winner':
                p=np.concatenate([g[f'{category}_p{k}'] for k in range(3)]);actual=np.concatenate([g[f'{category}_y{k}'] for k in range(3)]);errors=[]
                for lo in np.arange(0,1,.1):
                    mask=(p>=lo)&(p<lo+.1)
                    if mask.sum()>=40:errors.append(float(abs(p[mask].mean()-actual[mask].mean())))
                summary['research_checks'][category] &= bool(errors and max(errors)<=.1)
        summaries.append(summary)
    write_json(path/'development-summary.json',dict(scores=summaries,evidence_class='DEVELOPMENTAL_RECONSTRUCTION',promotion_eligible=False))
    if identity!=store.recipe(root):raise ValueError('Model source changed during training')
    store.publish(root,path,recipe_sha256=identity,context_manifest_sha256=digest(cf/'manifest.json'),model_identity=digest(path/'models.joblib'),training_through=2024,calibration_season=2025,feature_allowlist=FEATURES)
    return path


def forecast(root, season=2026):
    cf,cm=store.read(root,'context');mf,mm=store.read(root,'models')
    if cf is None or mf is None:raise ValueError('Build context and explicitly train game models first')
    if mm['recipe_sha256']!=store.recipe(root):raise ValueError('Game model code changed; explicit training required')
    stamp=pd.Timestamp(now());features=pd.read_parquet(cf/'features.parquet')
    upcoming=features.loc[features.season.eq(season)&features.kickoff_utc.gt(stamp)].copy()
    if upcoming.empty:raise ValueError('No future games available')
    models=joblib.load(mf/'models.joblib');health=cm['health'];checked=pd.to_datetime(health.get('pbp_checked_at'),utc=True,errors='coerce');schedule_time=pd.to_datetime(health.get('schedule_checked_at'),utc=True,errors='coerce')
    latest=json.loads((root/'data/football-research/sources'/f'latest-{season}.json').read_text())
    for name in ['pbp','schedule']:
        rec=latest['assets'][name]
        if cm['source_inventory'].get(rec.get('path'))==rec.get('sha256') and rec.get('status') in {'current','partial'}:
            verified=pd.to_datetime(rec.get('checked_at_utc'),utc=True,errors='coerce')
            if name=='pbp':checked=verified
            else:schedule_time=verified
    current=not health['missing_final_games'] and pd.notna(checked) and pd.notna(schedule_time) and stamp-pd.Timedelta(hours=30)<=checked<=stamp and stamp-pd.Timedelta(hours=6)<=schedule_time<=stamp
    rows=[];all_draws=[];qb_context={};role_source=None
    research=json.loads((mf/'development-summary.json').read_text())['scores']
    research_checks={(r['period'],r['method']):r.get('research_checks',{}) for r in research}
    policy_margins={(r['period'],r['method']):r.get('policy_margins',{}) for r in research}
    from forecast_research.pipeline import read as player_read
    from .features import team
    pf,pm=player_read(root,'forecasts')
    if pf:
        player=pd.read_parquet(pf/'forecasts.parquet');role_source=digest(pf/'manifest.json')
        qbs=eligible_qbs(player,stamp)
        for (gid,t),g in qbs.groupby(['game_id','team']):
            valid=g.loc[pd.to_datetime(g.role_expires_at_utc,utc=True)>stamp]
            if len(valid)==1:qb_context[gid,team(t)]=dict(name=valid.iloc[0].display_name,status=str(valid.iloc[0].status),active=bool(valid.iloc[0].game_active))
    for (period,method),b in models.items():
        f=upcoming.loc[upcoming.period.eq(period)].copy();samples,overtime=trajectory_draws(models,upcoming,method,period)
        for r,s,ot in zip(f.to_dict('records'),samples,overtime):
            ix=len(all_draws);all_draws.append(s);mean=s.mean(axis=0)
            home_qb=qb_context.get((r['game_id'],r['home_team']),{});away_qb=qb_context.get((r['game_id'],r['away_team']),{})
            rows.append(dict(r,home_qb=home_qb.get('name','Unverified'),away_qb=away_qb.get('name','Unverified'),
                starting_qbs_listed=bool(home_qb and away_qb),participation_confirmed=bool(home_qb.get('active') and away_qb.get('active')),
                lineup_note='Listed starters; final participation still needs checking. Matchup candidates use prior QB production and replacement differences; Reference remains a simpler baseline. Future injury effects remain uncertain.',
                forecast_id=hashlib.sha256((mm['model_identity']+str(stamp)+r['game_id']+period+method).encode()).hexdigest(),
                model=method,as_of_utc=stamp.isoformat(),home_estimate=float(mean[0]),away_estimate=float(mean[1]),model_margin=float(mean[0]-mean[1]),
                research_checks=research_checks.get((period,method),{}),
                policy_margins=policy_margins.get((period,method),{}),
                model_total=float(mean.sum()),home_win=float((s[:,0]>s[:,1]).mean()),away_win=float((s[:,1]>s[:,0]).mean()),tie_probability=float((s[:,0]==s[:,1]).mean()),overtime_probability=ot,
                total_p10=float(np.quantile(s.sum(axis=1),.1)),total_p90=float(np.quantile(s.sum(axis=1),.9)),draw_index=ix,input_health_valid=current,
                future_roster_scenario=bool(r['kickoff_utc']>stamp+pd.Timedelta(days=8))))
    path=store.folder(root,'forecasts');pd.DataFrame(rows).to_parquet(path/'forecasts.parquet',index=False);np.save(path/'draws.npy',np.asarray(all_draws),allow_pickle=False)
    store.publish(root,path,as_of_utc=stamp.isoformat(),model_identity=mm['model_identity'],model_manifest_sha256=digest(mf/'manifest.json'),context_manifest_sha256=digest(cf/'manifest.json'),player_role_source_sha256=role_source,health=health,default_method='reference',evidence_class='PROSPECTIVE',season=season)
    return path
