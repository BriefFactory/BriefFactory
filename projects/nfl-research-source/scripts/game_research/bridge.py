"""Game-to-player opportunity ablation. Never replaces or promotes player predictions."""
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from forecast_v2.evidence import digest,write_json,now
from . import store
from .features import FEATURES,team

TARGETS=[s+'_'+v+'_actual' for s in ['home','away'] for v in ['dropbacks','rushes']]


def baseline(f):
    return np.column_stack([f[s+'_plays']*(f[s+'_pass_rate'] if v=='dropbacks' else 1-f[s+'_pass_rate']) for s in ['home','away'] for v in ['dropbacks','rushes']])


def fit(root):
    p,m=store.read(root,'context');f=pd.read_parquet(p/'features.parquet');f=f.loc[f.period.eq('game')&f.event_final].dropna(subset=TARGETS)
    tr=f.loc[f.season.le(2024)];cal=f.loc[f.season.eq(2025)]
    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=100.))
    model.fit(tr[FEATURES],tr[TARGETS]);raw=model.predict(cal[FEATURES]);base=baseline(cal);y=cal[TARGETS].to_numpy()
    weights=[]
    for j in range(4):
        choices=np.linspace(0,1,11);weights.append(float(min(choices,key=lambda w:np.mean((base[:,j]+w*(raw[:,j]-base[:,j])-y[:,j])**2))))
    path=store.folder(root,'opportunity-models');joblib.dump(dict(model=model,weights=weights),path/'model.joblib')
    write_json(path/'calibration.json',dict(calibration_season=2025,rows=len(cal),shrinkage_weights=weights,
        baseline_mae=np.mean(np.abs(base-y),axis=0).tolist(),calibrated_mae=np.mean(np.abs(base+(raw-base)*weights-y),axis=0).tolist(),
        targets=TARGETS,evidence_class='CALIBRATION_NOT_HELD_OUT_PERFORMANCE',promotion_eligible=False))
    store.publish(root,path,model_identity=digest(path/'model.joblib'),recipe_sha256=store.recipe(root),bridge_sha256=digest(__file__),context_manifest_sha256=digest(p/'manifest.json'))


def forecast(root):
    from forecast_research.pipeline import read as player_read
    op,om=store.read(root,'opportunity-models');cf,cm=store.read(root,'context');pf,pm=player_read(root,'forecasts')
    if not all([op,cf,pf]):return
    if om['recipe_sha256']!=store.recipe(root) or om['bridge_sha256']!=digest(__file__):raise ValueError('Opportunity recipe changed; explicit training required')
    gf=pd.read_parquet(cf/'features.parquet');gf=gf.loc[gf.period.eq('game')&gf.kickoff_utc.gt(pd.Timestamp(now()))]
    bundle=joblib.load(op/'model.joblib');base=baseline(gf);prediction=base+(bundle['model'].predict(gf[FEATURES])-base)*bundle['weights']
    factors=np.clip(prediction/np.maximum(base,1),.5,1.5)
    context={}
    for i,r in enumerate(gf.to_dict('records')):
        for side,j in [('home',0),('away',2)]:context[r['game_id'],r[side+'_team']]=dict(pass_factor=float(factors[i,j]),rush_factor=float(factors[i,j+1]),dropbacks=float(prediction[i,j]),rushes=float(prediction[i,j+1]))
    f=pd.read_parquet(pf/'forecasts.parquet');f=f.loc[f.profile.eq('core')&f.period.eq('game')&pd.to_datetime(f.kickoff_utc,utc=True).gt(pd.Timestamp(now()))]
    rows=[]
    for r in f.to_dict('records'):
        c=context.get((r['game_id'],team(r['team'])))
        if not c or r['stat'] not in {'passing_yards','attempts','completions','receiving_yards','receptions','rushing_yards','rushing_attempts','carries'}:continue
        factor=c['rush_factor'] if r['stat'] in {'rushing_yards','rushing_attempts','carries'} else c['pass_factor']
        rows.append(dict(player_id=r['player_id'],display_name=r['display_name'],team=r['team'],game_id=r['game_id'],kickoff_utc=r['kickoff_utc'],prop_family=r['prop_family'],period='game',
            original_forecast_id=r['forecast_id'],original_mean=r['predicted_mean'],experimental_mean=r['predicted_mean']*factor,factor=factor,
            input_health_valid=r['input_health_valid'],method='game_context_opportunity',paper_eligible=False))
    path=store.folder(root,'player-ablation');pd.DataFrame(rows).to_parquet(path/'projections.parquet',index=False)
    identity=hashlib.sha256((om['model_identity']+pm['model_identity']+digest(__file__)).encode()).hexdigest()
    store.publish(root,path,as_of_utc=now(),model_identity=identity,opportunity_model_identity=om['model_identity'],baseline_model_identity=pm['model_identity'],player_manifest_sha256=digest(pf/'manifest.json'),game_context_sha256=digest(cf/'manifest.json'),
        scope='Volume-stat sensitivity ablation; not a joint player simulation or a promoted model',promotion_eligible=False)


def grade(root):
    from forecast_research.pipeline import read as player_read
    from forecast_research.settlement import labels
    cf,_=player_read(root,'context')
    if not cf:return
    outcomes=labels(root,cf);frames=[]
    for manifest in (root/'data/game-research/player-ablation').glob('*/manifest.json'):
        m=json.loads(manifest.read_text());p=manifest.parent/'projections.parquet'
        if digest(p)!=m['files']['projections.parquet']:raise ValueError('Ablation archive changed')
        f=pd.read_parquet(p)
        if f.empty:continue
        valid=pd.to_datetime(f.kickoff_utc,utc=True)-pd.Timedelta(minutes=15)>=pd.Timestamp(m['created_at_utc'])
        f=f.loc[valid&f.input_health_valid.eq(True)].merge(outcomes,on=['player_id','game_id','prop_family','period'],validate='many_to_one')
        observed=f.get('stat_observed',f.participation_flag.eq('PLAYED')).eq(True)
        f=f.loc[f.event_final.eq(True)&observed&f.official_outcome.notna()];f['issued_at']=m['created_at_utc'];f['model_identity']=m['model_identity'];frames.append(f)
    f=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame();summary=[]
    if len(f):
        f=f.sort_values('issued_at').drop_duplicates(['player_id','game_id','prop_family','model_identity'],keep='last')
        for (family,identity),g in f.groupby(['prop_family','model_identity']):
            summary.append(dict(category=family,model_identity=identity,players=len(g),games=int(g.game_id.nunique()),original_mae=float((g.original_mean-g.official_outcome).abs().mean()),experimental_mae=float((g.experimental_mean-g.official_outcome).abs().mean())))
    path=store.folder(root,'player-ablation-grades');f.to_parquet(path/'results.parquet',index=False);write_json(path/'summary.json',summary);store.publish(root,path,promotion_eligible=False)
