"""Append-only development, prospective collection and grading for role challengers.

No reader of this namespace is allowed to create picks or approve a model.
Historical rolling folds are development evidence even when chronologically held out.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest, now, write_json
from .pipeline import read, new_folder, publish
from .challengers import (VERSION, ARMS, FOCUS, COLUMNS, Specialist, history_inputs,
                         forward_inputs, baseline, simulate, VOLUMES, attach_historical_roles)
from .models import STATS
from .catalog import PROPS
from .evaluation import crps

POLICY = dict(version=VERSION, arms=list(ARMS), period='game',
    features=COLUMNS, registered_categories=list(FOCUS), seeds=[606],
    recency_half_life_days=365.25, exposure_states=['no_offensive_work','limited_role','normal_role'],
    no_injury_diagnoses=True, retrospective_evidence='DEVELOPMENT_ONLY',
    role_policy='DATED_DEPTH_WHEN_AVAILABLE_LEGACY_WEEKLY_RECONSTRUCTION_OTHERWISE',
    promotion='DISABLED_PENDING_PROSPECTIVE_CATEGORY_REVIEW', live_orders_armed=False,
    prices_in_features=False, probability_thresholds='TRAINING_NORMAL_ROLE_QUANTILES',
    limitations=['Full-game challenger; quarter/half models remain the incumbent',
                 'Historical rosters and advanced features are reconstructed, not point-in-time',
                 'Route counts unavailable: no fabricated route participation',
                 'No priced-policy or profitability approval from these experiments'])


@contextmanager
def lock(root):
    """Independent lock: read frozen incumbent files without interrupting refresh."""
    import msvcrt
    p=Path(root)/'data/football-research/challenger-operations/run.lock'
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+b') as stream:
        if p.stat().st_size==0: stream.write(b'0'); stream.flush()
        stream.seek(0)
        try: msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: raise RuntimeError('Another challenger operation is running') from None
        try: yield
        finally: stream.seek(0); msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def recipe(root):
    names=['challengers.py','challenger_program.py','workload.py','context.py','models.py',
           'simulation.py','joint_distribution.py','allocation.py','evaluation.py','catalog.py']
    return {str(Path('scripts/forecast_research')/n):digest(Path(root)/'scripts/forecast_research'/n) for n in names}


def preserved(root):
    paths=[]
    for kind in ['forecasts','models','workload-models','final-calibration','distribution-validation','distribution-holdout']:
        for manifest in (Path(root)/'data/football-research'/kind).glob('*/manifest.json'):
            paths.append(manifest)
    base=Path(root)/'data/paper-experiments'
    if base.exists(): paths += [p for p in base.rglob('*') if p.is_file() and p.suffix in {'.json','.jsonl','.csv','.parquet'} and p.name!='latest.json']
    return {str(p.relative_to(root)):digest(p) for p in paths}


def verify_inventory(root, inventory):
    changed=[p for p,sha in inventory.items() if not (Path(root)/p).is_file() or digest(Path(root)/p)!=sha]
    if changed: raise ValueError('Preserved source/evidence changed: '+', '.join(changed[:3]))


def thresholds(train):
    result={}
    for pos,g in train.loc[train.exposure_state.eq(2)].groupby('position'):
        for stat in FOCUS:
            if pos not in PROPS[stat].positions: continue
            if stat=='anytime_td': values=[.5]
            else: values=sorted(set((np.floor(g[stat].quantile([.25,.5,.75]).to_numpy())+.5).tolist()))
            result[pos,stat]=values
    return result


def records(rows, draws, intended, arm, fold, grid, identity='development'):
    result=[]
    for i,r in enumerate(rows.to_dict('records')):
        for stat in FOCUS:
            if r['position'] not in PROPS[stat].positions: continue
            j=STATS.index(stat); v=draws[i,:,j]; actual=r.get(stat,np.nan)
            has_y=bool(pd.notna(actual)); lo,hi=np.quantile(v,[.1,.9])
            cases=[dict(line=line,p_yes=float((v>line).mean()),actual_yes=int(actual>line) if has_y else None)
                   for line in grid.get((r['position'],stat),[])]
            row={k:r.get(k) for k in ['player_id','display_name','game_id','team','opponent','position','role_cohort','kickoff_utc','season','week','status','role_status','game_active','exposure_state']}
            result.append(dict(row,stat=stat,period='game',arm=arm,fold=fold,model_identity=identity,
                prediction=float(v.mean()),intended_mean=float(intended[i,j]),actual=float(actual) if has_y else None,
                p10=float(lo),p90=float(hi),crps=crps(v,actual) if has_y else None,
                threshold_cases=json.dumps(cases),prior_usage=float(r.get('usage8',0)),
                model_promoted=False,live_orders_armed=False))
    return pd.DataFrame(result)


def scores(frame):
    result=[]
    if frame.empty: return result
    for (fold,arm,pos,stat),g in frame.groupby(['fold','arm','position','stat']):
        g=g.loc[g.actual.notna()]
        if g.empty: continue
        for population,part in [('all_observed_roster',g),('established_usage',g.loc[g.prior_usage.ge(.5)])]:
            if part.empty: continue
            delta=part.prediction-part.actual
            bins=[]; cases=[]
            for r in part.itertuples():
                for c in json.loads(r.threshold_cases):
                    if c['actual_yes'] is not None:
                        cases.append(dict(c,game=r.game_id,player=r.player_id))
            cc=pd.DataFrame(cases)
            if len(cc):
                cc['bin']=(cc.p_yes*5).astype(int).clip(upper=4)
                for b,bg in cc.groupby('bin'):
                    bins.append(dict(bin=int(b),forecast=float(bg.p_yes.mean()),observed=float(bg.actual_yes.mean()),
                                     outcomes=len(bg[['game','player']].drop_duplicates()),games=bg.game.nunique()))
            result.append(dict(fold=fold,arm=arm,position=pos,stat=stat,population=population,
                n=len(part),games=part.game_id.nunique(),weeks=len(part[['season','week']].drop_duplicates()),
                mae=float(delta.abs().mean()),bias=float(delta.mean()),crps=float(part.crps.mean()) if part.crps.notna().any() else None,
                coverage80=float(((part.actual>=part.p10)&(part.actual<=part.p90)).mean()),
                brier=float(((part.prediction-part.actual)**2).mean()) if stat=='anytime_td' else None,
                threshold_brier=float(((cc.p_yes-cc.actual_yes)**2).mean()) if len(cc) else None,
                probability_bins=bins,approval='Research only'))
    return result


def paired(frame, reference, label):
    keys=['game_id','player_id','position','stat']
    ref=reference[keys+['actual','prediction']].rename(columns={'prediction':'reference','actual':'reference_actual'})
    if ref.duplicated(keys).any(): raise ValueError('Ambiguous reference outcomes')
    result=[]
    for (fold,arm),f in frame.groupby(['fold','arm']):
        m=f.merge(ref,on=keys,validate='many_to_one')
        mismatch=~np.isclose(m.actual,m.reference_actual)
        dropped=int(mismatch.sum()); m=m.loc[~mismatch]
        for (pos,stat),g in m.groupby(['position','stat']):
            loss=lambda x:(x-g.actual)**2 if stat=='anytime_td' else (x-g.actual).abs()
            dif=loss(g.prediction)-loss(g.reference)
            bygame=pd.DataFrame({'game':g.game_id,'delta':dif}).groupby('game').delta.mean().to_numpy()
            rng=np.random.default_rng(606)
            boot=rng.choice(bygame,(1000,len(bygame)),replace=True).mean(axis=1)
            result.append(dict(fold=fold,arm=arm,position=pos,stat=stat,reference=label,n=len(g),games=len(bygame),
                challenger_loss=float(loss(g.prediction).mean()),reference_loss=float(loss(g.reference).mean()),
                game_delta=float(bygame.mean()),delta_lower95=float(np.quantile(boot,.025)),delta_upper95=float(np.quantile(boot,.975)),
                changed_labels_excluded=dropped,evidence_class='DEVELOPMENT_ONLY',promoted=False))
    return result


def run_development(root, iterations=100, draws=128):
    root=Path(root)
    with lock(root):
        cp,cm=read(root,'context')
        if cp is None: raise ValueError('No complete context publication')
        source=recipe(root); before=preserved(root)
        out=new_folder(root,'challenger-development')
        registration=dict(POLICY,registered_at_utc=now(),iterations=iterations,draws=draws,
            folds=[dict(train_through=2023,calibration=2024,test=2025),dict(train_through=2024,calibration=2025,test=2026)],
            deployment=dict(train_through=2025,calibration=2026),source_recipe=source)
        write_json(out/'registration.json',registration); write_json(out/'preserved.json',before)
        print('Challengers: loading verified full-game outcomes',flush=True)
        raw=pd.read_parquet(cp/'features.parquet',filters=[('period','=','game')])
        print('Challengers: attaching historical depth roles without using game participation labels',flush=True)
        raw=attach_historical_roles(root,cp,raw)
        data,population=history_inputs(raw); del raw
        evaluated=[]; diagnostic=[]; comparisons=[]; checks=[]
        for year in [2025,2026]:
            train=data.loc[data.season.le(year-2)].reset_index(drop=True)
            cal=data.loc[data.season.eq(year-1)].reset_index(drop=True)
            test=data.loc[data.season.eq(year)].reset_index(drop=True)
            if train.empty or cal.empty or test.empty: continue
            fold=f'rolling_{year}'; grid=thresholds(train)
            if cal.kickoff_utc.max()>=test.kickoff_utc.min(): raise ValueError('Calibration overlaps evaluation')
            for recent in [False,True]:
                arm='specialist_recent' if recent else 'specialist'
                print(f'Challengers: {fold}, fitting {arm} on {len(train):,} rows',flush=True)
                model=Specialist(recent,iterations).fit(train,cal)
                joblib.dump(model,out/f'{fold}-{arm}.joblib')
                # Evaluate bounded weekly batches and visibly report progress.
                for week,g in test.groupby('week'):
                    g=g.reset_index(drop=True); means,detail=model.predict(g)
                    samples,check=simulate(model,g,means,detail,draws); checks.extend(check)
                    evaluated.append(records(g,samples,means,arm,fold,grid))
                    d=detail.copy(); d['fold']=fold; d['arm']=arm
                    d['actual_exposure_state']=g.exposure_state.to_numpy()
                    for stat in VOLUMES:
                        d['predicted_'+stat]=means[:,STATS.index(stat)];d['actual_'+stat]=g[stat].to_numpy()
                        if stat+'_conditional_mean8' in g: d['recent_'+stat]=g[stat+'_conditional_mean8'].to_numpy()
                    for stat,parent in [('passing_yards','completions'),('receiving_yards','receptions'),('rushing_yards','rushing_attempts'),('receptions','targets')]:
                        d['predicted_rate_'+stat]=np.divide(means[:,STATS.index(stat)],means[:,STATS.index(parent)],out=np.zeros(len(g)),where=means[:,STATS.index(parent)]>0)
                        d['actual_rate_'+stat]=g[stat].div(g[parent].replace(0,np.nan)).to_numpy()
                    diagnostic.append(d)
                    if not recent:
                        base=baseline(g); sd=detail.copy()
                        sd['p_no_work']=1-g.usage8.to_numpy()
                        bs,bc=simulate(model,g,base,sd,draws);checks.extend(bc)
                        evaluated.append(records(g,bs,base,'recent_baseline',fold,grid))
                    print(f'Challengers: {fold} {arm}, week {week} complete',flush=True)
            f=pd.concat([v for v in evaluated if v.fold.iloc[0]==fold],ignore_index=True)
            comparisons+=paired(f.loc[f.arm.ne('recent_baseline')],f.loc[f.arm.eq('recent_baseline')],'recent_baseline')
        frame=pd.concat(evaluated,ignore_index=True)
        for kind in ['distribution-holdout','distribution-validation']:
            p,m=read(root,kind)
            if p:
                reference=pd.read_parquet(p/'player-results.parquet')
                reference=reference.loc[reference.profile.eq('core')&reference.period.eq('game')&reference.stat.isin(FOCUS)]
                comparisons+=paired(frame,reference,'frozen_incumbent_'+kind)
                write_json(out/(kind+'-reference.json'),dict(path=str(p.relative_to(root)),sha256=digest(p/'manifest.json')))
        frame.to_parquet(out/'player-results.parquet',index=False)
        pd.concat(diagnostic,ignore_index=True).to_parquet(out/'stage-errors.parquet',index=False)
        write_json(out/'summary.json',dict(scores=scores(frame),paired=comparisons,policy=POLICY,
            evidence_class='HISTORICAL_DEVELOPMENT_ONLY',structural_checks=checks,promoted=False))
        print('Challengers: fitting frozen forward candidates through 2025; 2026 outcomes calibrate only',flush=True)
        train=data.loc[data.season.le(2025)].reset_index(drop=True)
        cal=data.loc[data.season.eq(2026)].reset_index(drop=True)
        models={arm:Specialist(arm=='specialist_recent',iterations).fit(train,cal) for arm in ARMS if arm!='recent_baseline'}
        model_folder=new_folder(root,'challenger-models')
        joblib.dump(models,model_folder/'models.joblib')
        population.to_parquet(model_folder/'population.parquet',index=False)
        write_json(model_folder/'thresholds.json',[dict(position=k[0],stat=k[1],lines=v) for k,v in thresholds(train).items()])
        write_json(model_folder/'policy.json',registration)
        verify_inventory(root,source);verify_inventory(root,before)
        identity=digest(model_folder/'models.joblib')
        meta=dict(model_identity=identity,source_recipe=source,context_path=str(cp.relative_to(root)),
                  context_manifest_sha256=digest(cp/'manifest.json'),promoted=False,
                  train_end=str(train.kickoff_utc.max()),calibration_end=str(cal.kickoff_utc.max()),
                  evidence_class='RESEARCH_ONLY',full_period_validation=False)
        publish(root,model_folder,meta)
        write_json(out/'preservation.json',dict(files_verified=len(before),unchanged=True,live_orders_armed=False))
        publish(root,out,dict(meta,forward_model_path=str(model_folder.relative_to(root))))
        print(f'Challenger development complete: {out}',flush=True)
        return out


def freeze(root):
    root=Path(root)
    with lock(root):
        mp,mm=read(root,'challenger-models');fp,fm=read(root,'forecasts')
        if mp is None or fp is None: return None
        verify_inventory(root,mm['source_recipe'])
        # Use the incumbent's archived input set; never manufacture an earlier observation.
        asof=now(); source_features=pd.read_parquet(fp/'features.parquet')
        context_path=(root/fm['context_manifest']).resolve()
        if not context_path.is_relative_to((root/'data/football-research/context').resolve()): raise ValueError('Invalid context path')
        context_meta=json.loads((context_path/'manifest.json').read_text())
        verify_inventory(context_path,context_meta['files'])
        history=pd.read_parquet(context_path/'features.parquet',filters=[('period','=','game')])
        history=history.loc[pd.to_datetime(history.source_available_at_utc,utc=True).le(pd.Timestamp(fm['as_of_utc'])) &
                            (pd.to_datetime(history.kickoff_utc,utc=True)+pd.Timedelta(hours=8)).lt(pd.Timestamp(fm['as_of_utc']))]
        _,population=history_inputs(history)
        features=forward_inputs(source_features,population).drop(columns=STATS,errors='ignore')
        features=features.loc[pd.to_datetime(features.kickoff_utc,utc=True)>pd.Timestamp(asof)+pd.Timedelta(minutes=15)].reset_index(drop=True)
        if features.empty: return None
        if pd.Timestamp(mm['calibration_end'])>=pd.to_datetime(features.kickoff_utc,utc=True).min(): raise ValueError('Challenger calibration overlaps forecast')
        # Parent forecasts already enforced source availability and final-game cutoffs.
        if pd.Timestamp(fm['created_at_utc'])>pd.Timestamp(asof): raise ValueError('Future-dated forecast source')
        source_id=hashlib.sha256((digest(fp/'manifest.json')+mm['model_identity']).encode()).hexdigest()
        previous,pm=read(root,'challenger-forecasts')
        if previous and pm.get('source_id')==source_id: return previous
        models=joblib.load(mp/'models.joblib')
        grid={(r['position'],r['stat']):r['lines'] for r in json.loads((mp/'thresholds.json').read_text())}
        out=new_folder(root,'challenger-forecasts');parts=[];checklist=[];diagnostics=[]
        for arm in ARMS:
            model=models['specialist' if arm=='recent_baseline' else arm]
            means,detail=model.predict(features)
            if arm=='recent_baseline': means=baseline(features);detail['p_no_work']=1-features.usage8.to_numpy()
            samples,checks=simulate(model,features,means,detail,n=256)
            record=records(features,samples,means,arm,'prospective',grid,mm['model_identity'])
            record['as_of_utc']=asof
            record['source_forecast_as_of_utc']=fm['as_of_utc']
            # Source health must pass on the actual parent publication as well.
            parent=pd.read_parquet(fp/'forecasts.parquet',columns=['game_id','player_id','input_health_valid']).groupby(['game_id','player_id']).input_health_valid.all()
            record['input_health_valid']=[bool(parent.get((g,p),False)) for g,p in zip(record.game_id,record.player_id)]
            record['sample_index']=np.arange(len(record))
            np.save(out/(arm+'-draws.npy'),np.array([samples[i,:,STATS.index(s)] for i,r in features.iterrows() for s in FOCUS if r.position in PROPS[s].positions],dtype='float32'))
            parts.append(record);checklist+=checks;diagnostics.append(detail.assign(arm=arm))
        pd.concat(parts,ignore_index=True).to_parquet(out/'forecasts.parquet',index=False)
        pd.concat(diagnostics,ignore_index=True).to_parquet(out/'workload-scenarios.parquet',index=False)
        features.to_parquet(out/'features.parquet',index=False)
        verify_inventory(root,mm['source_recipe'])
        publish(root,out,dict(model_identity=mm['model_identity'],source_id=source_id,as_of_utc=asof,
            source_forecast_path=str(fp.relative_to(root)),source_forecast_sha256=digest(fp/'manifest.json'),
            model_path=str(mp.relative_to(root)),model_manifest_sha256=digest(mp/'manifest.json'),
            structural_checks=checklist,evidence_class='FROZEN_FORWARD_RESEARCH',promoted=False,policy=POLICY))
        return out


def grade(root):
    root=Path(root)
    with lock(root):
        cp,cm=read(root,'context')
        if cp is None: return None
        labels=pd.read_parquet(cp/'features.parquet',filters=[('period','=','game')])
        labels=labels.loc[labels.event_final.eq(True)&labels.source_reconciled.eq(True)&labels.stat_observed.eq(True)]
        lookup=labels.set_index(['game_id','player_id']);parts=[];rejected=[]
        for manifest in (root/'data/football-research/challenger-forecasts').glob('*/manifest.json'):
            meta=json.loads(manifest.read_text())
            try:
                if not meta.get('complete') or meta.get('live_orders_armed') is not False: raise ValueError('Incomplete publication')
                verify_inventory(manifest.parent,meta['files'])
                f=pd.read_parquet(manifest.parent/'forecasts.parquet')
                f['publication_utc']=meta['created_at_utc']
                f['prospective_valid']=(pd.to_datetime(f.kickoff_utc,utc=True)-pd.Timedelta(minutes=15)>=pd.Timestamp(meta['created_at_utc']))&f.input_health_valid.eq(True)
                for arm,ix in f.groupby('arm').groups.items():
                    draws=np.load(manifest.parent/(arm+'-draws.npy'),mmap_mode='r',allow_pickle=False)
                    for i in ix:
                        r=f.loc[i];key=(r.game_id,r.player_id)
                        if key not in lookup.index: continue
                        actual=float(lookup.loc[key,r.stat]);v=draws[int(r.sample_index)]
                        f.at[i,'actual']=actual;f.at[i,'crps']=crps(v,actual)
                        cases=json.loads(r.threshold_cases)
                        for c in cases:c['actual_yes']=int(actual>c['line'])
                        f.at[i,'threshold_cases']=json.dumps(cases)
                parts.append(f)
            except (OSError,ValueError,KeyError) as exc: rejected.append(dict(path=str(manifest.relative_to(root)),reason=str(exc)))
        combined=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
        if len(combined):
            combined=combined.loc[combined.prospective_valid].sort_values('publication_utc').drop_duplicates(['model_identity','arm','game_id','player_id','stat'],keep='last')
        out=new_folder(root,'challenger-grades');combined.to_parquet(out/'player-results.parquet',index=False)
        summaries=[]
        if len(combined):
            for identity,g in combined.groupby('model_identity'):
                summaries.extend([dict(s,model_identity=identity) for s in scores(g)])
        write_json(out/'summary.json',dict(scores=summaries,rejected=rejected,pending=int(combined.actual.isna().sum()) if len(combined) else 0,
            evidence_class='PROSPECTIVE_RESEARCH',promotion_enabled=False,policy=POLICY))
        publish(root,out,dict(promoted=False,context_manifest_sha256=digest(cp/'manifest.json')))
        return out


def refresh_shadow(root):
    """Optional initialized shadow collection; failures are visible and never alter picks."""
    if not (Path(root)/'data/football-research/challenger-models/latest.json').exists(): return {'status':'NOT_INITIALIZED'}
    try:
        folder=freeze(root);graded=grade(root)
        result=dict(status='OK',forecast=str(folder) if folder else None,grades=str(graded) if graded else None)
    except Exception as exc:
        result=dict(status='FAILED',error_type=type(exc).__name__,error=str(exc))
        print('Research challenger update failed: '+str(exc),flush=True)
    result.update(observed_at_utc=now(),live_orders_armed=False)
    write_json(Path(root)/'data/football-research/challenger-operations/latest.json',result)
    return result
