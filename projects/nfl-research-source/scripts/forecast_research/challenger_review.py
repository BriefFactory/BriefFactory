"""Matched prospective comparisons against the actual archived incumbent forecast."""
import json
from pathlib import Path
import pandas as pd
from forecast_v2.evidence import digest,write_json,now
from .pipeline import read,new_folder,publish
from .challenger_program import lock,verify_inventory,paired


def review(root):
    root=Path(root)
    with lock(root):
        gp,gm=read(root,'challenger-grades')
        if gp is None:return None
        frame=pd.read_parquet(gp/'player-results.parquet')
        if frame.empty: settled=frame
        else:settled=frame.loc[frame.actual.notna()&frame.prospective_valid.eq(True)]
        references={};errors=[];comparisons=[]
        for manifest in (root/'data/football-research/challenger-forecasts').glob('*/manifest.json'):
            try:
                meta=json.loads(manifest.read_text())
                if not meta.get('complete'):continue
                references[meta['created_at_utc']]=meta
            except (OSError,ValueError,KeyError) as exc:errors.append(dict(path=str(manifest.relative_to(root)),error=str(exc)))
        if len(settled):
            for identity,f in settled.groupby('model_identity'):
                f=f.loc[f.prior_usage.ge(.5)]
                if f.empty:continue
                baseline=f.loc[f.arm.eq('recent_baseline')]
                if len(baseline):
                    comparisons.extend([dict(r,model_identity=identity) for r in paired(f.loc[f.arm.ne('recent_baseline')],baseline,'recent_baseline')])
                matched=[]
                for stamp,g in f.groupby('publication_utc'):
                    try:
                        meta=references[stamp];p=(root/meta['source_forecast_path']).resolve()
                        if not p.is_relative_to((root/'data/football-research/forecasts').resolve()):raise ValueError('Invalid incumbent path')
                        if digest(p/'manifest.json')!=meta['source_forecast_sha256']:raise ValueError('Incumbent manifest changed')
                        pm=json.loads((p/'manifest.json').read_text());verify_inventory(p,pm['files'])
                        old=pd.read_parquet(p/'forecasts.parquet')
                        old=old.loc[old.profile.eq('core')&old.period.eq('game')&old.input_health_valid.eq(True)]
                        old=old.loc[pd.to_datetime(old.kickoff_utc,utc=True)-pd.Timedelta(minutes=15)>=pd.Timestamp(pm['created_at_utc'])]
                        keys=['game_id','player_id','position','stat']
                        joined=g.merge(old[keys+['predicted_mean','model_identity']],on=keys,suffixes=('','_incumbent'),validate='many_to_one')
                        matched.append(joined)
                    except (OSError,ValueError,KeyError) as exc:errors.append(dict(publication=stamp,error=str(exc)))
                if matched:
                    m=pd.concat(matched,ignore_index=True)
                    # Each paired challenger uses its own contemporaneous parent;
                    # never substitute a later incumbent refresh for an older one.
                    for arm,g in m.groupby('arm'):
                        ref=g[['game_id','player_id','position','stat','actual','predicted_mean']].rename(columns={'predicted_mean':'prediction'})
                        comparisons.extend([dict(r,model_identity=identity) for r in paired(g,ref,'archived_incumbent')])
        for r in comparisons:
            # paired() also serves development; this review explicitly supplies
            # only publication-timely, independently settled future cases.
            r['evidence_class']='PROSPECTIVE_RESEARCH';r['promoted']=False;r['population']='established_usage'
            r['status']='More future evidence and category validation required'
        out=new_folder(root,'challenger-review')
        write_json(out/'summary.json',dict(paired=comparisons,errors=errors,live_orders_armed=False,
            promotion_enabled=False,limitation='Comparisons alone do not establish calibration, multiplicity control, complete-period validation or paper-policy profitability.'))
        publish(root,out,dict(grade_manifest_sha256=digest(gp/'manifest.json'),review_recipe_sha256=digest(__file__),promoted=False))
        return out


def update(root):
    """Report optional review failure without blocking the existing paper desk."""
    try:result=dict(status='OK',path=str(review(root)))
    except Exception as exc:
        result=dict(status='FAILED',error_type=type(exc).__name__,error=str(exc))
        print('Challenger comparison unavailable: '+str(exc),flush=True)
    result.update(observed_at_utc=now(),live_orders_armed=False)
    write_json(Path(root)/'data/football-research/challenger-operations/review-latest.json',result)
    return result
