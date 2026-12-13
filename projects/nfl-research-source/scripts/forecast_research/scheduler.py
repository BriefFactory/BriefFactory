"""Durable due-work decisions. Missed pregame windows remain missed."""
import json
import traceback
from pathlib import Path
from forecast_v2.evidence import now,write_json
from .locking import run_lock

from .resources import budget,checkpoint,ResourceDeferred,exception_record,memory_failure

WINDOWS=(1440,360,90,60,30,15)

def due_jobs(games,stamp,receipts):
    import pandas as pd
    stamp=pd.Timestamp(stamp);jobs=[]
    for g in games.drop_duplicates('game_id').to_dict('records'):
        kickoff=pd.Timestamp(g['kickoff_utc'])
        for minutes in WINDOWS:
            # Start ahead of the deadline; completion is independently checked during grading.
            end=kickoff-pd.Timedelta(minutes=minutes);start=end-pd.Timedelta(minutes=10)
            key=f"{g['game_id']}:T{minutes}"
            if key in receipts:continue
            if start<=stamp<=end:jobs.append(dict(key=key,kind='forecast',deadline=end.isoformat(),game_id=g['game_id']))
            elif end<stamp<kickoff:jobs.append(dict(key=key,kind='missed',deadline=end.isoformat(),game_id=g['game_id']))
    return jobs

def tick(root,season):
    # Lock and native admission precede pandas/pipeline imports and stage writes.
    try:
        with run_lock(Path(root)),budget():return _tick_locked(root,season)
    except Exception as exc:
        error=exception_record(exc)
        if not memory_failure(error):raise
        result=dict(error,status='DEFERRED_RESOURCE',observed_at_utc=now(),live_orders_armed=False)
        base=Path(root)/'data/football-research/operations'
        write_json(base/(now().replace(':','').replace('+','_')+'-resource-deferred.json'),result)
        return result

def _tick_locked(root,season):
    import pandas as pd
    from . import sources,pipeline
    root=Path(root);base=root/'data/football-research/operations';base.mkdir(parents=True,exist_ok=True)
    path=base/'jobs.json';state=json.loads(path.read_text()) if path.exists() else {'receipts':{},'last_capture':None}
    if state.get('error_type') or state.get('error'):
        state['prior_error']={k:state[k] for k in ('error_type','error','last_tick_utc') if k in state}
        state.pop('error_type',None);state.pop('error',None)
    stamp=pd.Timestamp(now())
    recover_started(state['receipts'],stamp)
    try:
        if not state.get('last_capture'):
            cf,cm=pipeline.read(root,'context')
            if cf:
                _,sm=sources.load(root,season,names=())
                current_sources={r['path']:r['sha256'] for r in sm['assets'].values() if r.get('path')}
                if current_sources and all(cm['source_inventory'].get(p)==sha for p,sha in current_sources.items()):
                    state['last_capture']=min(r['checked_at_utc'] for r in sm['assets'].values() if r.get('path'))
                    state['daily_capture_date']=str(pd.Timestamp(state['last_capture']).tz_convert('America/New_York').date())
                    state['bootstrap_context']=str(cf.relative_to(root))
        last=pd.to_datetime(state.get('last_capture'),utc=True,errors='coerce')
        local=stamp.tz_convert('America/New_York')
        daily=local.hour>=6 and state.get('daily_capture_date')!=str(local.date())
        # Do not put a full historical context rebuild ahead of near-game work.
        _,early_manifest=sources.load(root,season,names=())
        from build_passing_yards_outcomes import load_games
        early_schedule=early_manifest.get('assets',{}).get('schedule',{})
        essential_window=False
        if early_schedule.get('path'):
            early_games=load_games(root/early_schedule['path'])
            early_times=pd.to_datetime(early_games.kickoff_utc,utc=True)
            essential_window=bool(((early_times>stamp)&(early_times<=stamp+pd.Timedelta(hours=2))).any())
            del early_games,early_times
        capture_due=pd.isna(last) or stamp-last>=pd.Timedelta(hours=6) or daily
        if capture_due and essential_window:
            state['daily_context_refresh']=dict(status='DEFERRED_ESSENTIAL_WINDOW',observed_at_utc=now())
        elif capture_due:
            checkpoint()
            sources.capture(root,season)
            # Capture official event reports through the existing verified parser boundary.
            from forecast_v2.ingestion import capture
            capture(root,season)
            checkpoint()
            pipeline.build_context(root,range(2022,season+1))
            from .views import build
            build(root)
            state['last_capture']=now()
            state['daily_capture_date']=str(local.date())
            state.pop('daily_context_refresh',None)
            from .weather import capture as capture_weather
            capture_weather(root,season)
        checkpoint()
        assets,manifest=sources.load(root,season,names=('schedule',))
        if 'schedule' not in assets:raise ValueError('Schedule unavailable')
        from build_passing_yards_outcomes import load_games
        games=load_games(root/manifest['assets']['schedule']['path'])
        del assets
        upcoming=games.loc[(games.season==season)&pd.to_datetime(games.kickoff_utc,utc=True).gt(stamp)]
        jobs=due_jobs(upcoming,stamp,state['receipts'])
        ready=[j for j in jobs if j['kind']=='forecast']
        for j in jobs:
            if j['kind']=='missed':state['receipts'][j['key']]=dict(status='MISSED',observed_at_utc=now(),deadline=j['deadline'])
        if ready:
            for j in ready:state['receipts'][j['key']]=dict(status='STARTED',started_at_utc=now(),deadline=j['deadline'])
            write_json(path,state)
            from forecast_v2.ingestion import capture
            capture(root,season)
            source=sources.capture(root,season,names=['schedule','roster','depth','injuries'])
            checkpoint()
            folder=pipeline.forecast(root,season);completed=pd.Timestamp(now())
            for j in ready:state['receipts'][j['key']]=dict(status='COMPLETE' if completed<=pd.Timestamp(j['deadline']) else 'LATE',
                completed_at_utc=completed.isoformat(),deadline=j['deadline'],run=str(folder.relative_to(root)))
        near=upcoming.loc[pd.to_datetime(upcoming.kickoff_utc,utc=True).le(stamp+pd.Timedelta(hours=2))]
        if not near.empty:
            if not ready:
                from forecast_v2.ingestion import capture
                capture(root,season)
        cf,_=pipeline.read(root,'context');ff,_=pipeline.read(root,'forecasts')
        grade_key=str(cf)+'|'+str(ff)
        if state.get('last_grade_inputs')!=grade_key:
            checkpoint()
            pipeline.grade(root);state['last_grade_inputs']=grade_key
            from .season_evaluation import grade
            grade(root)
        if ready or not near.empty:
            # Essential near-game price capture precedes nonessential research.
            from paper_experiments.refresh_prices import refresh
            try:refresh(root);state.pop('price_error',None)
            except ResourceDeferred:raise
            except MemoryError:raise
            except Exception as exc:state['price_error']=type(exc).__name__
        from game_research.operations import tick as game_tick
        checkpoint()
        state['game_research']=game_tick(root,season)
        if memory_failure(state['game_research']):
            raise ResourceDeferred('Game work refused: '+str(state['game_research'].get('error_type')))
        from .shadow_work import refresh_shadow
        checkpoint()
        state['forecast_challengers']=refresh_shadow(root)
        if memory_failure(state['forecast_challengers']) or state['forecast_challengers']['status']=='DEFERRED_RESOURCE':
            raise ResourceDeferred('Shadow work refused at '+str(state['forecast_challengers'].get('failed_stage'))+': '+str(state['forecast_challengers'].get('error')))
        if state['forecast_challengers']['status']=='FAILED':raise RuntimeError('Optional shadow work failed: '+str(state['forecast_challengers'].get('error')))
        state.update(status='OK' if state['game_research']['status'] in {'OK','NOT_INITIALIZED'} else 'FAILED',last_tick_utc=now(),live_orders_armed=False)
        if state['status']=='OK' and state.get('daily_context_refresh',{}).get('status')=='DEFERRED_ESSENTIAL_WINDOW':
            state['status']='PARTIAL_DEFERRED'
    except Exception as exc:
        error=exception_record(exc)
        state.update(error,status='DEFERRED_RESOURCE' if memory_failure(error) else 'FAILED',last_tick_utc=now(),live_orders_armed=False)
        if not memory_failure(error):print(traceback.format_exc(),flush=True)
    write_json(path,state)
    write_json(base/(pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')+'.json'),state)
    return state


def recover_started(receipts,stamp):
    """The shared lock proves no earlier worker still owns these receipts.

    A crashed attempt is retained as failed, never relabeled timely or retried
    under the same prospective window after its deadline.
    """
    for receipt in receipts.values():
        if receipt.get('status')=='STARTED':receipt.update(status='FAILED_INTERRUPTED',interrupted_at_utc=str(stamp),prior_status='STARTED')
