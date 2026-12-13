"""Separate data, fitting and forecasting commands; refresh never silently refits."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['capture','context','fit','fit-workload','calibrate','validate','validate-holdout','forecast','grade','refresh','tick','season','scenario'])
    p.add_argument('--season',type=int,default=2026);p.add_argument('--history',action='store_true')
    p.add_argument('--iterations',type=int,default=100)
    p.add_argument('--player-id')
    a=p.parse_args();seasons=list(range(2022,a.season+1)) if a.history else [a.season]
    if a.action=='tick':
        from forecast_research.scheduler import tick
        try:result=tick(ROOT,a.season)
        except RuntimeError as exc:
            if str(exc)!='Another Lane 06 refresh is running':raise
            from forecast_v2.evidence import now,write_json
            folder=ROOT/'data/football-research/operations';folder.mkdir(parents=True,exist_ok=True)
            stamp=now();write_json(folder/(stamp.replace(':','').replace('+','_')+'-busy.json'),dict(status='SKIPPED_BUSY',observed_at_utc=stamp,live_orders_armed=False))
            print('A Lane 06 update is already running; the scheduler will check again.');return
        if result['status'] in {'DEFERRED_RESOURCE','PARTIAL_DEFERRED'}:raise SystemExit(75)
        if result['status']=='FAILED':raise SystemExit(1)
        return
    from forecast_research.locking import run_lock
    from forecast_research.resources import budget
    with run_lock(ROOT),budget():
        from forecast_research import sources,pipeline
        if a.action in {'capture','refresh'}:
            for s in seasons:sources.capture(ROOT,s)
            from forecast_v2.ingestion import capture
            capture(ROOT,a.season)
            from forecast_research.weather import capture as capture_weather
            capture_weather(ROOT,a.season)
        if a.action in {'context','refresh'}:pipeline.build_context(ROOT,range(2022,a.season+1))
        if a.action=='fit':pipeline.fit(ROOT,a.iterations)
        if a.action=='fit-workload':
            from forecast_research.workload import fit
            fit(ROOT)
        if a.action=='calibrate':
            from forecast_research.final_calibration import fit
            fit(ROOT)
        if a.action in {'validate','validate-holdout'}:
            from forecast_research.distribution_audit import run
            run(ROOT,2025 if a.action=='validate-holdout' else a.season)
        if a.action=='season':
            from forecast_research.season import run
            run(ROOT,a.season)
            from forecast_research.season_evaluation import grade
            grade(ROOT)
        if a.action=='scenario':
            if not a.player_id:raise ValueError('Choose a player for the absence scenario')
            from forecast_research.scenarios import absence
            absence(ROOT,a.player_id)
        if a.action in {'forecast','refresh'}:
            from forecast_research.views import build
            build(ROOT)
            pipeline.forecast(ROOT,a.season)
            from forecast_research.journal import freeze_boards
            freeze_boards(ROOT)
        if a.action in {'grade','refresh'}:
            pipeline.grade(ROOT)
            from forecast_research.season_evaluation import grade
            grade(ROOT)
        if a.action in {'forecast','grade','refresh'}:
            from forecast_research.shadow_work import refresh_shadow
            from forecast_research.resources import memory_failure
            result=refresh_shadow(ROOT)
            if result.get('status')=='DEFERRED_RESOURCE' or memory_failure(result):
                raise ResourceDeferred('Shadow work refused: '+str(result))
            if result['status']=='FAILED':raise RuntimeError('Shadow work failed: '+str(result.get('error')))
if __name__=='__main__':
    from forecast_v2.evidence import RefreshBusy
    from forecast_research.resources import ResourceDeferred
    try:main()
    except RefreshBusy:
        print('Another Lane 06 update is already running. Showing saved data; no duplicate update was started.',flush=True)
        raise SystemExit(75)
    except ResourceDeferred as exc:
        print('Resource admission deferred: '+str(exc),flush=True)
        raise SystemExit(75)
