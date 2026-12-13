"""Venue settlement evidence and shared tomorrow-readiness report."""
import json
import urllib.request
import pandas as pd
from forecast_v2.evidence import now,write_json,digest
from . import store,journal
from .contract_payoffs import settlement_value


def capture_settlements(root):
    tickets=journal.results(root);pending={r['quote']['ticker'] for r in tickets if r.get('quote') and r['result']['status']=='PENDING' and pd.Timestamp(r['kickoff_utc'])+pd.Timedelta(hours=4)<pd.Timestamp(now())}
    old,_=store.read(root,'settlements');existing=json.loads((old/'contracts.json').read_text()) if old else {}
    for path in (root/'data/game-research/suggestions').glob('*/boards.json'):
        metadata=json.loads((path.parent/'manifest.json').read_text())
        if metadata['files'].get('boards.json')!=digest(path):raise ValueError('Game suggestion archive changed')
        for board in json.loads(path.read_text()):
            for r in board['selected']:
                if r['venue']=='kalshi' and pd.Timestamp(r['kickoff_utc'])+pd.Timedelta(hours=4)<pd.Timestamp(now()) and settlement_value(existing.get(r['ticker'])) is None:pending.add(r['ticker'])
    if not pending:return
    old,_=store.read(root,'settlements');records=json.loads((old/'contracts.json').read_text()) if old else {};path=store.folder(root,'settlements');failures={}
    for ticker in sorted(pending)[:100]:
        try:
            with urllib.request.urlopen('https://external-api.kalshi.com/trade-api/v2/markets/'+ticker,timeout=20) as response:raw=response.read()
            p=path/(ticker+'.json');p.write_bytes(raw);m=json.loads(raw)['market']
            if m['ticker']!=ticker:raise ValueError('Settlement identity mismatch')
            records[ticker]=dict(status=m['status'],result=m.get('result'),settlement_value_dollars=m.get('settlement_value_dollars'),is_provisional=m.get('is_provisional'),observed_at_utc=now(),raw_sha256=digest(p))
        except Exception as exc:failures[ticker]=type(exc).__name__
    write_json(path/'contracts.json',records);store.publish(root,path,failures=failures)


def readiness(root):
    from forecast_research.pipeline import read as player_read
    from gui_desktop.presentation import starter_rows
    stamp=pd.Timestamp(now());tomorrow=str((stamp.tz_convert('America/New_York')+pd.Timedelta(days=1)).date())
    result=dict(created_at_utc=stamp.isoformat(),date=tomorrow,live_orders_armed=False,model_approved=False)
    gf,gm=store.read(root,'forecasts')
    if gf:
        f=pd.read_parquet(gf/'forecasts.parquet');f=f.loc[pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).eq(tomorrow)]
        result['games']=dict(games=int(f.game_id.nunique()),forecasts=len(f),current_rows=int(f.input_health_valid.sum()),health=gm['health'],models=sorted(f.model.unique()),periods=sorted(f.period.unique()))
    else:result['games']=dict(status='FORECAST_UNAVAILABLE')
    pf,pm=player_read(root,'forecasts')
    if pf:
        f=pd.read_parquet(pf/'forecasts.parquet');f=f.loc[pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert('America/New_York').dt.date.astype(str).eq(tomorrow)]
        starters=starter_rows(f,stamp)
        result['players']=dict(games=int(f.game_id.nunique()),players=int(f.player_id.nunique()),listed_starters=int(starters.player_id.nunique()),forecasts=len(f),current_rows=int(f.input_health_valid.sum()),input_health=pm.get('input_health'),
            categories=sorted(f.prop_family.unique()),suggestion_validation=pm.get('suggestion_validation',{}),
            game_status_unconfirmed=int(f.loc[~f.game_active.eq(True),'player_id'].nunique()) if 'game_active' in f else None)
    else:result['players']=dict(status='FORECAST_UNAVAILABLE')
    try:result['game_suggestions']=len(journal.suggestions(root,tomorrow))
    except Exception as exc:result['game_suggestion_error']=type(exc).__name__
    from .markets import quotes
    q,qm=quotes(root);result['game_market_coverage']=qm.get('coverage',{});result['game_quotes']=len(q)
    result['plain_english']='Research projections are separate from current priced suggestions. Confirm tomorrow\'s starters/inactives and refresh prices before saving a priced simulation. No model is promoted.'
    path=store.folder(root,'readiness');write_json(path/'readiness.json',result);store.publish(root,path)
    return result


def tick(root,season):
    """Called inside the existing football refresh lock. No second scheduler or training."""
    from . import features,models,markets
    from forecast_research.scheduler import due_jobs,recover_started
    base=root/'data/game-research/operations';base.mkdir(parents=True,exist_ok=True)
    p=base/'jobs.json';state=json.loads(p.read_text()) if p.exists() else dict(receipts={})
    recover_started(state['receipts'],pd.Timestamp(now()))
    if store.read(root,'models')[0] is None:
        return dict(status='NOT_INITIALIZED',live_orders_armed=False)
    try:
        cf,cm=store.read(root,'context')
        shared=json.loads((root/'data/football-research/sources'/f'latest-{season}.json').read_text())
        changed=cf is None or any(cm.get('source_inventory',{}).get(shared['assets'][k]['path'])!=shared['assets'][k]['sha256'] for k in ['pbp','schedule','depth'] if shared['assets'].get(k,{}).get('path'))
        if changed:cf=features.build(root,season)
        games=pd.read_parquet(cf/'schedule.parquet');stamp=pd.Timestamp(now())
        upcoming=games.loc[games.season.eq(season)&games.kickoff_utc.gt(stamp)]
        jobs=due_jobs(upcoming,stamp,state['receipts']);due=[j for j in jobs if j['kind']=='forecast']
        for j in jobs:
            if j['kind']=='missed':state['receipts'][j['key']]=dict(status='MISSED',observed_at_utc=now(),deadline=j['deadline'])
        ff,fm=store.read(root,'forecasts')
        stale=ff is None or stamp-pd.Timestamp(fm['as_of_utc'])>=pd.Timedelta(hours=6)
        if due or stale or changed:
            for j in due:state['receipts'][j['key']]=dict(status='STARTED',started_at_utc=now(),deadline=j['deadline'])
            write_json(p,state);ff=models.forecast(root,season);completed=pd.Timestamp(now())
            for j in due:state['receipts'][j['key']]=dict(status='COMPLETE' if completed<=pd.Timestamp(j['deadline']) else 'LATE',completed_at_utc=completed.isoformat(),deadline=j['deadline'],run=ff.name)
            from . import bridge
            from .season import build as season_build
            bridge.forecast(root);season_build(root)
        if due or upcoming.kickoff_utc.le(stamp+pd.Timedelta(hours=2)).any():markets.capture(root)
        last_settlement=pd.to_datetime(state.get('last_settlement_check'),utc=True,errors='coerce')
        if pd.isna(last_settlement) or stamp-last_settlement>=pd.Timedelta(minutes=30):
            capture_settlements(root);state['last_settlement_check']=stamp.isoformat()
            from .policy_evaluation import grade as grade_policy
            grade_policy(root)
        if changed or state.get('last_grade_context')!=str(cf):
            from .bridge import grade as grade_bridge
            capture_settlements(root);journal.grade_forecasts(root);grade_bridge(root);state['last_grade_context']=str(cf)
        if due or changed or stale:readiness(root)
        state.update(status='OK',last_tick_utc=now(),live_orders_armed=False)
    except Exception as exc:state.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),last_tick_utc=now(),live_orders_armed=False)
    write_json(p,state);write_json(base/(pd.Timestamp.now(tz='UTC').strftime('%Y%m%dT%H%M%S%fZ')+'.json'),state)
    return state
