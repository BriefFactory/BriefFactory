"""Read-only live observations. Never writes settlements, forecasts, or pick records."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import json
import math
import os
import uuid
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
import pandas as pd
from forecast_v2.evidence import digest, now, write_json

BASE='https://site.api.espn.com/apis/site/v2/sports/football/nfl/'
FIELDS={
    'passing':{'passing_yards':'passingYards','passing_tds':'passingTouchdowns','interceptions':'interceptions'},
    'rushing':{'rushing_yards':'rushingYards','rushing_attempts':'rushingAttempts','rushing_tds':'rushingTouchdowns','longest_rush':'longRushing'},
    'receiving':{'receiving_yards':'receivingYards','receptions':'receptions','receiving_tds':'receivingTouchdowns','targets':'receivingTargets','longest_reception':'longReception'},
    'kickReturns':{'kick_return_tds':'kickReturnTouchdowns'},'puntReturns':{'punt_return_tds':'puntReturnTouchdowns'},
}


def team(value):return {'LA':'LAR','JAC':'JAX','WSH':'WAS'}.get(str(value).upper(),str(value).upper())


def number(value):
    try:
        value=float(value)
        return value if math.isfinite(value) else None
    except (TypeError,ValueError):return None


def tickets(root):
    from .practice import read_picks
    from .screenshot_picks import read_picks as screenshots
    rows=read_picks(root)+screenshots(root)
    for p in (root/'data/game-research/picks').glob('*.json'):
        if not p.with_suffix('.sha256').exists() or p.with_suffix('.sha256').read_text()!=digest(p):raise ValueError('Game pick evidence changed')
        r=json.loads(p.read_text())
        if any(r.get(k) is not False for k in ['actual_fill','promotion_eligible','live_orders_armed']):raise ValueError('Invalid pick authority')
        rows.append(r)
    superseded={r.get('supersedes_id') for r in rows}
    return [r for r in rows if r['practice_id'] not in superseded]


def event_for(pick,events):
    f=pick.get('forecast',pick)
    pair={team(f.get('team',f.get('home_team'))),team(f.get('opponent',f.get('away_team')))}
    day=pd.Timestamp(pick['kickoff_utc']).tz_convert('America/New_York').date()
    hits=[]
    for e in events:
        comps=e.get('competitions',[])
        if len(comps)!=1:continue
        actual={team(x.get('team',{}).get('abbreviation')) for x in comps[0].get('competitors',[])}
        if actual==pair and pd.Timestamp(e['date']).tz_convert('America/New_York').date()==day:hits.append(e)
    return hits[0] if len(hits)==1 else None


def box_stats(summary):
    """Exact ESPN athlete ids; missing fields remain missing, including negative yards."""
    out={}
    for block in summary.get('boxscore',{}).get('players',[]):
        club=team(block.get('team',{}).get('abbreviation'))
        for group in block.get('statistics',[]):
            category=group.get('name');mapping=FIELDS.get(category,{})
            for a in group.get('athletes',[]):
                aid=str(a.get('athlete',{}).get('id',''))
                if not aid:continue
                kv=dict(zip(group.get('keys',[]),a.get('stats',[])))
                row=out.setdefault((club,aid),{})
                for field,key in mapping.items():
                    value=number(kv.get(key))
                    if value is not None:row[field]=value
                frac=str(kv.get('completions/passingAttempts','')).split('/')
                if category=='passing' and len(frac)==2:
                    for field,value in zip(('completions','attempts'),frac):
                        if number(value) is not None:row[field]=number(value)
    return out


def live_value(pick,summary,identities):
    if pick.get('period','game')!='game':return None,'Live period-specific stats are not available'
    if pick.get('category') in {'winner','spread','total','team_total'}:
        f=pick.get('forecast',pick);comp=summary.get('header',{}).get('competitions',[{}])[0]
        scores={team(c.get('team',{}).get('abbreviation')):number(c.get('score')) for c in comp.get('competitors',[])}
        home=scores.get(team(f['home_team']));away=scores.get(team(f['away_team']))
        if home is None or away is None:return None,'Score not reported'
        category=pick['category'];side=pick['team_side']
        return (home+away if category=='total' else home if category=='team_total' and side=='home' else away if category=='team_total' else (home-away)*(1 if side=='home' else -1)),''
    aid=identities.get(pick.get('player_id'))
    if not aid:return None,'Player identity needs verification'
    stats=box_stats(summary).get((team(pick['team']),aid))
    if not stats:return None,'Player stats not reported yet; absence is not zero'
    family=pick['prop_family']
    if family=='anytime_td':
        td=[stats[k] for k in ('rushing_tds','receiving_tds','kick_return_tds','punt_return_tds') if k in stats]
        return (float(any(v>0 for v in td)),'Reported rushing, receiving and return TDs; provisional') if td else (None,'Touchdown stats not reported')
    if family=='scrimmage_yards':
        if all(k in stats for k in ('rushing_yards','receiving_yards')):return stats['rushing_yards']+stats['receiving_yards'],''
        return None,'Both rushing and receiving stats are required'
    return stats.get(family),'' if family in stats else 'Statistic not reported or unsupported by live feed'


def progress(pick,value,state):
    if state=='pre':return 'Not started'
    if value is None:return 'Not reported'
    if pick.get('category') in {'winner','spread','total','team_total'} and value==float(pick['line']):return 'At line — tie/push rule applies'
    yes=value>=float(pick['line']) if pick.get('comparator','at_least')=='at_least' else value>float(pick['line'])
    meets=yes if pick['side']=='yes' else not yes
    if state=='post':return 'Final feed: meets pick' if meets else 'Final feed: does not meet pick'
    if meets:return 'At target — provisional' if pick['side']=='yes' else 'Under line — game ongoing'
    if pick['prop_family']=='anytime_td' and pick['side']=='yes':return 'Waiting for TD'
    return 'Needs more' if pick['side']=='yes' else 'Over line — game ongoing'


def observe(pick,event,summary,identities,observed):
    comp=(summary.get('header',{}).get('competitions') or event.get('competitions') or [{}])[0]
    status=comp.get('status',{});state=status.get('type',{}).get('state','unknown')
    if state=='post' and status.get('type',{}).get('completed') is not True:state='unknown'
    value,note=live_value(pick,summary,identities) if state in {'in','post'} else (None,'Waiting for kickoff')
    scores=' · '.join(f"{c.get('team',{}).get('abbreviation','')} {c.get('score','—')}" for c in comp.get('competitors',[]))
    return dict(value=value,progress=progress(pick,value,state),state=state,
        clock=status.get('type',{}).get('shortDetail') or status.get('displayClock',''),score=scores,note=note,
        observed_at_utc=observed,event_id=str(event['id']),source='ESPN live box score',settlement=False)


def load(root):
    pointer=root/'data/live-pick-tracking/latest.json'
    if not pointer.exists():return None
    ref=json.loads(pointer.read_text());folder=(root/ref['folder']).resolve()
    if not folder.is_relative_to((root/'data/live-pick-tracking').resolve()):raise ValueError('Invalid live snapshot path')
    meta=json.loads((folder/'manifest.json').read_text())
    if meta.get('live_orders_armed') is not False or meta.get('complete') is not True:raise ValueError('Invalid live snapshot')
    for name,sha in meta['files'].items():
        if Path(name).name!=name or digest(folder/name)!=sha:raise ValueError('Live snapshot checksum mismatch')
    return json.loads((folder/'snapshot.json').read_text())


@contextmanager
def lock(root):
    import msvcrt
    path=root/'data/live-pick-tracking/refresh.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if path.stat().st_size==0:f.write(b'0');f.flush()
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise RuntimeError('Another live tracker is refreshing') from None
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def refresh(root,fetch=None):
    root=Path(root).resolve()
    with lock(root):return _refresh(root,fetch)


def _refresh(root,fetch=None):
    stamp=pd.Timestamp.now(tz='UTC');day=str(stamp.tz_convert('America/New_York').date())
    rows=[r for r in tickets(root) if str(pd.Timestamp(r['kickoff_utc']).tz_convert('America/New_York').date())==day]
    folder=root/'data/live-pick-tracking'/(''+stamp.strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]);folder.mkdir(parents=True)
    def request(url,name):
        if fetch:payload=fetch(url)
        else:
            req=urllib.request.Request(url,headers={'Accept':'application/json'})
            with urllib.request.urlopen(req,timeout=8) as r:payload=json.load(r)
        write_json(folder/name,payload)
        return payload,now()
    previous=load(root);old={r['practice_id']:r for r in (previous or {}).get('tickets',[]) if previous.get('day')==day}
    errors=[];events=[]
    if rows:
        try:events=request(BASE+'scoreboard?dates='+day.replace('-','')+'&limit=100','scoreboard.json')[0].get('events',[])
        except Exception as exc:errors.append('Scoreboard unavailable: '+type(exc).__name__)
    identity=pd.read_parquet(root/'data/canonical/player-identity.parquet') if rows else pd.DataFrame()
    ids={}
    if not identity.empty:
        for pid,group in identity.groupby('player_id'):
            values=set(str(v) for v in group.espn_id.dropna() if str(v).strip())
            if len(values)==1:ids[pid]=values.pop()
    picks=[p for r in rows for p in r.get('legs',[r])]
    matched={}
    for p in picks:
        event=event_for(p,events)
        if event and str(event.get('id','')).isdigit():matched[str(event['id'])]=event
    summaries={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(request,BASE+'summary?event='+eid,'game-'+eid+'.json'):eid for eid in matched}
        for job in as_completed(tasks):
            eid=tasks[job]
            try:
                payload,observed=job.result()
                if str(payload.get('header',{}).get('id'))!=eid:raise ValueError('Summary event identity mismatch')
                summaries[eid]=(payload,observed)
            except Exception as exc:errors.append('Game '+eid+' unavailable: '+type(exc).__name__)
    result=[]
    for r in rows:
        observations=[];prior=old.get(r['practice_id'],{}).get('observations',[])
        for i,p in enumerate(r.get('legs',[r])):
            e=event_for(p,events)
            if e and str(e['id']) in summaries:
                payload,observed=summaries[str(e['id'])];obs=observe(p,e,payload,ids,observed)
            elif i<len(prior):obs=dict(prior[i],refresh_error='Feed unavailable; last observation retained')
            else:obs=dict(value=None,progress='Feed unavailable',clock='',score='',state='unknown',observed_at_utc=None,note='No unambiguous current-game observation',settlement=False)
            observations.append(dict(obs,pick=p))
        result.append(dict(r,observations=observations))
    snapshot=dict(day=day,updated_at_utc=now(),tickets=result,errors=errors,live_orders_armed=False,promotion_eligible=False)
    write_json(folder/'snapshot.json',snapshot)
    write_json(folder/'manifest.json',dict(complete=True,live_orders_armed=False,promotion_eligible=False,files={p.name:digest(p) for p in folder.iterdir() if p.is_file()}))
    write_json(root/'data/live-pick-tracking/latest.json',dict(folder=str(folder.relative_to(root))))
    return snapshot


if __name__=='__main__':
    from gui_desktop.paths import LANE_ROOT
    value=refresh(LANE_ROOT)
    print(json.dumps(dict(tickets=len(value['tickets']),errors=value['errors'],updated_at_utc=value['updated_at_utc'])))
