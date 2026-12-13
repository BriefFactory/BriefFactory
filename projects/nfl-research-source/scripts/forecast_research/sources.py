"""Free, immutable source captures with explicit publication and coverage evidence."""
import hashlib
import io
import json
import time
import uuid
import urllib.request
import urllib.error
from pathlib import Path
import pandas as pd
from forecast_v2.evidence import now, digest, write_json

BASE='https://github.com/nflverse/nflverse-data/releases/download'
ASSETS={
 'schedule':('schedules/games.csv','csv'),
 'pbp':('pbp/play_by_play_{season}.parquet','parquet'),
 'stats':('stats_player/stats_player_week_{season}.parquet','parquet'),
 'snaps':('snap_counts/snap_counts_{season}.parquet','parquet'),
 'roster':('weekly_rosters/roster_weekly_{season}.parquet','parquet'),
 'depth':('depth_charts/depth_charts_{season}.parquet','parquet'),
 'injuries':('injuries/injuries_{season}.parquet','parquet'),
 'ftn':('ftn_charting/ftn_charting_{season}.parquet','parquet'),
 'ngs_pass':('nextgen_stats/ngs_passing.parquet','parquet'),
 'ngs_rush':('nextgen_stats/ngs_rushing.parquet','parquet'),
 'ngs_rec':('nextgen_stats/ngs_receiving.parquet','parquet'),
 'pfr_pass':('pfr_advstats/advstats_week_pass_{season}.parquet','parquet'),
 'pfr_rush':('pfr_advstats/advstats_week_rush_{season}.parquet','parquet'),
 'pfr_rec':('pfr_advstats/advstats_week_rec_{season}.parquet','parquet'),
}
KEYS={'pbp':['game_id','play_id'],'ftn':['nflverse_game_id','nflverse_play_id'],
      'stats':['player_id','game_id'],'snaps':['game_id','pfr_player_id'],
      'pfr_pass':['game_id','pfr_player_id'],'pfr_rush':['game_id','pfr_player_id'],
      'pfr_rec':['game_id','pfr_player_id']}

def asset_path(root, rec):
    path=(Path(root)/rec['path']).resolve()
    if not path.is_relative_to((Path(root)/'data').resolve()) or digest(path)!=rec['sha256']:
        raise ValueError('Source hash/path mismatch')
    return path

def read_asset(root, rec, columns=None):
    path=asset_path(root,rec)
    from .resources import ACTIVE,checkpoint,asset_estimate
    if ACTIVE is not None:checkpoint(asset_estimate(path,rec['format'],columns))
    return pd.read_csv(path,low_memory=False,usecols=columns) if rec['format']=='csv' else pd.read_parquet(path,columns=columns)

def validate(frame, name, season, expected):
    if 'season' in frame: frame=frame.loc[frame.season.eq(season)]
    if name.startswith('ngs_') and 'week' in frame: frame=frame.loc[frame.week.gt(0)]
    key=KEYS.get(name,[])
    # Older stats schemas use player/week identities instead of game_id.
    if name=='stats' and 'game_id' not in frame: key=['player_id','season','week','team']
    absent=[k for k in key if k not in frame]
    errors=[]
    if absent: errors.append('MISSING_ID_COLUMNS:'+','.join(absent))
    elif key:
        # Unidentified rows are quarantined by consumers; retain the usable population.
        if frame.duplicated(key).any(): errors.append('DUPLICATE_IDENTITIES')
    game_col='nflverse_game_id' if name=='ftn' else 'game_id'
    games=set(frame[game_col].dropna()) if game_col in frame else set()
    missing=sorted(expected-games) if game_col in frame else []
    incomplete=[]
    if name=='pbp':
        ended=set(frame.loc[frame.get('desc',pd.Series('',index=frame.index)).fillna('').str.strip().str.fullmatch(r'END (?:OF )?GAME',case=False),'game_id'])
        incomplete=sorted((expected & games)-ended)
    if frame.empty: errors.append('EMPTY_SEASON')
    quarantined=int(frame[key].isna().any(axis=1).sum()) if key and not absent else 0
    return dict(status='invalid' if errors else 'partial' if missing or quarantined or incomplete else 'current',
                quarantined_identity_rows=quarantined,
                rows=len(frame),games=len(games),missing_games=missing,incomplete_games=incomplete,errors=errors,
                columns=list(frame),qualified_population=name.startswith('ngs_'),
                weeks=sorted(int(x) for x in frame.week.dropna().unique()) if 'week' in frame else [])

def capture(root, season, names=None, opener=urllib.request.urlopen):
    root=Path(root); pointer=root/'data/football-research/sources'/f'latest-{season}.json'
    previous=json.loads(pointer.read_text()) if pointer.exists() else {'assets':{}}
    folder=root/'data/football-research/sources'/(now().replace(':','').replace('+','_')+'-'+uuid.uuid4().hex[:6])
    folder.mkdir(parents=True)
    assets=dict(previous.get('assets',{})); expected=set(previous.get('expected_completed_games',[]))
    for name in names or ASSETS:
        asset,fmt=ASSETS[name]; url=BASE+'/'+asset.format(season=season)
        old=previous['assets'].get(name,{})
        headers={}
        if old.get('etag'): headers['If-None-Match']=old['etag']
        elif old.get('http_last_modified'): headers['If-Modified-Since']=old['http_last_modified']
        rec=dict(source=name,url=url,season=season,checked_at_utc=now(),format=fmt,
                 parser_version='football-sources-v1',status='unavailable',
                 attribution='FTN Data via nflverse' if name=='ftn' else 'nflverse and upstream provider',
                 license='CC-BY-SA-4.0' if name=='ftn' else 'See source-specific upstream terms')
        for attempt in range(3):
            try:
                with opener(urllib.request.Request(url,headers=headers),timeout=60) as response:
                    payload=response.read(); rec.update(http_last_modified=response.headers.get('Last-Modified'),etag=response.headers.get('ETag'))
                path=folder/(name+'.'+fmt); path.write_bytes(payload)
                rec.update(path=str(path.relative_to(root)),sha256=digest(path),bytes=len(payload),observed_at_utc=now())
                del payload
                break
            except urllib.error.HTTPError as exc:
                if exc.code==304 and old.get('path'):
                    rec.update({k:v for k,v in old.items() if k not in {'checked_at_utc','status','errors'}})
                    rec.update(checked_at_utc=now(),unchanged=True); break
                rec.update(error_type='HTTP_'+str(exc.code))
                if exc.code not in {429,500,502,503,504}: break
                delay=min(30,float(exc.headers.get('Retry-After','5')) if str(exc.headers.get('Retry-After','5')).isdigit() else 5)
            except (OSError,TimeoutError) as exc:
                rec['error_type']=type(exc).__name__; delay=2**attempt
            if attempt<2: time.sleep(delay)
        if rec.get('path'):
            frame=None
            try:
                frame=read_asset(root,rec)
                if name=='schedule':
                    expected=set(frame.loc[frame.season.eq(season)&frame.home_score.notna()&frame.away_score.notna(),'game_id'])
                rec.update(validate(frame,name,season,expected))
                if name=='injuries':
                    rec['teams_by_week']={str(w):sorted(g.team.dropna().unique()) for w,g in frame.loc[frame.season.eq(season)].groupby('week')}
                rec['published_at_utc']=pd.to_datetime(rec.get('http_last_modified'),utc=True,errors='coerce').isoformat() if rec.get('http_last_modified') else None
            except (ValueError,KeyError,OSError) as exc:
                rec.update(status='invalid',error_type=type(exc).__name__)
            finally:frame=None
        assets[name]=rec
        print(f'{season} {name}: {rec["status"]}',flush=True)
    manifest=dict(season=season,created_at_utc=now(),assets=assets,expected_completed_games=sorted(expected),live_orders_armed=False)
    write_json(folder/'manifest.json',manifest)
    write_json(pointer,manifest)
    return manifest

def load(root, season, names=None):
    path=Path(root)/'data/football-research/sources'/f'latest-{season}.json'
    if not path.exists(): return {},{}
    manifest=json.loads(path.read_text())
    selected=None if names is None else set(names)
    if selected is not None and not selected.issubset(ASSETS):raise ValueError('Unknown source selection')
    frames={}
    for name,r in manifest['assets'].items():
        if r['status'] not in {'current','partial','delayed'}:continue
        if selected==set():asset_path(root,r)  # Verify metadata-only health without decoding frames.
        elif selected is None or name in selected:frames[name]=read_asset(root,r)
    return frames,manifest


# Canonical scorer-rate formula; projection lives outside registered simulation.
def scorer_rates(root,context_folder):
    from .catalog import INTERNAL_PERIODS
    health=json.loads((context_folder/'source-health.json').read_text());totals={p:0 for p in INTERNAL_PERIODS};games=0;inventory={}
    for year in ['2022','2023','2024']:
        assets=health[year]['assets'];pbp=read_asset(root,assets['pbp'],columns=['game_id','touchdown','play_type','td_player_id','qtr']);stats=read_asset(root,assets['stats'],columns=['position','player_id'])
        inventory.update({assets[k]['path']:assets[k]['sha256'] for k in ['pbp','stats']})
        ids=set(stats.loc[stats.position.isin({'QB','RB','HB','FB','WR','TE'}),'player_id'].dropna())
        games+=pbp.game_id.nunique()*2
        td=pbp.loc[pbp.touchdown.eq(1)&~pbp.play_type.eq('no_play')&~pbp.td_player_id.isin(ids)]
        for p,quarters in INTERNAL_PERIODS.items():totals[p]+=int(td.qtr.isin(quarters).sum())
        del pbp,stats,td
    return {p:v/max(games,1) for p,v in totals.items()},inventory
