"""Chronological football-only features. Market columns never enter the model matrix."""
from collections import defaultdict
import json
import numpy as np
import pandas as pd
from forecast_research import sources
from forecast_v2.evidence import digest, now, write_json
from . import store

BASE_FEATURES = ['elo_diff', 'neutral', 'rest_home', 'rest_away', 'indoor', 'week1']
TEAM_FEATURES = ['pf', 'pa', 'off_epa', 'def_epa', 'plays', 'pass_rate', 'success', 'explosive', 'tempo', 'adjusted_epa']
FEATURES = BASE_FEATURES + [side+'_'+stat for side in ('home','away') for stat in TEAM_FEATURES] + ['thursday','division']
FEATURES += [side+'_'+stat for side in ('home','away') for stat in ['qb_quality','qb_change','qb_known','qb_games']]
DEFAULTS = dict(pf=22., pa=22., off_epa=0., def_epa=0., plays=63., pass_rate=.57, success=.43, explosive=.1, tempo=29., adjusted_epa=0.)


def team(value):
    text = str(value).upper()
    return {'LA':'LAR','STL':'LAR','OAK':'LV','SD':'LAC','JAC':'JAX','WSH':'WAS'}.get(text,text)


def schedule_frame(raw):
    s = raw.loc[raw.game_type.eq('REG')].copy()
    s['kickoff_utc'] = pd.to_datetime(s.gameday.astype(str)+' '+s.gametime.fillna('13:00').astype(str), errors='coerce').dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT').dt.tz_convert('UTC')
    s = s.loc[s.kickoff_utc.notna()].copy()
    for side in ('home','away'): s[side+'_team'] = s[side+'_team'].map(team)
    return s.sort_values(['kickoff_utc','game_id']).drop_duplicates('game_id')


def aggregate(pbp):
    """Require end-of-game evidence; retain direct first-half outcomes, not 50% proxies."""
    p = pbp.copy()
    final = set(p.loc[p['desc'].fillna('').str.strip().str.fullmatch(r'END (?:OF )?GAME',case=False), 'game_id'])
    p = p.loc[p.game_id.isin(final)]
    scores = {}
    for gid,g in p.groupby('game_id'):
        g = g.sort_values('play_id')
        half = g.loc[g.qtr.le(2)]
        scores[gid] = {}
        for period, rows in [('game',g),('first_half',half),('regulation',g.loc[g.qtr.le(4)])]:
            valid = rows.dropna(subset=['total_home_score','total_away_score'])
            if len(valid): scores[gid][period] = [float(valid.iloc[-1].total_home_score),float(valid.iloc[-1].total_away_score)]
    valid = p.play_type.isin(['pass','run']) & p.epa.notna() & p.posteam.notna() & p.defteam.notna()
    plays = p.loc[valid].copy()
    plays['posteam'] = plays.posteam.map(team); plays['defteam'] = plays.defteam.map(team)
    plays['passing'] = plays.play_type.eq('pass').astype(float)
    plays['success_value'] = plays.epa.gt(0).astype(float)
    plays['explosive_value'] = pd.to_numeric(plays.yards_gained,errors='coerce').ge(20).astype(float)
    # Neutral-situation elapsed clock per consecutive offensive snap; end-quarter jumps excluded.
    plays = plays.sort_values(['game_id','play_id'])
    delta = -plays.groupby(['game_id','posteam','qtr']).game_seconds_remaining.diff()
    plays['tempo_value'] = delta.where(delta.between(5,50) & plays.score_differential.abs().le(7))
    off = plays.groupby(['game_id','posteam']).agg(off_epa=('epa','mean'), plays=('epa','size'), pass_rate=('passing','mean'), success=('success_value','mean'), explosive=('explosive_value','mean'), tempo=('tempo_value','mean')).reset_index().rename(columns={'posteam':'team'})
    defense = plays.groupby(['game_id','defteam']).epa.mean().rename('def_epa').reset_index().rename(columns={'defteam':'team'})
    return scores, off.merge(defense,on=['game_id','team'],how='left')


def chronological(s, scores, stats, asof=None):
    """Emit features before updating either team's state. No future game updates."""
    stamp = pd.Timestamp(asof or now())
    history = defaultdict(lambda:dict(DEFAULTS)); elo=defaultdict(lambda:1500.); last={}; seasons={}; rows=[]
    lookup = {(r['game_id'],r['team']):r for r in stats.to_dict('records')}
    for g in s.to_dict('records'):
        h,a=g['home_team'],g['away_team']; season=int(g['season']); kickoff=g['kickoff_utc']
        for t in (h,a):
            if t in seasons and seasons[t]!=season:
                history[t]={k: .67*history[t][k]+.33*v for k,v in DEFAULTS.items()};elo[t]=1500+.67*(elo[t]-1500)
            seasons[t]=season
        rest=lambda t: min(21.,max(1.,(kickoff-last[t]).total_seconds()/86400)) if t in last and last[t]<kickoff and int(g['week'])>1 else 7.
        base=dict(game_id=g['game_id'],season=season,week=int(g['week']),kickoff_utc=kickoff,home_team=h,away_team=a,
                  elo_diff=elo[h]-elo[a],neutral=float(g.get('location')=='Neutral'),rest_home=rest(h),rest_away=rest(a),
                  indoor=float(str(g.get('roof','')).lower() in {'dome','closed'}),week1=float(g['week']==1),
                  thursday=float(kickoff.tz_convert('America/New_York').weekday()==3),division=float(g.get('div_game',0) or 0))
        for side,t in [('home',h),('away',a)]:base.update({side+'_'+k:history[t][k] for k in TEAM_FEATURES})
        for side in ['home','away']:
            for key,value in [('qb_quality',5.),('qb_change',0.),('qb_known',0.),('qb_games',0.)]:base[side+'_'+key]=value
        outcome=scores.get(g['game_id'],{})
        reconciled=bool('game' in outcome and pd.notna(g.get('home_score')) and pd.notna(g.get('away_score')) and outcome['game']==[float(g['home_score']),float(g['away_score'])])
        available = reconciled and kickoff+pd.Timedelta(hours=8)<stamp
        base['regulation_home'],base['regulation_away']=outcome.get('regulation',[np.nan,np.nan]) if available else [np.nan,np.nan]
        for side,t in [('home',h),('away',a)]:
            actual=lookup.get((g['game_id'],t),{})
            plays=actual.get('plays',np.nan);passing=actual.get('pass_rate',np.nan)
            base[side+'_dropbacks_actual']=float(plays*passing) if available else np.nan
            base[side+'_rushes_actual']=float(plays*(1-passing)) if available else np.nan
        for period in ('game','first_half'):
            target=outcome.get(period,[np.nan,np.nan]) if available else [np.nan,np.nan]
            rows.append(dict(base,period=period,home_points=target[0],away_points=target[1],event_final=available))
        # Scheduled rest advances even when a future game has no result. Strength
        # only advances on reconciled completed outcomes.
        for t in (h,a):last[t]=kickoff
        if not available:continue
        hs,aws=outcome['game'];expected=1/(1+10**(-(elo[h]-elo[a]+(0 if base['neutral'] else 45))/400));delta=20*((1 if hs>aws else 0 if hs<aws else .5)-expected)
        elo[h]+=delta;elo[a]-=delta
        updates={}
        for t,opp,pf,pa in [(h,a,hs,aws),(a,h,aws,hs)]:
            actual=lookup.get((g['game_id'],t),{})
            values=dict(actual,pf=pf,pa=pa,adjusted_epa=float(actual.get('off_epa',0))-history[opp]['def_epa'])
            updates[t]={k:.75*history[t][k]+.25*float(values[k]) if k in values and pd.notna(values[k]) else history[t][k] for k in TEAM_FEATURES}
        for t in (h,a):history[t]=updates[t];last[t]=kickoff
    return pd.DataFrame(rows)


def build(root, season=2026):
    all_scores={}; parts=[]; inputs={}; manifests={}; schedule=None; health={}
    for year in range(2022,season+1):
        pointer=root/'data/football-research/sources'/f'latest-{year}.json'
        if not pointer.exists():raise ValueError(f'Capture shared football sources for {year} first')
        m=json.loads(pointer.read_text());manifests[str(year)]=m
        for name in ('schedule','pbp','depth'):
            rec=m['assets'][name];inputs[rec['path']]=rec['sha256']
        rec=m['assets']['pbp'];source=(root/rec['path']).resolve()
        if not source.is_relative_to((root/'data').resolve()) or digest(source)!=rec['sha256']:raise ValueError('Play-by-play source identity changed')
        cache=root/'data/game-research/aggregates'/(rec['sha256']+'-'+store.recipe(root)[:12])
        if (cache/'manifest.json').exists():
            cached=json.loads((cache/'manifest.json').read_text())
            if any(digest(cache/name)!=cached.get(name) for name in ('scores.json','stats.parquet')):raise ValueError('Cached game aggregates changed')
            scores=json.loads((cache/'scores.json').read_text());stats=pd.read_parquet(cache/'stats.parquet')
        else:
            raw=pd.read_parquet(source,columns=['game_id','play_id','desc','qtr','total_home_score','total_away_score','play_type','epa','posteam','defteam','yards_gained','game_seconds_remaining','score_differential'])
            scores,stats=aggregate(raw);cache.mkdir(parents=True,exist_ok=True)
            stats.to_parquet(cache/'stats.parquet',index=False);write_json(cache/'scores.json',scores)
            write_json(cache/'manifest.json',{name:digest(cache/name) for name in ('scores.json','stats.parquet')})
        all_scores.update(scores);parts.append(stats)
        if year==season:
            schedule=schedule_frame(sources.read_asset(root,m['assets']['schedule']))
            ended=set(scores)
            expected=set(schedule.loc[schedule.season.eq(year)&schedule.home_score.notna()&schedule.away_score.notna()&(schedule.kickoff_utc+pd.Timedelta(hours=8)<pd.Timestamp(now())),'game_id'])
            health=dict(missing_final_games=sorted(expected-ended),pbp_checked_at=m['assets']['pbp'].get('checked_at_utc'),schedule_checked_at=m['assets']['schedule'].get('checked_at_utc'),current_season_final_games=len(ended))
    s=schedule.loc[schedule.season.between(2022,season)]
    frame=chronological(s,all_scores,pd.concat(parts,ignore_index=True))
    from .quarterbacks import attach
    frame=attach(root,frame)
    path=store.folder(root,'context');frame.to_parquet(path/'features.parquet',index=False);s.to_parquet(path/'schedule.parquet',index=False)
    write_json(path/'health.json',health)
    store.publish(root,path,source_inventory=inputs,health=health,evidence_class='DEVELOPMENTAL_RECONSTRUCTION',season=season)
    return path
