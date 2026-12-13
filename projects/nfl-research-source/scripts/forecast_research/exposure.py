"""Reconciled roster outcomes and observed exposure; never inferred injury diagnoses."""
import numpy as np
import pandas as pd
from .catalog import PROPS,INTERNAL_PERIODS
from .outcomes import numeric


def augment(wide,assets):
    roster=assets.get('roster',pd.DataFrame()).rename(columns={'gsis_id':'player_id','full_name':'display_name'})
    snaps=assets.get('snaps',pd.DataFrame()).copy()
    needed={'player_id','pfr_id','season','week','team','position'}
    if wide.empty or not needed.issubset(roster) or snaps.empty:return wide
    cross=roster[['player_id','pfr_id']].dropna().drop_duplicates().drop_duplicates('pfr_id',keep=False)
    snap=snaps.merge(cross,left_on='pfr_player_id',right_on='pfr_id',validate='many_to_one')
    snap['total_snaps']=sum(numeric(snap,c) for c in ['offense_snaps','defense_snaps','st_snaps'])
    snap=snap[['game_id','player_id','offense_snaps','offense_pct','total_snaps']].drop_duplicates(['game_id','player_id'],keep=False)
    full=wide.loc[wide.period.eq('game')]
    # Only complete play evidence and sufficiently populated team snap reports can
    # establish an absent roster player's zero. Other records remain unresolved.
    pbp=assets['pbp'];ended=set(pbp.loc[pbp['desc'].fillna('').str.strip().str.fullmatch(r'END (?:OF )?GAME',case=False),'game_id'])
    counts=snaps.loc[numeric(snaps,'offense_snaps').gt(0)].groupby(['game_id','team']).pfr_player_id.nunique()
    covered={g for g,v in counts.groupby(level=0) if len(v)==2 and v.min()>=11}&ended
    games=full[['game_id','season','week','kickoff_utc','home_team','away_team','gameday','gametime']].drop_duplicates()
    teams=pd.concat([games.assign(team=games.home_team),games.assign(team=games.away_team)])
    r=roster.loc[roster.position.isin(['QB','RB','HB','FB','WR','TE'])].dropna(subset=['player_id'])
    if 'game_type' in r:r=r.loc[r.game_type.eq('REG')]
    r=r.drop_duplicates(['season','week','team','player_id'],keep=False)
    pool=r[['season','week','team','player_id','position','display_name']].merge(teams,on=['season','week','team'],validate='many_to_one')
    existing=set(zip(full.game_id,full.player_id))
    missing=pool.loc[[k not in existing and k[0] in covered for k in zip(pool.game_id,pool.player_id)]].copy()
    missing=missing.merge(snap,on=['game_id','player_id'],how='left',validate='one_to_one')
    # A verified snap participant missing weekly offensive statistics may have zero
    # opportunities. Require no identifiable offensive contribution in the PBP.
    contributors=set()
    for c in ['passer_player_id','receiver_player_id','rusher_player_id','td_player_id','fumbled_1_player_id']:
        if c in pbp:contributors.update(zip(pbp.loc[pbp[c].notna(),'game_id'],pbp.loc[pbp[c].notna(),c]))
    missing=missing.loc[[k not in contributors for k in zip(missing.game_id,missing.player_id)]]
    additions=[]
    for period in INTERNAL_PERIODS:
        d=missing.copy();d['period']=period
        for s in list(PROPS)+['two_points']:d[s]=0.
        d['participation_flag']=np.where(d.total_snaps.fillna(0).gt(0),'PLAYED','DNP') if period=='game' else 'UNKNOWN'
        d['period_participation_flag']=d.participation_flag
        d['full_game_participation']=np.where(d.total_snaps.fillna(0).gt(0),'PLAYED','DNP')
        d['event_final']=True;d['source_reconciled']=True;d['stat_observed']=True
        for c in ['source_sha256','source_available_at_utc']:
            d[c]=d.game_id.map(full.drop_duplicates('game_id').set_index('game_id')[c])
        d['home']=d.team.eq(d.home_team).astype(int);d['opponent']=np.where(d.home.eq(1),d.away_team,d.home_team)
        additions.append(d)
    w=wide.drop(columns=['offense_pct','offense_snaps','total_snaps'],errors='ignore').merge(snap,on=['game_id','player_id'],how='left',validate='many_to_one')
    w['period_participation_flag']=w.participation_flag
    w['full_game_participation']=w.game_id.astype(str)+'|'+w.player_id.astype(str)
    played=dict(zip(full.game_id.astype(str)+'|'+full.player_id.astype(str),full.participation_flag))
    w['full_game_participation']=w.full_game_participation.map(played)
    w['stat_observed']=w.source_reconciled
    return pd.concat([w,*additions],ignore_index=True)


def attach_team_totals(wide,pbp):
    p=pbp.loc[~pbp.play_type.eq('no_play')&~numeric(pbp,'two_point_attempt').eq(1)].copy()
    p['attempts']=numeric(p,'pass_attempt')-numeric(p,'sack')
    p['rushing_attempts']=numeric(p,'rush_attempt')
    p['targets']=(numeric(p,'pass_attempt').eq(1)&~numeric(p,'sack').eq(1)&p.receiver_player_id.notna()).astype(int)
    p['redzone_carries']=numeric(p,'rush_attempt')*numeric(p,'yardline_100').le(20)
    p['redzone_targets']=p.targets*numeric(p,'yardline_100').le(20)
    parts=[]
    cols=['attempts','rushing_attempts','targets','redzone_carries','redzone_targets']
    for period,quarters in INTERNAL_PERIODS.items():
        t=p.loc[numeric(p,'qtr').isin(quarters)].groupby(['game_id','posteam'])[cols].sum().reset_index().rename(columns={'posteam':'team',**{c:'team_actual_'+c for c in cols}})
        t['period']=period;parts.append(t)
    return wide.merge(pd.concat(parts),on=['game_id','team','period'],how='left',validate='many_to_one')
