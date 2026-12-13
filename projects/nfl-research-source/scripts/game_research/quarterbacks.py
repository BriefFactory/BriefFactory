"""Role-evidenced QB features using only appearances before each event cutoff."""
import numpy as np
import pandas as pd


def attach(root,frame):
    from forecast_research.pipeline import read,future_roster
    from forecast_research.workload import panel
    from .features import team
    cp,_=read(root,'context')
    if cp is None:raise ValueError('Player context required for quarterback evidence')
    h=pd.read_parquet(cp/'player-periods.parquet');h=h.loc[h.period.eq('game')&h.position.eq('QB')&h.source_reconciled&h.attempts.gt(0)].copy()
    h['team']=h.team.map(team)
    roles=panel(root,cp);roles=roles.loc[roles.position.eq('QB')&roles.starter_role.eq(1)]
    role_map={}
    for (gid,t),g in roles.groupby(['game_id','team']):
        if len(g)==1:role_map[gid,team(t)]=g.player_id.iloc[0]
    future,_=future_roster(root,int(frame.season.max()),pd.Timestamp.now(tz='UTC').isoformat())
    if len(future):
        future=future.loc[future.period.eq('game')&future.position.eq('QB')&future.role_status.isin(['LISTED_STARTER','CONFIRMED_STARTER'])&~future.status.eq('INACTIVE')]
        for (gid,t),g in future.groupby(['game_id','team']):
            if len(g)==1:role_map[gid,team(t)]=g.player_id.iloc[0]
    rows=[]
    for r in frame.to_dict('records'):
        for side in ['home','away']:
            pid=role_map.get((r['game_id'],r[side+'_team']))
            past=h.loc[h.kickoff_utc.lt(r['kickoff_utc'])]
            personal=past.loc[past.player_id.eq(pid)].tail(8)
            team_past=past.loc[past.team.eq(r[side+'_team'])].tail(8)
            def quality(g):
                attempts=float(g.attempts.sum());return (float((g.passing_yards+20*g.passing_tds-45*g.interceptions+g.rushing_yards).sum())+250)/(attempts+50)
            r[side+'_qb_quality']=quality(personal);r[side+'_qb_change']=quality(personal)-quality(team_past)
            r[side+'_qb_known']=float(pid is not None);r[side+'_qb_games']=len(personal)
        rows.append(r)
    return pd.DataFrame(rows)
