"""Play-derived player outcomes. Period participation is never inferred from a full game."""
import numpy as np
import pandas as pd
from .catalog import PERIODS,INTERNAL_PERIODS,PROPS

def numeric(frame,name):
    return pd.to_numeric(frame.get(name,pd.Series(0,index=frame.index)),errors='coerce').fillna(0)

def build(pbp, stats, schedule, source_hash, observed_at):
    games=schedule.loc[schedule.home_score.notna()&schedule.away_score.notna()].copy()
    games=games.drop_duplicates('game_id')
    complete=set(games.game_id)
    plays=pbp.loc[pbp.game_id.isin(complete)].copy()
    plays=plays.loc[~plays.get('play_type',pd.Series('',index=plays.index)).eq('no_play')]
    stats=stats.copy()
    if 'player_id' not in stats: return pd.DataFrame()
    if 'game_id' not in stats:
        teams=pd.concat([games.assign(team=games.home_team),games.assign(team=games.away_team)])
        stats=stats.merge(teams[['season','week','team','game_id']],on=['season','week','team'],validate='many_to_one')
    pool=stats.loc[stats.game_id.isin(complete)].dropna(subset=['game_id','player_id']).drop_duplicates(['game_id','player_id'])
    pool=pool.rename(columns={'player_display_name':'display_name'})
    if 'position' not in pool: pool['position']='UNK'
    pool=pool.loc[pool.position.isin({'QB','RB','HB','FB','WR','TE'})]
    output=[]
    for period,quarters in INTERNAL_PERIODS.items():
        p=plays.loc[numeric(plays,'qtr').isin(quarters)].copy()
        q=p.loc[~numeric(p,'two_point_attempt').eq(1)].copy()
        contributions=[]
        def add(pid, values, mask=None):
            if pid not in q: return
            s=q if mask is None else q.loc[mask]
            d=s[['game_id',pid]].rename(columns={pid:'player_id'}).copy()
            for name,val in values.items(): d[name]=val.reindex(s.index) if isinstance(val,pd.Series) else val
            contributions.append(d.loc[d.player_id.notna()])
        add('passer_player_id',dict(attempts=numeric(q,'pass_attempt')-numeric(q,'sack'),
            completions=numeric(q,'complete_pass'),passing_yards=numeric(q,'passing_yards'),
            passing_tds=numeric(q,'pass_touchdown'),interceptions=numeric(q,'interception'),
            longest_completion=numeric(q,'passing_yards').where(numeric(q,'complete_pass').eq(1)),
            dropbacks=numeric(q,'qb_dropback'),air_yards=numeric(q,'air_yards'),
            redzone_passes=(numeric(q,'yardline_100').le(20)&numeric(q,'pass_attempt').eq(1)).astype(int),
            sacks=numeric(q,'sack')))
        add('rusher_player_id',dict(rushing_attempts=numeric(q,'rush_attempt'),rushing_yards=numeric(q,'rushing_yards'),
            rushing_tds=numeric(q,'rush_touchdown'),longest_rush=numeric(q,'rushing_yards').where(numeric(q,'rush_attempt').eq(1)),
            redzone_carries=(numeric(q,'yardline_100').le(20)&numeric(q,'rush_attempt').eq(1)).astype(int),
            inside10_carries=(numeric(q,'yardline_100').le(10)&numeric(q,'rush_attempt').eq(1)).astype(int),
            goal_line_carries=(numeric(q,'yardline_100').le(5)&numeric(q,'rush_attempt').eq(1)).astype(int),
            scrambles=numeric(q,'qb_scramble'),kneels=numeric(q,'qb_kneel')))
        add('receiver_player_id',dict(targets=(numeric(q,'pass_attempt').eq(1)&~numeric(q,'sack').eq(1)).astype(int),
            receptions=numeric(q,'complete_pass'),receiving_yards=numeric(q,'receiving_yards'),
            receiving_tds=numeric(q,'pass_touchdown'),longest_reception=numeric(q,'receiving_yards').where(numeric(q,'complete_pass').eq(1)),
            target_air_yards=numeric(q,'air_yards'),yac=numeric(q,'yards_after_catch'),
            redzone_targets=numeric(q,'yardline_100').le(20).astype(int),
            inside10_targets=numeric(q,'yardline_100').le(10).astype(int),
            goal_line_targets=numeric(q,'yardline_100').le(5).astype(int),
            endzone_targets=numeric(q,'air_yards').ge(numeric(q,'yardline_100')).astype(int)))
        add('td_player_id',dict(scored_tds=numeric(q,'touchdown')),numeric(q,'touchdown').eq(1))
        if 'fumbled_1_player_id' in q:
            add('fumbled_1_player_id',dict(fumbles_lost=numeric(q,'fumble_lost')))
        # Credit each successful two-point conversion to its scorer and passer.
        conv=p.loc[p.get('two_point_conv_result',pd.Series('',index=p.index)).eq('success')]
        for pid in ['passer_player_id','receiver_player_id','rusher_player_id']:
            if pid in conv:
                d=conv[['game_id',pid]].dropna().rename(columns={pid:'player_id'}).copy();d['two_points']=1
                contributions.append(d)
        if not contributions: continue
        c=pd.concat(contributions,ignore_index=True)
        agg={col:('max' if col.startswith('longest_') else 'sum') for col in c if col not in {'game_id','player_id'}}
        c=c.groupby(['game_id','player_id']).agg(agg).reset_index()
        d=pool[[x for x in ['game_id','player_id','team','position','display_name'] if x in pool]].merge(c,on=['game_id','player_id'],how='left',indicator=True)
        d['participation_flag']=np.where(d['_merge'].eq('both'),'PLAYED','UNKNOWN')
        # Weekly offensive stats establish full-game participation, never period participation.
        if period=='game': d['participation_flag']='PLAYED'
        d=d.drop(columns='_merge')
        for name in list(PROPS)+['two_points']:
            if name not in d: d[name]=0.
            else: d[name]=d[name].fillna(0)
        d['passing_rushing_yards']=d.passing_yards+d.rushing_yards
        d['scrimmage_yards']=d.rushing_yards+d.receiving_yards
        d['total_tds']=d.passing_tds+d.rushing_tds+d.receiving_tds
        d['anytime_td']=d.scored_tds.gt(0).astype(int)
        td=q.loc[numeric(q,'touchdown').eq(1)&q.td_player_id.notna()].sort_values(['game_id','play_id'])
        for stat,keys in [('first_td',['game_id']),('team_first_td',['game_id','td_team'])]:
            first=td.drop_duplicates(keys); winners=set(zip(first.game_id,first.td_player_id))
            d[stat]=[int((g,pl) in winners) for g,pl in zip(d.game_id,d.player_id)]
        score=.04*d.passing_yards+4*d.passing_tds+.1*d.scrimmage_yards+d.receptions+6*d.scored_tds+2*d.two_points
        d['fantasy_points_ppr']=score-2*d.interceptions-2*d.fumbles_lost
        d['fantasy_points_pp']=score-d.interceptions-d.fumbles_lost
        d['period']=period;d['event_final']=True;d['source_sha256']=source_hash
        d['source_available_at_utc']=observed_at
        gcols=['game_id','season','week','gameday','gametime','home_team','away_team']
        d=d.merge(games[gcols],on='game_id',validate='many_to_one')
        local=pd.to_datetime(d.gameday.astype(str)+' '+d.gametime.fillna('00:00').astype(str))
        d['kickoff_utc']=local.dt.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC')
        d['opponent']=np.where(d.team.eq(d.home_team),d.away_team,d.home_team)
        d['home']=d.team.eq(d.home_team).astype(int)
        output.append(d)
    if not output:return pd.DataFrame()
    result=pd.concat(output,ignore_index=True)
    mapping={'attempts':'attempts','completions':'completions','passing_yards':'passing_yards','passing_tds':'passing_tds',
        'interceptions':'passing_interceptions','rushing_attempts':'carries','rushing_yards':'rushing_yards','rushing_tds':'rushing_tds',
        'targets':'targets','receptions':'receptions','receiving_yards':'receiving_yards','receiving_tds':'receiving_tds','fumbles_lost':'fumbles_lost_total'}
    checks=[(a,b) for a,b in mapping.items() if b in pool]
    full=result.loc[result.period.eq('game')]
    compare=full.merge(pool[['game_id','player_id']+list(dict.fromkeys(b for _,b in checks))],on=['game_id','player_id'],suffixes=('','_weekly'),validate='one_to_one')
    valid=np.ones(len(compare),dtype=bool) if checks else np.zeros(len(compare),dtype=bool)
    for a,b in checks:
        name=b+'_weekly' if b in full else b
        official=pd.to_numeric(compare[name],errors='coerce')
        valid &= official.notna() & np.isclose(compare[a],official,atol=.01)
    compare['source_reconciled']=valid
    result=result.merge(compare[['game_id','player_id','source_reconciled']],on=['game_id','player_id'],validate='many_to_one')
    result['event_final']=result.event_final & result.source_reconciled
    return result

def long_labels(wide):
    from .catalog import code
    frames=[]
    for stat,spec in PROPS.items():
        d=wide.loc[wide.position.isin(spec.positions)&wide.period.isin(PERIODS)].copy()
        d['official_outcome']=d[stat]
        d['prop_family']=[code(stat,p) for p in d.period]
        d['scoring_rule_id']=spec.scoring
        frames.append(d[['game_id','player_id','prop_family','period','scoring_rule_id','official_outcome',
                         'participation_flag','event_final','source_sha256','source_available_at_utc']+[c for c in ['stat_observed','period_participation_flag','full_game_participation'] if c in d]])
    return pd.concat(frames,ignore_index=True)
