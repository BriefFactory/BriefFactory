"""One feature transform for replay and real future rows; outcome-only allowlist."""
import numpy as np
import pandas as pd

BINARY = frozenset({'anytime_td', 'first_td', 'team_first_td'})
COUNTS = frozenset({'targets','receptions','attempts','completions','rushing_attempts','passing_tds',
                    'rushing_tds','receiving_tds','interceptions','field_goals'})
FEATURES = ('recent_mean','career_mean','prior_n','recent_std','league_mean','prior_opportunity',
            'prior_efficiency','team_opportunity','opponent_allowed','rest_days','week','position')
OPPORTUNITIES = {'passing_yards':'attempts', 'passing_tds':'attempts','completions':'attempts',
                 'interceptions':'attempts','receiving_yards':'targets','receiving_tds':'targets','receptions':'targets',
                 'rushing_yards':'rushing_attempts','rushing_tds':'rushing_attempts'}


def transform(outcomes, future=None):
    allowed = ['player_id','game_id','prop_family','kickoff_utc','official_outcome','season','week',
               'team','opponent','position','display_name','source_available_at_utc','evidence_class']
    work = outcomes[[c for c in allowed if c in outcomes]].copy()
    work['is_future'] = False
    if future is not None and not future.empty:
        f = future[[c for c in allowed if c in future]].copy()
        f['official_outcome'] = np.nan
        f['is_future'] = True
        work = pd.concat([work,f], ignore_index=True)
    work['kickoff_utc'] = pd.to_datetime(work.kickoff_utc, utc=True)
    work['official_outcome'] = pd.to_numeric(work.official_outcome, errors='coerce')
    if work.duplicated(['player_id','game_id','prop_family']).any():
        raise ValueError('Duplicate player/event/family keys')
    work = work.sort_values(['kickoff_utc','game_id','player_id','prop_family']).reset_index(drop=True)
    # Every feature in a kickoff block is computed before ANY outcome in that block enters state.
    player = {}; league = {}; team = {}; opponent = {}
    result = []
    for _day, block in work.groupby(work.kickoff_utc.dt.normalize(), sort=True):
        for row in block.to_dict('records'):
            kickoff = row['kickoff_utc']
            family = row['prop_family']; pid = row['player_id']; pos = str(row.get('position','UNK'))
            records = player.get((pid,family), [])
            values = [x[1] for x in records]
            recent = values[-5:]
            league_sum, league_n = league.get((family,pos), (0.0,0))
            avg = league_sum/max(league_n,1)
            opp_family = OPPORTUNITIES.get(family,family)
            opp_records = player.get((pid,opp_family), [])[-10:]
            opp_mean = float(np.mean([x[1] for x in opp_records])) if opp_records else 0.0
            recent_mean = float(np.mean(recent)) if recent else avg
            row.update(recent_mean=recent_mean, career_mean=float(np.mean(values)) if values else avg,
                prior_n=len(values), recent_std=float(np.std(recent)) if recent else 0.0,
                league_mean=avg, prior_opportunity=opp_mean,
                prior_efficiency=recent_mean/max(opp_mean,1),
                team_opportunity=float(np.mean(team.get((row.get('team'),opp_family), [0.0])[-8:])),
                opponent_allowed=float(np.mean(opponent.get((row.get('opponent'),family), [avg])[-8:])),
                rest_days=min(365,(kickoff-records[-1][0]).days) if records else 365,
                feature_max_kickoff=records[-1][0].isoformat() if records else None,
                position=pos)
            row['baseline'] = (min(len(values),5)*recent_mean + 5*avg)/(min(len(values),5)+5)
            if family in BINARY:
                n = min(len(values),32)
                row['baseline'] = (n*row['career_mean']+5*avg)/(n+5)
            result.append(row)
        played = block.loc[block.official_outcome.notna() & ~block.is_future]
        for row in played.to_dict('records'):
            val = float(row['official_outcome']); fam = row['prop_family']
            player.setdefault((row['player_id'],fam),[]).append((row['kickoff_utc'],val))
            key = (fam,str(row.get('position','UNK')))
            total, n = league.get(key,(0.0,0))
            league[key] = (total+val,n+1)
        for (tm,op,fam), group in played.groupby(['team','opponent','prop_family']):
            total = float(group.official_outcome.sum())
            team.setdefault((tm,fam),[]).append(total)
            opponent.setdefault((op,fam),[]).append(total/max(len(group),1))
    return pd.DataFrame(result)


def matrix(rows):
    # Explicit allowlist: prices, lines, current outcomes, and identity never enter models.
    missing = set(FEATURES)-set(rows.columns)
    if missing:
        raise ValueError(f'Missing forecast features: {sorted(missing)}')
    return rows[list(FEATURES)].replace([np.inf,-np.inf],np.nan).assign(
        position=rows.position.fillna('UNK').astype(str)).fillna(0)


def future_candidates(history, games, rosters, asof, season):
    from box_score_baseline import FORECAST_POSITIONS
    positions_by_family=dict(FORECAST_POSITIONS,targets=frozenset({'WR','TE','RB','FB','HB'}))
    cutoff = pd.Timestamp(asof)
    upcoming = games.loc[(games.season == season) & (pd.to_datetime(games.kickoff_utc,utc=True)>cutoff)]
    # First unstarted event per team; bye weeks need no fabricated event.
    upcoming = upcoming.sort_values('kickoff_utc').drop_duplicates('team')
    if rosters.empty:
        return pd.DataFrame()
    r = rosters.rename(columns={'gsis_id':'player_id','full_name':'display_name'}).copy()
    if 'player_id' not in r:
        return pd.DataFrame()
    # A weekly roster also contains practice-squad, reserve and inactive records.
    # Those records must not create ordinary current-game player forecasts.
    if 'status' not in r:
        return pd.DataFrame()
    r = r.loc[(r.season == season) & r.player_id.notna() & r.status.isin(['ACT', 'ACTIVE'])].copy()
    keys = ['player_id','team','position','week']
    if 'display_name' in r:
        keys.append('display_name')
    merged = r[keys].merge(upcoming, on=['team','week'], how='inner').drop_duplicates(['player_id','game_id'])
    rows = []
    for row in merged.to_dict('records'):
        for family, positions in positions_by_family.items():
            if row['position'] in positions or (family=='anytime_td' and row['position']=='QB'):
                rows.append(dict(row,prop_family=family))
    return pd.DataFrame(rows)
