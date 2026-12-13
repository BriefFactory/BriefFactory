"""Repair conditional PBP label populations without inventing missing-player zeros."""
import pandas as pd


def repair_pbp_labels(history, games, pbp, source_id, observed_at):
    if pbp.empty:
        return history
    # Schedule final scores, supplied by the ingestion boundary, prove complete events.
    complete = set(games.loc[games.event_final,'game_id']) if 'event_final' in games else set()
    complete &= set(pbp.game_id.dropna())
    pbp = pbp.loc[pbp.game_id.isin(complete)].copy()
    pool = history.loc[history.game_id.isin(complete)].drop_duplicates(['player_id','game_id']).copy()
    if pool.empty:
        return history
    touchdowns = pbp.loc[pbp.touchdown.eq(1)&pbp.td_player_id.notna()].sort_values(['game_id','play_id'])
    frames = []
    for family,keys in [('first_td',['game_id']),('team_first_td',['game_id','td_team'])]:
        first = touchdowns.drop_duplicates(keys)
        winners = set(zip(first.game_id,first.td_player_id))
        rows = pool.copy()
        rows['prop_family'] = family
        rows['official_outcome'] = [float((g,p) in winners) for g,p in zip(rows.game_id,rows.player_id)]
        frames.append(rows)
    for family,flag,pid,count_family in [('longest_reception','complete_pass','receiver_player_id','receptions'),
                                        ('longest_rush','rush_attempt','rusher_player_id','rushing_attempts')]:
        hits = pbp.loc[pbp[flag].eq(1)&pbp[pid].notna()].copy()
        values = hits.groupby(['game_id',pid]).yards_gained.max().to_dict()
        counts = history.loc[(history.prop_family==count_family)&history.game_id.isin(complete)].copy()
        rows = []
        for row in counts.to_dict('records'):
            key = (row['game_id'],row['player_id'])
            if key in values:
                outcome = values[key]
            elif row['official_outcome']==0 and row.get('participation_flag')=='PLAYED':
                outcome = 0.0
            else:
                continue  # Missing PBP despite positive count is incomplete evidence.
            rows.append(dict(row,prop_family=family,official_outcome=outcome))
        frames.append(pd.DataFrame(rows))
    corrected = pd.concat(frames,ignore_index=True)
    corrected['source_manifest_id'] = source_id
    corrected['retrieved_at_utc'] = observed_at
    corrected['population_basis'] = 'CONFIRMED_PLAYED_WITH_COMPLETE_EVENT; NOT_FULL_PREGAME_ROSTER'
    keys = ['player_id','game_id','prop_family']
    return pd.concat([history,corrected],ignore_index=True).drop_duplicates(keys,keep='last')
