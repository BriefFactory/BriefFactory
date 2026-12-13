"""Player/event browsing filters; never change a forecast or its eligibility."""
import pandas as pd
from gui_desktop.presentation import filter_forecasts, starter_rows


def player_options(forecasts, *, stat, period, profile, day='upcoming', team=None,
                   position=None, starters=True, order='name', now=None):
    if forecasts.empty:
        return forecasts.copy()
    rows = forecasts.loc[forecasts.stat.eq(stat) & forecasts.period.eq(period) & forecasts.profile.eq(profile)]
    rows = filter_forecasts(rows, day, now=now)
    if team:
        rows = rows.loc[rows.team.eq(team)]
    if position:
        rows = rows.loc[rows.position.eq(position)]
    if starters:
        rows = starter_rows(rows, now)
    rows = rows.drop_duplicates(['player_id', 'game_id']).copy()
    keys = {'name': ['display_name', 'kickoff_utc', 'player_id'],
            'team': ['team', 'display_name', 'kickoff_utc'],
            'position': ['position', 'display_name', 'kickoff_utc'],
            'kickoff': ['kickoff_utc', 'display_name', 'player_id'],
            'estimate': ['predicted_mean', 'display_name', 'kickoff_utc'],
            'lowest': ['predicted_mean', 'display_name', 'kickoff_utc'],
            'game': ['game_id','display_name','kickoff_utc']}.get(order)
    if keys is None:
        raise ValueError('Unknown player sort order')
    return rows.sort_values(keys, ascending=[False, True, True] if order == 'estimate' else True,
                            kind='stable', na_position='last')
