"""Explicit statistics and period identities, independent of market availability."""
from dataclasses import dataclass

PERIODS = {'game': (1,2,3,4,5), 'h1': (1,2), 'h2': (3,4),
           'q1': (1,), 'q2': (2,), 'q3': (3,), 'q4': (4,)}
INTERNAL_PERIODS = dict(PERIODS, ot=tuple(range(5,11)))
INTERNAL_PERIODS['game'] = tuple(range(1,11))
PERIOD_NAMES = {'game':'Full game (including overtime)','h1':'First half','h2':'Second half (regulation)',
                'q1':'First quarter','q2':'Second quarter','q3':'Third quarter','q4':'Fourth quarter'}
QB = frozenset({'QB'})
SKILL = frozenset({'QB','RB','HB','FB','WR','TE'})
CATCHERS = SKILL - QB

@dataclass(frozen=True)
class Prop:
    name: str
    positions: frozenset
    kind: str = 'count'
    scoring: str = 'nfl-stat-v1'

PROPS = {
 'passing_yards':Prop('Passing yards',QB,'yards'),
 'attempts':Prop('Passing attempts',QB), 'completions':Prop('Passing completions',QB),
 'passing_tds':Prop('Passing touchdowns',QB), 'interceptions':Prop('Interceptions thrown',QB),
 'longest_completion':Prop('Longest completion',QB,'longest'),
 'rushing_yards':Prop('Rushing yards',SKILL,'yards'), 'rushing_attempts':Prop('Rushing attempts',SKILL),
 'rushing_tds':Prop('Rushing touchdowns',SKILL), 'longest_rush':Prop('Longest rush',SKILL,'longest'),
 'receiving_yards':Prop('Receiving yards',CATCHERS,'yards'), 'targets':Prop('Targets',CATCHERS),
 'receptions':Prop('Receptions',CATCHERS), 'receiving_tds':Prop('Receiving touchdowns',CATCHERS),
 'longest_reception':Prop('Longest reception',CATCHERS,'longest'),
 'passing_rushing_yards':Prop('Passing + rushing yards',QB,'yards'),
 'scrimmage_yards':Prop('Rushing + receiving yards',SKILL,'yards'),
 'total_tds':Prop('Passing + rushing + receiving touchdowns',SKILL),
 'scored_tds':Prop('Touchdowns scored (not thrown)',SKILL),
 'anytime_td':Prop('Anytime touchdown',SKILL,'binary'),
 'first_td':Prop('First touchdown of game',SKILL,'binary'),
 'team_first_td':Prop('First touchdown for team',SKILL,'binary'),
 'fumbles_lost':Prop('Fumbles lost',SKILL),
 'fantasy_points_ppr':Prop('Fantasy points (standard PPR)',SKILL,'score','standard-ppr-v1'),
 'fantasy_points_pp':Prop('Fantasy score (PrizePicks)',SKILL,'score','prizepicks-offense-2025-09-17'),
}

def code(stat, period='game'):
    if stat not in PROPS or period not in PERIODS: raise ValueError('Unknown stat or period')
    return stat if period=='game' else stat+'__'+period

def split(value):
    stat, _, period = str(value).partition('__')
    if stat not in PROPS or (period or 'game') not in PERIODS: raise ValueError('Unknown prop')
    return stat, period or 'game'

def title(value):
    stat, period = split(value)
    return PROPS[stat].name + (' · '+PERIOD_NAMES[period] if period!='game' else '')

def families():
    return {code(s,p):(s,p) for s in PROPS for p in PERIODS}
