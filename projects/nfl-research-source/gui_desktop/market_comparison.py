"""Display-only market comparisons; never select a side or change evidence."""
import math

from gui_desktop.presentation import BINARY, plain


def finite(value):
    try:
        return float(value) if math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def unit(family):
    if 'yards' in family or family in {'longest_rush', 'longest_reception'}:
        return 'yards'
    return {'receptions': 'catches', 'fantasy_points_ppr': 'points',
            'completions': 'completions', 'attempts': 'attempts',
            'rushing_attempts': 'carries', 'interceptions': 'interceptions',
            'field_goals': 'field goals'}.get(family, 'TDs' if family.endswith('_tds') else '')


def comparison(row):
    family = str(row.get('prop_family', ''))
    mean, line = finite(row.get('predicted_mean')), finite(row.get('market_line'))
    has_contract = bool(row.get('has_contract', line is not None)) and line is not None
    suffix = unit(family)
    guess = 'Not available' if mean is None else (
        f'{mean:.1%} chance' if family in BINARY else f'{mean:,.1f} {suffix}'.strip())
    market = 'No captured line'
    difference = 'No comparison'
    if has_contract:
        if family in BINARY:
            market = 'Yes / No event'
            difference = 'Event probability'
        else:
            market = f'{line:g} {suffix}'.strip()
            if mean is not None:
                delta = mean - line
                difference = 'At the line' if abs(delta) < .05 else (
                    f'{abs(delta):,.1f} {suffix} {"above" if delta > 0 else "below"}'.strip())
    return {'Market line': market, 'Model guess': guess, 'Difference': difference}


def price(value):
    value = finite(value)
    return 'Unavailable' if value is None or not 0 < value < 1 else f'{value * 100:g}¢'


def win_condition(family, side, line, comparator):
    """Used only after contract review establishes the comparator."""
    line = finite(line)
    if line is None or comparator not in {'at_least', 'over'} or side not in {'BUY_YES', 'BUY_NO'}:
        return 'Check the exact contract rule.'
    yes = side == 'BUY_YES'
    if family in BINARY and ((comparator == 'at_least' and 0 < line <= 1) or
                             (comparator == 'over' and 0 <= line < 1)):
        return f'{plain(family)}: {"happens" if yes else "does not happen"}.'
    relation = ('at least' if yes else 'less than') if comparator == 'at_least' else ('more than' if yes else 'at most')
    return f'{relation.capitalize()} {line:g} {unit(family)}.'.replace(' .', '.')
