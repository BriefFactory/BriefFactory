"""Venue-facing lines; internal winning-margin thresholds remain unchanged."""
def display_line(row):
    if row['category']=='winner':return 'Win'
    line=float(row['market_line'])
    if row['category']=='spread':
        return f'{-line:+g} spread'
    return f'{line:g} total'


def main_line_distance(row):
    value=row.get('price')
    if value is None:value=row.get('catalog_yes_price')
    try:return abs(float(value)-.5)
    except (ValueError,TypeError):return float('inf')
