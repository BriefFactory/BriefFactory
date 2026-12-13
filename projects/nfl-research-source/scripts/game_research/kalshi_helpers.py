"""Audited read-only parsers adapted from archived Lane 05 nfl_kalshi.py."""
from __future__ import annotations
import re
from datetime import date
from typing import Any

MONTHS = {'JAN': 1, 'FEB': 2, 'MAR': 3, 'APR': 4, 'MAY': 5, 'JUN': 6, 'JUL': 7, 'AUG': 8, 'SEP': 9, 'OCT': 10, 'NOV': 11, 'DEC': 12}

NFL_ABBR_TO_KALSHI_ALIASES: dict[str, tuple[str, ...]] = {'ARI': ('Arizona', 'Cardinals', 'ARI'), 'ATL': ('Atlanta', 'Falcons', 'ATL'), 'BAL': ('Baltimore', 'Ravens', 'BAL'), 'BUF': ('Buffalo', 'Bills', 'BUF'), 'CAR': ('Carolina', 'Panthers', 'CAR'), 'CHI': ('Chicago', 'Bears', 'CHI'), 'CIN': ('Cincinnati', 'Bengals', 'CIN'), 'CLE': ('Cleveland', 'Browns', 'CLE'), 'DAL': ('Dallas', 'Cowboys', 'DAL'), 'DEN': ('Denver', 'Broncos', 'DEN'), 'DET': ('Detroit', 'Lions', 'DET'), 'GB': ('Green Bay', 'Packers', 'GB'), 'HOU': ('Houston', 'Texans', 'HOU'), 'IND': ('Indianapolis', 'Colts', 'IND'), 'JAX': ('Jacksonville', 'Jaguars', 'JAX', 'JAC'), 'JAC': ('Jacksonville', 'Jaguars', 'JAX', 'JAC'), 'KC': ('Kansas City', 'Chiefs', 'KC'), 'LAC': ('Los Angeles C', 'LA Chargers', 'Chargers', 'LAC'), 'LA': ('Los Angeles R', 'LA Rams', 'Rams', 'LAR', 'LA'), 'LAR': ('Los Angeles R', 'LA Rams', 'Rams', 'LAR', 'LA'), 'LV': ('Las Vegas', 'Raiders', 'LV'), 'MIA': ('Miami', 'Dolphins', 'MIA'), 'MIN': ('Minnesota', 'Vikings', 'MIN'), 'NE': ('New England', 'Patriots', 'NE'), 'NO': ('New Orleans', 'Saints', 'NO'), 'NYG': ('New York G', 'NY Giants', 'Giants', 'NYG'), 'NYJ': ('New York J', 'NY Jets', 'Jets', 'NYJ'), 'PHI': ('Philadelphia', 'Eagles', 'PHI'), 'PIT': ('Pittsburgh', 'Steelers', 'PIT'), 'SEA': ('Seattle', 'Seahawks', 'SEA'), 'SF': ('San Francisco', '49ers', 'SF'), 'TB': ('Tampa Bay', 'Buccaneers', 'TB'), 'TEN': ('Tennessee', 'Titans', 'TEN'), 'WAS': ('Washington', 'Commanders', 'WAS', 'WSH'), 'WSH': ('Washington', 'Commanders', 'WAS', 'WSH')}

def team_aliases(abbr: str) -> tuple[str, ...]:
    return NFL_ABBR_TO_KALSHI_ALIASES.get(str(abbr).upper(), (str(abbr),))

def kalshi_event_date(event_ticker: str) -> date | None:
    """Parse date from tickers like KXNFLGAME-26SEP09NESEA."""
    matched = re.search('-(\\d{2})([A-Z]{3})(\\d{2})', event_ticker or '')
    if not matched:
        return None
    month = MONTHS.get(matched.group(2))
    if not month:
        return None
    try:
        return date(2000 + int(matched.group(1)), month, int(matched.group(3)))
    except ValueError:
        return None

def parse_dollars(value: Any) -> float | None:
    if value is None or value == '':
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number < 0.0 or number > 1.0:
        return None
    return number

def parse_positive_float(value: Any) -> float | None:
    if value is None or value == '':
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number < 0.0:
        return None
    return number

def market_yes_quotes(market: dict[str, Any]) -> dict[str, float | None]:
    """Current YES/NO quotes only. Previous_* fields are context, never fills.

    Depth uses yes_ask_size_fp / no_ask_size_fp when present. Lifetime volume is
    never used as a depth proxy. Missing current ask or size Ã¢â€\xa0â€™ None (fail closed).
    """
    bid = parse_dollars(market.get('yes_bid_dollars'))
    ask = parse_dollars(market.get('yes_ask_dollars'))
    no_bid = parse_dollars(market.get('no_bid_dollars'))
    no_ask = parse_dollars(market.get('no_ask_dollars'))
    ask_size = parse_positive_float(market.get('yes_ask_size_fp'))
    bid_size = parse_positive_float(market.get('yes_bid_size_fp'))
    no_ask_size = parse_positive_float(market.get('no_ask_size_fp'))
    if no_ask_size is None and no_ask is not None and (bid is not None) and (abs(no_ask - (1 - bid)) < 1e-06):
        no_ask_size = bid_size
    mid = None if bid is None or ask is None else (bid + ask) / 2.0
    return {'best_bid': bid, 'best_ask': ask, 'midpoint': mid, 'best_bid_size': None if bid is None else bid_size, 'best_ask_size': None if ask is None else ask_size, 'no_best_ask': no_ask, 'no_best_ask_size': None if no_ask is None else no_ask_size, 'no_best_bid': no_bid, 'previous_yes_ask': parse_dollars(market.get('previous_yes_ask_dollars')), 'previous_yes_bid': parse_dollars(market.get('previous_yes_bid_dollars')), 'depth_source': 'top_of_book_size_fp', 'volume_fp': parse_positive_float(market.get('volume_fp'))}
