"""Read-only exact-event market lines for the projection comparison screen."""
import pandas as pd

from gui_desktop.market_comparison import finite, price
from gui_desktop.presentation import BINARY, local_time

VENUES = {'kalshi': 'Kalshi', 'polymarket_us': 'Polymarket US'}


def load_markets(root):
    # ENG016 imports the VPS packet into this same local pointer atomically.
    from forecast_v2.market_evidence import read
    quotes, manifest, reference = read(root)
    if reference is None:
        raise ValueError('No verified local market capture; Root market import required')
    quotes.attrs['capture'] = reference
    quotes.attrs['source_kind'] = manifest.get('kind', 'legacy capture')
    from gui_desktop.observed_market_display import load
    venues = dict(manifest.get('venues', {}))
    venues['_research_display'] = load(root, reference)
    return quotes, venues


class ProjectionMarkets:
    @staticmethod
    def representative(rows, mean=None):
        # Prefer the market's most balanced observed quote, not the model's favorite strike.
        def distance(q):
            price=finite(q.get('yes_ask'))
            if price is None:price=finite(q.get('yes_price'))
            return (abs(price-.5) if price is not None else float('inf'),
                    abs(float(q['market_line'])-mean) if mean is not None else float(q['market_line']),str(q.get('market_ticker')))
        return min(rows,key=distance) if rows else None

    def __init__(self, quotes=None, venues=None, error=''):
        self.quotes = quotes if quotes is not None else pd.DataFrame()
        self.venues = venues or {}
        self.error = error
        self.display_only = self.venues.get('_research_display')
        self.index = {}
        if {'player_id', 'prop_family'}.issubset(self.quotes):
            for key, group in self.quotes.groupby(['player_id', 'prop_family']):
                self.index[key] = group.to_dict('records')

    def matched(self, forecast):
        from paper_experiments.suggestions import contract_matches, comparator
        rows = []
        for q in self.index.get((forecast['player_id'], forecast['prop_family']), []):
            # Only producer-reviewed terms can enter model comparisons. Raw
            # observations remain a separately counted, unverified catalog.
            if (not isinstance(q.get('reviewed_rule_id'), str) or not q['reviewed_rule_id']
                or q.get('game_id') != forecast.get('game_id')
                or q.get('comparator') not in {'at_least', 'over'}
                or q.get('dnp') not in {'void', 'zero'}
                or q.get('push') != 'not_applicable'
                or q.get('event_void') not in {'void', 'refund'}):
                continue
            try:
                kickoff = pd.to_datetime(q.get('kickoff_utc'), utc=True, errors='coerce')
                expected = pd.to_datetime(forecast.get('kickoff_utc'), utc=True, errors='coerce')
                if pd.isna(kickoff) or pd.isna(expected) or kickoff != expected or comparator(q) != q['comparator']:
                    continue
            except (ValueError, TypeError, KeyError):
                continue
            if q.get('market_scope') != 'game' or q.get('identity_status') != 'JOINED':
                continue
            if finite(q.get('market_line')) is None:
                continue
            if q['prop_family'] in BINARY and float(q['market_line']) not in {0.5,1.0}:
                continue
            period = forecast.get('period', 'game')
            qp = q.get('period')
            if qp != period:
                continue
            if 'fantasy' in forecast['prop_family']:
                scoring = forecast.get('scoring_rule_id')
                if not scoring or q.get('scoring_rule_id') != scoring:
                    continue
            venue = q.get('venue')
            exact = contract_matches(forecast, q) if venue == 'kalshi' else (
                venue == 'polymarket_us' and q.get('game_id') == forecast['game_id'])
            if exact:
                rows.append(q)
        return rows

    @staticmethod
    def line_text(q):
        from paper_experiments.suggestions import comparator
        if q['prop_family'] in BINARY:
            return 'Yes / No event'
        value = finite(q.get('market_line'))
        rule = comparator(q)
        return f'{value:g}+' if rule == 'at_least' else f'Over {value:g}' if rule == 'over' else f'{value:g} (check rule)'

    @staticmethod
    def status(q, now):
        stamp = pd.to_datetime(q.get('retrieved_at_utc'), utc=True, errors='coerce')
        state = q.get('status')
        if q.get('closed') is True or (isinstance(state, str) and state not in {'active', 'open'}):
            return 'Closed / not open'
        if pd.isna(stamp):
            return 'Observation time unavailable'
        if stamp > now:
            return 'Timestamp ahead of clock'
        age = now - stamp
        return 'Fresh' if age <= pd.Timedelta(minutes=5) else f'Stale · {int(age.total_seconds()/60)} min old'

    def overview(self, forecast, now=None):
        now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
        matched = self.matched(forecast)
        result = {}
        for venue, name in VENUES.items():
            rows = sorted((q for q in matched if q.get('venue') == venue), key=lambda q: float(q['market_line']))
            if not rows:
                result[name + ' line'] = 'Data unavailable' if self.error else 'No matched game line'
                continue
            lines = list(dict.fromkeys(self.line_text(q) for q in rows))
            mean = finite(forecast.get('predicted_mean'))
            chosen = self.representative(rows,mean)
            state = self.status(chosen, now)
            suffix = ' · fresh' if state == 'Fresh' else ' · stale' if state.startswith('Stale') else ' · check status'
            result[name + ' line'] = self.line_text(chosen) + (f' · {len(lines)} lines' if len(lines)>1 else '') + suffix
        if self.display_only is not None:
            for row in self.display_only.details(forecast, now):
                key = row['Venue'] + ' line'
                if not any(q.get('venue') == {'Kalshi':'kalshi','Polymarket US':'polymarket_us'}[row['Venue']] for q in matched):
                    result[key] = row['Market line'] + ' · Y bid/ask ' + row['Observed Yes bid'] + '/' + row['Observed Yes quote'] + ' · N bid/ask ' + row['Observed No bid'] + '/' + row['Observed No quote'] + ' · ' + ('stale' if row['Line / price status'].startswith('Stale') else 'observed') + ' · RESEARCH_ONLY / SETTLEMENT_UNVERIFIED'
        return result

    def details(self, forecast, now=None):
        now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
        rows = self.matched(forecast)
        shown = []
        for q in sorted(rows, key=lambda q: (q['venue'], float(q['market_line']))):
            record = {'Venue': VENUES.get(q['venue'], q['venue']), 'Market line': self.line_text(q),
                'Line / price status': self.status(q, now),
                'Observed Yes quote': price(q.get('observed_yes_ask')),
                'Observed No quote': price(q.get('observed_no_ask')),
                'Observed (Eastern)': local_time(q.get('retrieved_at_utc')),
                'Observed UTC': q.get('retrieved_at_utc'), 'Contract': q.get('market_ticker'),
                'Game / period': str(q.get('game_id')) + ' / ' + str(q.get('period')),
                'Comparator': q.get('comparator'), 'Rules': q.get('rules_primary', ''),
                'Use': 'Research only; no EV, recommendation or fill claimed'}
            for side in ('yes', 'no'):
                size = finite(q.get(side + '_ask_size'))
                fee = finite(q.get(side + '_fee_per_contract'))
                available = (q.get(side + '_available') is True and self.status(q, now) == 'Fresh'
                             and size is not None and size >= 1 and fee is not None)
                record[side.title() + ' displayed size'] = size if size is not None else 'Unavailable'
                record[side.title() + ' verified fee'] = fee if fee is not None else 'Unavailable'
                record[side.title() + ' available ask'] = price(q.get(side + '_ask')) if available else 'Unavailable'
            shown.append(record)
        if self.display_only is not None:
            shown.extend(self.display_only.details(forecast, now))
        return pd.DataFrame(shown)

    def coverage_text(self):
        parts = []
        if self.display_only is not None:
            parts.append(self.display_only.notice())
        if self.error:
            parts.append('Market read failed; retaining last verified observation with original clocks: ' + self.error)
        for venue, title in VENUES.items():
            q = self.quotes.loc[self.quotes.venue.eq(venue)] if 'venue' in self.quotes else pd.DataFrame()
            info = self.venues.get(venue, {})
            parts.append(title + ' venue status: ' + str(info.get('status', 'No current venue status recorded')))
            if info.get('catalog_rows', 0):
                parts.append(title + ': ' + str(info['catalog_rows']) + ' catalog observations; unverified rules are not model matched')
            if not q.empty and 'market_scope' in q and not q.market_scope.eq('game').any():
                parts.append(title + ': only season markets captured; no game lines to compare')
            elif q.empty:
                parts.append(title + ': no captured lines')
        reference = self.quotes.attrs.get('capture', {})
        if reference:
            parts.append('Local capture: ' + reference['capture_dir'] + ' · ' + self.quotes.attrs.get('source_kind', 'Unknown'))
        parts.append('Five-minute quote expiry; missing verified fees/depth keeps execution and EV unavailable. Forecast estimates unchanged.')
        return ' · '.join(parts)
