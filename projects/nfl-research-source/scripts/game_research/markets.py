"""Decision-only venue captures. No invented depth, fills, fees, or contract equivalence."""
import json
import re
import urllib.parse
import urllib.request
import pandas as pd
from forecast_v2.evidence import now, digest, write_json
from . import store
from .kalshi_helpers import kalshi_event_date, team_aliases, market_yes_quotes

SERIES={'KXNFLGAME':'winner','KXNFLSPREAD':'spread','KXNFLTOTAL':'total'}


def parse_us_event(event,games,captured):
    """Catalog thresholds only until exact US contract terms and depth are verified."""
    slug=str(event.get('slug',''));blob=' '.join([str(event.get('title','')),json.dumps(event.get('teams',[]))])
    hits=[]
    for g in games:
        day=str(pd.Timestamp(g['kickoff_utc']).tz_convert('America/New_York').date())
        if day in slug and team_matches(g['home_team'],blob) and team_matches(g['away_team'],blob):hits.append(g)
    if len(hits)!=1:return []
    g=hits[0];rows=[]
    for m in event.get('markets',[]):
        kind=str(m.get('sportsMarketType',''));category={'football_team_full_game_winner':'winner','football_team_full_game_spread':'spread','football_team_full_game_total':'total'}.get(kind)
        if category is None:continue
        sides=[s for s in m.get('marketSides',[]) if s.get('long') is True]
        if len(sides)!=1:continue
        long=sides[0];team_blob=json.dumps(long.get('team',{}));side='home' if team_matches(g['home_team'],team_blob) else 'away' if team_matches(g['away_team'],team_blob) else None
        market_slug=str(m.get('slug',''));line=0.
        if category=='spread':
            hit=re.search(r'(neg|pos)-(\d+)(?:pt(\d+))?',market_slug)
            if not hit or side is None:continue
            magnitude=float(hit[2])+float('0.'+(hit[3] or '0'))
            line=magnitude if hit[1]=='neg' else -magnitude
            # Internal threshold is a winning margin; venue handicap has the opposite sign.
            if m.get('line') is not None and float(m['line']) != -line:continue
        elif category=='total':
            hit=re.search(r'total-(\d+)(?:pt(\d+))?',market_slug)
            label=' '.join(str(long.get(k,'')) for k in ['outcome','name','label','description']).lower()
            if not hit or 'over' not in label or 'under' in label:continue
            line=float(hit[1])+float('0.'+(hit[2] or '0'));side='home'
            if m.get('line') is not None and float(m['line']) != line:continue
        elif side is None:continue
        rows.append(dict(game_id=g['game_id'],period='game',category=category,team_side=side,market_line=line,comparator='over',equality='push',
            venue='polymarket_us',ticker=market_slug,event_ticker=slug,title=m.get('question',''),yes_ask=None,no_ask=None,yes_size=None,no_size=None,
            status='catalog',observed_at_utc=captured,rules_primary=m.get('description',''),rules_secondary='',contract_verified=False,
            venue_line=m.get('line'),catalog_yes_price=long.get('quote',{}).get('value'),
            fee_status='UNKNOWN',catalog_note='Line parsed from US market identity; exact payout terms and executable price/depth not verified.'))
    return rows


def team_matches(abbr, text):
    text=re.sub(r'[^a-z0-9]+',' ',str(text).lower()).strip()
    return any(re.search(r'(?<!\w)'+re.escape(re.sub(r'[^a-z0-9]+',' ',alias.lower()).strip())+r'(?!\w)',text) for alias in team_aliases(abbr))


def parse_market(m, games, category, captured):
    # Exact local event date and unambiguous pair. Never use fuzzy +/- one-day matches.
    date=kalshi_event_date(str(m.get('event_ticker','')))
    if date is None:return None
    blob=' '.join(str(m.get(k,'')) for k in ['event_title','title','subtitle','event_ticker'])
    hits=[g for g in games if pd.Timestamp(g['kickoff_utc']).tz_convert('America/New_York').date()==date and team_matches(g['home_team'],blob) and team_matches(g['away_team'],blob)]
    if len(hits)!=1:return None
    g=hits[0];label=str(m.get('yes_sub_title') or m.get('subtitle') or m.get('title','')).rsplit(':',1)[-1]
    side='home' if team_matches(g['home_team'],label) and not team_matches(g['away_team'],label) else 'away' if team_matches(g['away_team'],label) and not team_matches(g['home_team'],label) else None
    period='first_half' if re.search(r'1st half|first half',blob,re.I) else 'game'
    if re.search(r'quarter|[1234](?:st|nd|rd|th) q',blob,re.I):return None
    if category=='winner':
        if side is None:return None
        line=0.;rule='over'
    else:
        if category=='spread' and side is None:
            named=re.search(r'(.+?)\s+wins by',label,re.I)
            if named:side='home' if team_matches(g['home_team'],named[1]) else 'away' if team_matches(g['away_team'],named[1]) else None
        if category=='spread' and side is None:return None
        side=side or 'home';line=m.get('floor_strike')
        if line is None:
            match=re.search(r'over\s+(\d+(?:\.\d+)?)',label,re.I)
            if not match:return None
            line=match[1]
        try:line=float(line)
        except (ValueError,TypeError):return None
        strike=m.get('strike_type')
        if strike not in {'greater','greater_or_equal',None,''}:return None
        rule='at_least' if strike=='greater_or_equal' else 'over'
    q=market_yes_quotes(m)
    return dict(game_id=g['game_id'],period=period,category=category,team_side=side,market_line=float(line),comparator=rule,
        equality='half' if category=='winner' and period=='game' else 'yes' if rule=='at_least' else 'no',venue='kalshi',ticker=m['ticker'],event_ticker=m.get('event_ticker'),
        title=m.get('title',''),yes_ask=q['best_ask'],no_ask=q['no_best_ask'],yes_size=q['best_ask_size'],no_size=q['no_best_ask_size'],
        status=m.get('status'),observed_at_utc=captured,rules_primary=m.get('rules_primary',''),rules_secondary=m.get('rules_secondary',''),
        contract_verified=False,fee_status='UNKNOWN',contract_review_reason='Full terms, overtime, cancellation and equality rules require explicit review')


def capture(root, requester=None):
    cf,cm=store.read(root,'context')
    if cf is None:raise ValueError('Build game context first')
    s=pd.read_parquet(cf/'schedule.parquet');stamp=pd.Timestamp(now())
    games=s.loc[s.kickoff_utc.gt(stamp)&s.kickoff_utc.le(stamp+pd.Timedelta(days=8))].to_dict('records')
    path=store.folder(root,'markets');rows=[];coverage={}
    def fetch(url):
        if requester:return requester(url)
        with urllib.request.urlopen(url,timeout=20) as response:return response.read()
    for series,category in SERIES.items():
        from forecast_research.fees import capture as capture_fees
        fee_terms=capture_fees(path,series,fetch,root=root)
        from .contract_validation import terms
        rule_terms=terms(path,series,fetch)
        cursor=None;seen=set();count=0
        try:
            for page in range(20):
                params=dict(series_ticker=series,status='open',limit=200,with_nested_markets='true')
                if cursor:params['cursor']=cursor
                raw=fetch('https://external-api.kalshi.com/trade-api/v2/events?'+urllib.parse.urlencode(params))
                p=path/f'{series}-{page}.json';p.write_bytes(raw);data=json.loads(raw);observed=now()
                for event in data.get('events',[]):
                    for m in event.get('markets',[]):
                        m=dict(m,event_title=event.get('title',''))
                        row=parse_market(m,games,category,observed)
                        if row:row.update(fee_terms);row.update(rule_terms);row['raw_sha256']=digest(p);rows.append(row);count+=1
                cursor=data.get('cursor')
                if not cursor:break
                if cursor in seen:raise ValueError('Repeated pagination cursor')
                seen.add(cursor)
            coverage[series]=dict(status='COMPLETE' if not cursor else 'TRUNCATED',matched=count)
        except Exception as exc:coverage[series]=dict(status='UNAVAILABLE',error_type=type(exc).__name__,matched=count)
        print(f'Game markets {series}: {coverage[series]}',flush=True)
    # Separate venue health; no Polymarket failure can discard Kalshi observations.
    try:
        from polymarket_us_creds import load_polymarket_us_creds
        if not load_polymarket_us_creds(required=False):coverage['polymarket_us']=dict(status='CREDENTIALS_UNAVAILABLE')
        else:
            from polymarket_us_nfl import PolymarketUSNflClient
            from polymarket_schedule import scheduled_events
            client=PolymarketUSNflClient();events,event_coverage=scheduled_events(client,games)
            raw_path=path/'polymarket-us-events.json';write_json(raw_path,events);observed=now();matched=0
            for event in events:
                parsed=parse_us_event(event,games,observed)
                for r in parsed:r['raw_sha256']=digest(raw_path)
                rows.extend(parsed);matched+=len(parsed)
            coverage['polymarket_us']=dict(status='CATALOG_ONLY_CONTRACT_AND_DEPTH_REQUIRE_VERIFICATION',events=len(events),matched=matched,event_coverage=event_coverage)
    except Exception as exc:coverage['polymarket_us']=dict(status='UNAVAILABLE',error_type=type(exc).__name__)
    from .contract_reviews import record_supported
    record_supported(root,rows,games)
    write_json(path/'quotes.json',rows);store.publish(root,path,coverage=coverage,source_context_sha256=digest(cf/'manifest.json'),parser_sha256=digest(__file__),helper_sha256=digest(root/'scripts/game_research/kalshi_helpers.py'))
    if store.read(root,'forecasts')[0] is not None:
        from .journal import freeze_boards
        freeze_boards(root)
    return path


def quotes(root):
    p,m=store.read(root,'markets')
    rows=json.loads((p/'quotes.json').read_text()) if p else []
    from .contract_reviews import identity,review_index
    reviewed=review_index(root)
    for row in rows:row['contract_verified']=identity(row) in reviewed
    return rows,m
