"""Fail-closed matching of explicitly reviewed Kalshi full-game rule templates.

The PDF digests below were reviewed on 2026-09-27. A new document, wording,
period or operator requires a new review. Venue cash settlement remains required.
"""
import json
import re
import pandas as pd
from forecast_v2.evidence import digest
from .kalshi_helpers import team_aliases,kalshi_event_date

DOCUMENTS={
    'KXNFLGAME':('FOOTBALLGAMEWIN.pdf','19578b71cd63da63cc2894c60542ef06bb5de56b9366add56f07cee645cfca4b'),
    'KXNFLSPREAD':('FOOTBALLSPREAD.pdf','1daaea87a853adcb485bdb80fb8bd5c5fa7c831d8e237f7446bc16ea43705f5a'),
    'KXNFLTOTAL':('FOOTBALLTOTALS.pdf','84be6b2cc3a16e1c3997824a6ec1ebac878a76f98609318cc223e67a6ace1572'),
}
DISCLAIMER='Kalshi is not affiliated, associated, authorized, endorsed by, or in any way officially connected with the Governing League. All trademarks, logos, and brand names are the property of their respective owners.'
SUMMARY='Full game including overtime. Postponement/completion and abandoned-game rules can cause fair-value settlement; exact final venue payout is required. Full-game winner ties pay $0.50 to each side.'


def terms(folder,series,fetch):
    try:
        metadata=json.loads((folder/(series+'-fee-series.json')).read_text())['series']
        name,expected=DOCUMENTS[series];url='https://assets.kalshi.com/contract_terms/'+name
        if metadata.get('ticker')!=series or metadata.get('contract_terms_url')!=url:raise ValueError('Contract document URL changed')
        p=folder/(series+'-contract-terms.pdf');p.write_bytes(fetch(url))
        if digest(p)!=expected:raise ValueError('Contract document version requires review')
        return dict(contract_terms_sha256=expected,contract_terms_url=url,contract_terms_summary=SUMMARY)
    except Exception as exc:return dict(contract_review_reason=str(exc) if isinstance(exc,ValueError) else type(exc).__name__)


def clean(text):return re.sub(r'\s+',' ',str(text)).strip()


def named(abbr,text):
    aliases=team_aliases(abbr)
    # Exact aliases or exact abbreviation + nickname, never substring matching.
    names=set(aliases)|{a+' '+b for a in aliases for b in aliases}
    return clean(text).lower() in {clean(n).lower() for n in names}


def supported(q,g):
    series=q.get('event_ticker','').split('-')[0]
    if series not in DOCUMENTS or q.get('venue')!='kalshi' or q.get('period')!='game':return False
    if q.get('contract_terms_sha256')!=DOCUMENTS[series][1] or q.get('contract_terms_url')!='https://assets.kalshi.com/contract_terms/'+DOCUMENTS[series][0]:return False
    if q.get('game_id')!=g['game_id'] or q.get('category')!={'KXNFLGAME':'winner','KXNFLSPREAD':'spread','KXNFLTOTAL':'total'}[series]:return False
    if not q.get('ticker','').startswith(q['event_ticker']+'-') or q.get('comparator')!='over':return False
    day=pd.Timestamp(g['kickoff_utc']).tz_convert('America/New_York').date()
    if kalshi_event_date(q['event_ticker'])!=day:return False
    away_codes=[a for a in team_aliases(g['away_team']) if re.fullmatch('[A-Z]{2,3}',a)]
    home_codes=[a for a in team_aliases(g['home_team']) if re.fullmatch('[A-Z]{2,3}',a)]
    prefix=series+'-'+day.strftime('%y%b%d').upper()
    if q['event_ticker'] not in {prefix+a+h for a in away_codes for h in home_codes}:return False
    date=day.strftime('%b ')+str(day.day)+day.strftime(', %Y')
    ending=r' Pro Football game originally scheduled for '+re.escape(date)+r', then the market resolves to Yes\.'
    primary=clean(q.get('rules_primary',''));secondary=clean(q.get('rules_secondary',''))
    category=q['category'];selected=g.get(q.get('team_side','')+'_team')
    if not selected:return False
    if category=='winner':
        match=re.fullmatch(r'If (.+?) wins the (.+?) vs (.+?)'+ending,primary)
        if not match or q.get('equality')!='half' or float(q['market_line'])!=0 or not named(selected,match[1]):return False
        away,home=match[2],match[3]
        expected=f'The following market refers to the team who wins the {away} vs {home} Pro Football game originally scheduled for {date}. If the game ends in a tie, the market will resolve to $0.50 for each team. If the game is postponed but begins within 48 hours from its originally scheduled start time, the market will remain open and resolve based on the official final result. If the game is not started within 48 hours, the market will resolve to a fair price. '+DISCLAIMER
        if secondary!=expected:return False
    else:
        if q.get('equality')!='no' or secondary!=DISCLAIMER:return False
        if category=='spread':
            match=re.fullmatch(r'If (.+?) wins by more than (\d+\.5) points in the (.+?) vs (.+?)'+ending,primary)
            if not match or not named(selected,match[1]) or float(match[2])!=float(q['market_line']):return False
            away,home=match[3],match[4]
        else:
            match=re.fullmatch(r'If (.+?) and (.+?) collectively score more than (\d+\.5) points in the (.+?) vs (.+?)'+ending,primary)
            if not match or float(match[3])!=float(q['market_line']):return False
            away,home=match[4],match[5]
            if not named(g['away_team'],match[1]) or not named(g['home_team'],match[2]):return False
    return named(g['away_team'],away) and named(g['home_team'],home)
