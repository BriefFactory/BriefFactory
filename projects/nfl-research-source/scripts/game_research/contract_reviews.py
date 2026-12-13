"""Explicit immutable rule reviews tied to one captured contract and rule text."""
import hashlib
import json
from forecast_v2.evidence import now,write_json
from . import store

FIELDS=['venue','ticker','game_id','period','category','team_side','market_line','comparator','equality','rules_primary','rules_secondary']
FIELDS+=['contract_terms_sha256','contract_terms_url']


def identity(quote):
    return hashlib.sha256(json.dumps({k:quote.get(k) for k in FIELDS},sort_keys=True,default=str).encode()).hexdigest()


def record(root,quote,*,confirmed):
    if confirmed is not True or not quote.get('rules_primary'):raise ValueError('Review complete event, period, equality, overtime and cancellation rules first')
    key=identity(quote);p=store.folder(root,'contract-reviews')
    write_json(p/'review.json',dict(identity=key,quote={k:quote.get(k) for k in FIELDS},reviewed_at_utc=now(),
        confirmed=True,scope='Exact event, period, line, payout/equality, overtime, postponement/cancellation'))
    store.publish(root,p,identity=key)
    return key


def verified(root,quote):
    return identity(quote) in review_index(root)


def record_supported(root,quotes,games):
    from .contract_validation import supported
    known=review_index(root);games={g['game_id']:g for g in games};records=[]
    for q in quotes:
        key=identity(q)
        if key not in known and q.get('game_id') in games and supported(q,games[q['game_id']]):
            records.append(dict(identity=key,quote={k:q.get(k) for k in FIELDS},confirmed=True,reviewed_at_utc=now(),
                scope='Exact match to full-game templates and pinned official PDFs reviewed 2026-09-27',review_method='PINNED_TEMPLATE_V1'))
            known.add(key)
    if records:
        p=store.folder(root,'contract-reviews');write_json(p/'reviews.json',records);store.publish(root,p,review_count=len(records))


def review_index(root):
    keys=set()
    for p in (root/'data/game-research/contract-reviews').glob('*/review.json'):
        from forecast_v2.evidence import digest
        m=json.loads((p.parent/'manifest.json').read_text())
        if m['files'].get('review.json')!=digest(p):raise ValueError('Contract review changed')
        r=json.loads(p.read_text())
        if r.get('confirmed') is True and identity(r['quote'])==r.get('identity'):keys.add(r['identity'])
    for p in (root/'data/game-research/contract-reviews').glob('*/reviews.json'):
        from forecast_v2.evidence import digest
        m=json.loads((p.parent/'manifest.json').read_text())
        if m['files'].get('reviews.json')!=digest(p):raise ValueError('Contract reviews changed')
        for r in json.loads(p.read_text()):
            if r.get('confirmed') is True and identity(r['quote'])==r.get('identity'):keys.add(r['identity'])
    return keys
