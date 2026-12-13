"""Append-only research holds; forecasts and saved paper positions are untouched."""
import json
from .pipeline import read,new_folder,publish
from forecast_v2.evidence import now,write_json,digest


def current(root):
    folder,meta=read(root,'suggestion-holds')
    if folder is None:return [],None
    records=json.loads((folder/'holds.json').read_text())
    return [r for r in records if r['status']=='WITHHELD'],digest(folder/'manifest.json')


def record(root,code,position,stats,reason,evidence):
    folder,_=read(root,'suggestion-holds')
    records=json.loads((folder/'holds.json').read_text()) if folder else []
    records=[r for r in records if r['code']!=code]
    records.append(dict(code=code,position=position,stats=sorted(set(stats)),reason=reason,
        evidence=evidence,status='WITHHELD',created_at_utc=now(),
        release_requirement='Explicit reviewed repair and subgroup validation; a refresh alone cannot release this hold'))
    out=new_folder(root,'suggestion-holds');write_json(out/'holds.json',records)
    publish(root,out,dict(policy='RESEARCH_QUALITY_HOLD',promoted=False))
    return out


def reason(holds,position,stat):
    return '; '.join(r['reason'] for r in holds if r['position'] in {position,'*'} and (stat in r['stats'] or '*' in r['stats']))


def release(root,code,evidence):
    """Explicit reviewed release; retains the original hold and prior receipts."""
    if not evidence.get('reviewed') or not evidence.get('validation_manifest_sha256'):raise ValueError('Reviewed validation evidence required')
    folder,_=read(root,'suggestion-holds');records=json.loads((folder/'holds.json').read_text()) if folder else []
    found=False
    for r in records:
        if r['code']==code:r.update(status='RELEASED',released_at_utc=now(),release_evidence=evidence);found=True
    if not found:raise ValueError('Unknown hold')
    out=new_folder(root,'suggestion-holds');write_json(out/'holds.json',records);publish(root,out,dict(policy='RESEARCH_QUALITY_HOLD',promoted=False));return out
