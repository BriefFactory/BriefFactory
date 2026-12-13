"""Append audit findings without editing a forecast or pretending a failed run never existed."""
import json
from pathlib import Path
from forecast_v2.evidence import digest,write_json,now
from .pipeline import new_folder,publish

def reason(root,folder):
    for p in (Path(root)/'data/football-research/invalidations').glob('*/finding.json'):
        m=json.loads((p.parent/'manifest.json').read_text())
        if m.get('complete') is not True or m['files'].get('finding.json')!=digest(p):raise ValueError('Invalidation evidence changed')
        r=json.loads(p.read_text())
        if r['forecast_run']==folder.name:return r['reason']
    return None

def invalidate(root,forecast_folder,explanation):
    folder=new_folder(root,'invalidations')
    write_json(folder/'finding.json',dict(forecast_run=forecast_folder.name,forecast_manifest_sha256=digest(forecast_folder/'manifest.json'),
        reason=explanation,observed_at_utc=now(),evidence_eligible=False))
    publish(root,folder,dict(kind='ENGINEERING_INVALIDATION',live_orders_armed=False))
    return folder
