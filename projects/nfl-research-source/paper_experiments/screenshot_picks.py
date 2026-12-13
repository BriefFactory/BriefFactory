"""User screenshot tickets, distinct from model picks and verified venue fills."""
import json
from pathlib import Path
import pandas as pd
from . import core


def read_picks(root):
    rows=[];seen=set()
    for path in sorted((Path(root)/'data/paper-experiments/screenshot-imports').glob('*/manifest.json')):
        if path.parent.name.startswith('.'):continue
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta.get('kind')!='USER_SCREENSHOT_PICKS_V1' or meta.get('complete') is not True:
            raise ValueError('Screenshot import is incomplete.')
        for flag in ('live_orders_armed','promotion_eligible'):
            if meta.get(flag) is not False:raise ValueError('Invalid screenshot authority.')
        if 'records.json' not in meta.get('files',{}):raise ValueError('Missing screenshot records hash.')
        for name,sha in meta['files'].items():
            if Path(name).name!=name or core.digest(path.parent/name)!=sha:raise ValueError('Screenshot evidence checksum mismatch.')
        payload=json.loads((path.parent/'records.json').read_text(encoding='utf-8'))
        for r in payload['records']:
            if any(r.get(k) is not False for k in ('actual_fill','live_orders_armed','promotion_eligible')):
                raise ValueError('Invalid screenshot trade authority.')
            if r['practice_id'] in seen:raise ValueError('Duplicate screenshot ticket.')
            seen.add(r['practice_id']);rows.append(dict(r,source_archive=str(path.parent)))
    return rows


def grade(entry,outcomes):
    from .practice import grade_pick
    if entry['ticket_type']=='single':return grade_pick(entry,outcomes)
    grades=[grade_pick(dict(leg,scenario_entry_price=None,stake_usd=0),outcomes) for leg in entry['legs']]
    states=[g['status'] for g in grades]
    status='PENDING' if 'PENDING' in states else 'REVIEW' if 'VOID' in states else 'LOSS' if 'LOSS' in states else 'WIN'
    return dict(status=status,actual=None,scenario_pnl=None,legs=grades,
        explanation='Combo: '+', '.join(f"{leg['display_name']}: {g['status']}" for leg,g in zip(entry['legs'],grades))+
        '. Final-stat tracking only; venue payouts and void treatment require separate evidence.')


def results(root):
    rows=read_picks(root)
    if not rows:return []
    from forecast_research.pipeline import read
    from forecast_research.settlement import labels
    folder,_=read(root,'context')
    outcomes=labels(root,folder) if folder else pd.DataFrame()
    return [dict(r,result=grade(r,outcomes)) for r in rows]
