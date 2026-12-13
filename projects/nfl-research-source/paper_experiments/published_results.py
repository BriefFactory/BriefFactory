"""Read-only private result snapshots; never replace a journal or account archive."""
import hashlib
import json
from pathlib import Path,PureWindowsPath


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(root,component):
    root=Path(root).resolve();pointer=root/'data/paper-results/latest.json'
    if not pointer.exists():return None
    ref=json.loads(pointer.read_text());parts=PureWindowsPath(ref['path'])
    if parts.drive or parts.root or '..' in parts.parts:raise ValueError('Paper result path escape')
    folder=root.joinpath(*parts.parts)
    if folder.parent!=(root/'data/paper-results') or folder.is_symlink() or (folder/'manifest.json').is_symlink() or sha(folder/'manifest.json')!=ref['sha256']:raise ValueError('Paper result pointer drift')
    meta=json.loads((folder/'manifest.json').read_text())
    if meta.get('kind')!='PAPER_RESULTS_ONLY_V1' or meta.get('live_orders_armed') is not False or meta.get('promotion_eligible') is not False:raise ValueError('Paper result authority invalid')
    for name,pin in meta['files'].items():
        p=folder/name
        if Path(name).name!=name or '\\' in name or p.is_symlink() or p.stat().st_nlink!=1 or sha(p)!=pin:raise ValueError('Paper result bytes changed')
    value=json.loads((folder/'snapshots.json').read_text())[component]
    if value.get('live_orders_armed') is not False or value.get('promotion_eligible') is not False:raise ValueError('Component authority invalid')
    if component=='shadow' and value.get('linux_future_lineage') is not None:
        from paper_experiments.shadow_summary import validate
        validate(value['linux_future_lineage'])
    if component=='shadow' and value.get('linux_future_grades') is not None:
        from paper_experiments.shadow_grades import validate
        validate(value['linux_future_grades'])
    if component=='practice':
        for row in value.get('rows',[]):
            if any(row.get(k) is not False for k in ['actual_fill','promotion_eligible','live_orders_armed']):raise ValueError('Actual trade cannot enter paper results')
        local={p.relative_to(root).as_posix():sha(p) for base in ['data/paper-experiments','data/game-research/picks'] for p in (root/base).rglob('*') if p.is_file() and p.name!='write.lock'}
        value['source_ledger_matches']=bool(value.get('completed_at_utc')) and value.get('source_ledger')==local
    elif value['status']=='NOT_RUN' and not (component=='shadow' and value.get('linux_future_lineage')):return None
    return value
