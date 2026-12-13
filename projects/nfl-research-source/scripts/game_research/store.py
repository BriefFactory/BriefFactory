"""Immutable publications and validated latest pointers, isolated from legacy evidence."""
import hashlib
import json
import uuid
from pathlib import Path
from forecast_v2.evidence import now, digest, write_json


def folder(root, kind):
    p = Path(root)/'data/game-research'/kind/(now().replace(':', '').replace('+', '_')+'-'+uuid.uuid4().hex[:8])
    p.mkdir(parents=True)
    return p


def publish(root, path, **metadata):
    meta = dict(metadata, created_at_utc=now(), live_orders_armed=False, promoted=False,
                files={p.name:digest(p) for p in path.iterdir() if p.is_file()})
    write_json(path/'manifest.json', meta)
    write_json(path.parent/'latest.json', dict(path=path.relative_to(root).as_posix(), sha256=digest(path/'manifest.json')))
    return meta


def read(root, kind):
    base = Path(root)/'data/game-research'/kind
    pointer = base/'latest.json'
    if not pointer.exists(): return None, {}
    ref = json.loads(pointer.read_text())
    path = (Path(root)/ref['path']).resolve()
    from forecast_v2.evidence import safe_artifact
    if not path.is_relative_to(base.resolve()):raise ValueError('Invalid game publication path')
    safe_artifact(path, 'manifest.json')
    if digest(path/'manifest.json') != ref['sha256']:
        raise ValueError('Game publication identity changed')
    meta = json.loads((path/'manifest.json').read_text())
    if meta.get('live_orders_armed') is not False or meta.get('promoted') is not False:
        raise ValueError('Game research authority must remain paper-only')
    for name, sha in meta['files'].items():
        if digest(safe_artifact(path,name)) != sha: raise ValueError('Game evidence changed')
    return path, meta


def recipe(root):
    names = ['features.py', 'models.py','quarterbacks.py','score_distribution.py']
    files = {n:digest(Path(root)/'scripts/game_research'/n) for n in names}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
