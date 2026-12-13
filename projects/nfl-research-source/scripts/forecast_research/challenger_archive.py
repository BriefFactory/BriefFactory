"""Keep the exact registered experiment implementation after future code changes."""
import importlib.metadata
import json
from pathlib import Path
from forecast_v2.evidence import digest,write_json,now


def archive(root,development):
    root=Path(root).resolve();development=Path(development).resolve()
    if not development.is_relative_to(root/'data/football-research/challenger-development'):
        raise ValueError('Only a Lane 06 challenger experiment can be archived')
    registration=development/'registration.json'
    policy=json.loads(registration.read_text());inventory=policy['source_recipe']
    target=root/'data/football-research/challenger-recipes'/digest(registration)[:16]
    if target.exists():
        for relative,sha in inventory.items():
            p=(target/relative).resolve()
            if not p.is_relative_to(target) or digest(p)!=sha:raise ValueError('Existing source archive is incomplete or changed')
        return target
    contents={}
    for relative,sha in inventory.items():
        p=(root/relative).resolve()
        if not p.is_relative_to(root/'scripts/forecast_research') or p.suffix!='.py':raise ValueError('Unexpected recipe path')
        if digest(p)!=sha:raise ValueError('Registered code changed before source archiving')
        contents[relative]=p.read_bytes()
    for relative,data in contents.items():
        p=target/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    versions={name:importlib.metadata.version(name) for name in ['catboost','pandas','numpy','scikit-learn']}
    write_json(target/'receipt.json',dict(registration=str(development.relative_to(root)),
        registration_sha256=digest(registration),source_hashes=inventory,version=policy['version'],
        packages=versions,verified=True,archived_at_utc=now(),live_orders_armed=False))
    return target
