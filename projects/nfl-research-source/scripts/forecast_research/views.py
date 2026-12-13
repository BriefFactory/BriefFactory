"""Period-specific descriptive research, separate from frozen fitting code."""
import json
import pandas as pd
from forecast_v2.evidence import digest
from .pipeline import read,new_folder,publish
from .sources import read_asset
from .context import zones
from .catalog import PERIODS

def build(root):
    cf,cm=read(root,'context')
    if cf is None:raise ValueError('Build football context first')
    existing,meta=read(root,'views')
    if existing and meta.get('context_manifest_sha256')==digest(cf/'manifest.json'):return existing
    folder=new_folder(root,'views');health=json.loads((cf/'source-health.json').read_text());frames=[]
    for season,sources in sorted(health.items()):
        pbp=read_asset(root,sources['assets']['pbp'])
        for period,quarters in PERIODS.items():
            selected=pbp if period=='game' else pbp.loc[pbp.qtr.isin(quarters)]
            frame=zones(selected);frame['period']=period;frames.append(frame)
        del selected,pbp
    pd.concat(frames,ignore_index=True).to_parquet(folder/'zones.parquet',index=False)
    publish(root,folder,dict(context_manifest_sha256=digest(cf/'manifest.json'),source_inventory=cm['source_inventory']))
    return folder
