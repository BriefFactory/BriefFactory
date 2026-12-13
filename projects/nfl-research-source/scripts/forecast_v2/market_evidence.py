"""Shared verified price-only reads; no model, book, policy or clock mutations."""
import json
from pathlib import Path,PureWindowsPath
import pandas as pd
from .evidence import digest


def read(root,reference=None,*,asof=None):
    root=Path(root).resolve();pointer=root/'data/market-evidence/latest.json'
    if reference is None:
        if not pointer.exists():return pd.DataFrame(),{},None
        reference=json.loads(pointer.read_text(encoding='utf-8'))
    relative=PureWindowsPath(reference['capture_dir'])
    if relative.drive or relative.root or '..' in relative.parts:raise ValueError('Market path escape')
    original=root.joinpath(*relative.parts)
    if original.is_symlink():raise ValueError('Market capture alias refused')
    folder=original.resolve();parent=(root/'data/market-evidence').resolve()
    if folder.parent!=parent:raise ValueError('Fixed market capture path required')
    manifest=folder/'manifest.json';pin=digest(manifest)
    if reference.get('manifest_sha256',pin)!=pin:raise ValueError('Market manifest changed')
    meta=json.loads(manifest.read_text(encoding='utf-8'))
    if meta.get('live_orders_armed') is not False:raise ValueError('Unsafe market publication')
    def check(name,expected):
        path=folder/name
        if Path(name).name!=name or '\\' in name or ':' in name or path.is_symlink() or path.stat().st_nlink!=1 or digest(path)!=expected:raise ValueError('Market evidence changed: '+name)
    check('quotes.parquet',meta['quotes_sha256'])
    for item in meta['raw_assets']:check(item['path'],item['sha256'])
    for name,expected in meta.get('fee_assets',{}).items():check(name,expected)
    if meta.get('kind')=='decision-price-v1':
        if meta.get('promotion_eligible') is not False or meta.get('fills_created')!=0:raise ValueError('Read-only price scope exceeded')
        for name,expected in meta['files'].items():check(name,expected)
        status=json.loads((folder/'side-status.json').read_text(encoding='utf-8'))
        if status.get('profit_claim') is not False or status.get('fills_created')!=0:raise ValueError('Price overlay cannot claim fills/profit')
    frame=pd.read_parquet(folder/'quotes.parquet')
    if meta.get('kind')=='decision-price-v1' and len(frame):
        from forecast_research.fees import taker
        clock=pd.Timestamp.now(tz='UTC') if asof is None else pd.Timestamp(asof)
        for i,q in enumerate(frame.to_dict('records')):
            stamp=pd.to_datetime(q.get('retrieved_at_utc'),utc=True,errors='coerce')
            for side in ['yes','no']:
                valid=bool(q.get(side+'_available')) and pd.notna(stamp) and clock-pd.Timedelta(minutes=5)<=stamp<=clock
                try:fee=taker(q,q.get(side+'_ask'),1) if valid else None
                except (ArithmeticError,ValueError,TypeError,KeyError):fee=None
                if fee is None:frame.at[i,side+'_ask']=None;frame.at[i,side+'_available']=False;frame.at[i,side+'_fee_per_contract']=None
    return frame,meta,dict(capture_dir=folder.relative_to(root).as_posix(),manifest_sha256=pin)
