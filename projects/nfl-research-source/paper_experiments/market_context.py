"""Verified price-only overlays. Forecast publications are never rewritten."""
import json
from dataclasses import replace
from pathlib import Path
import pandas as pd
from . import core


def with_prices(root, context, reference=None):
    root = Path(root).resolve()
    pointer = root/'data/market-evidence/latest.json'
    if reference is None:
        if not pointer.exists():
            return context
        reference = json.loads(pointer.read_text(encoding='utf-8'))
    folder = (root/reference['capture_dir']).resolve()
    if not folder.is_relative_to(root/'data/market-evidence'):
        raise ValueError('Price evidence must stay inside the market archive.')
    manifest_hash = core.digest(folder/'manifest.json')
    if reference.get('manifest_sha256', manifest_hash) != manifest_hash:
        raise ValueError('Price evidence failed its manifest check.')
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('live_orders_armed') is not False or core.digest(folder/'quotes.parquet') != manifest['quotes_sha256']:
        raise ValueError('Price evidence failed verification.')
    for asset in manifest['raw_assets']:
        path = (folder/asset['path']).resolve()
        if not path.is_relative_to(folder) or core.digest(path) != asset['sha256']:
            raise ValueError('Raw market evidence failed verification.')
    quotes = pd.read_parquet(folder/'quotes.parquet')
    result = replace(context, quotes=quotes)
    result.market_capture = {'capture_dir':str(folder.relative_to(root)), 'manifest_sha256':manifest_hash}
    return result


def load_context(root):
    return with_prices(root, core.load_context(root))
