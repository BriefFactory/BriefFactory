"""Read retrospective chat records, outside prospective paper-entry authority."""
import json
from pathlib import Path

from paper_experiments.core import digest


def read_chat_records(root):
    latest = {}
    base = Path(root) / 'data/paper-experiments/chat-reconstructions'
    for manifest in sorted(base.glob('*/manifest.json')):
        meta = json.loads(manifest.read_text(encoding='utf-8'))
        if (meta.get('complete') is not True or meta.get('live_orders_armed') is not False
                or meta.get('promotion_eligible') is not False
                or meta.get('record_type') != 'RECONSTRUCTED_CHAT_PAPER_PICKS'):
            raise ValueError('Chat paper-pick archive failed its research-only checks.')
        files = meta.get('files', {})
        if 'records.json' not in files:
            raise ValueError('Chat paper-pick archive is missing its records hash.')
        for name, expected in files.items():
            if Path(name).name != name or digest(manifest.parent / name) != expected:
                raise ValueError('Chat paper-pick archive failed checksum verification.')
        payload = json.loads((manifest.parent / 'records.json').read_text(encoding='utf-8'))
        if (payload.get('actual_fills') is not False or payload.get('promotion_eligible') is not False
                or payload.get('live_orders_armed') is not False):
            raise ValueError('Chat records cannot be treated as executed trades.')
        records = payload['records']
        if len({r['pick_id'] for r in records}) != len(records):
            raise ValueError('Duplicate picks in chat archive.')
        for row in records:
            if (row.get('actual_fill') is not False or row.get('promotion_eligible') is not False
                    or row.get('live_orders_armed') is not False):
                raise ValueError('Invalid trade authority in chat record.')
        latest[payload['date']] = [dict(r, date=payload['date'], reconstructed_at_utc=payload['recorded_at_utc']) for r in records]
    return [row for date in sorted(latest) for row in latest[date]]
