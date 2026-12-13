"""Immutable runs, actual observation timestamps, and content identities."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def identity(root, inputs=()):
    paths = sorted((root / 'scripts').rglob('*.py'))
    paths += [root / 'requirements-research.txt',root/'ops/paper-selection-policy.json']
    paths += list(inputs)
    inventory = {str(p.relative_to(root)).replace('\\', '/'): digest(p)
                 for p in paths if p.is_file() and '__pycache__' not in str(p)}
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest(), inventory


class RefreshBusy(RuntimeError):
    """Expected overlap with another refresh, not a failed forecast build."""


@contextmanager
def run_lock(root,scope='refresh'):
    if scope not in {'refresh','quotes'}:raise ValueError('Unsupported update lock scope')
    if (root/'data/football-research/operations/repair-maintenance.json').exists() and os.environ.get('LANE06_REPAIR_WORKER')!='1':
        raise RuntimeError('Model repair in progress; existing forecasts and paper history remain available. Automatic publication is temporarily held.')
    path = root / 'data/forecast-runs'/f'{scope}.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    # Kernel releases byte lock on process exit, including GUI cancellation.
    import msvcrt
    stream = path.open('a+b')
    acquired = False
    try:
        # Inspect size without reading the byte another process may have locked.
        if path.stat().st_size == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            import errno
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise
            raise RefreshBusy('Another Lane 06 '+scope+' update is running') from None
        acquired = True
        yield
    finally:
        try:
            if acquired:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            stream.close()


def publish(root, folder, manifest):
    manifest['files'] = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    manifest['complete'] = True
    manifest['live_orders_armed'] = False
    write_json(folder / 'manifest.json', manifest)
    write_json(root / 'data/forecast-runs/latest.json', {
        'run_dir': str(folder.relative_to(root)), 'manifest_sha256': digest(folder / 'manifest.json')})


def safe_artifact(folder, name):
    """One direct regular artifact, with platform-independent leaf validation."""
    folder = Path(folder).resolve()
    if not isinstance(name, str) or name in ('', '.', '..') or any(c in name for c in ('/', chr(92), ':', chr(0))):
        raise ValueError('Artifact must be a portable leaf name')
    path = folder / name
    if path.is_symlink() or path.resolve().parent != folder or not path.is_file():
        raise ValueError('Artifact alias or missing file')
    return path


def read_run(root):
    pointer = root / 'data/forecast-runs/latest.json'
    if not pointer.exists():
        return None, {}
    ptr = json.loads(pointer.read_text())
    folder = (root / ptr['run_dir']).resolve()
    if not folder.is_relative_to((root / 'data/forecast-runs').resolve()):
        raise ValueError('Invalid run path')
    safe_artifact(folder, 'manifest.json')
    if digest(folder / 'manifest.json') != ptr['manifest_sha256']:
        raise ValueError('Run manifest hash mismatch')
    manifest = json.loads((folder / 'manifest.json').read_text())
    if not manifest.get('complete') or manifest.get('live_orders_armed') is not False:
        raise ValueError('Incomplete or unsafe run')
    for name, expected in manifest['files'].items():
        if digest(safe_artifact(folder, name)) != expected:
            raise ValueError('Run artifact hash mismatch')
    return folder, manifest
