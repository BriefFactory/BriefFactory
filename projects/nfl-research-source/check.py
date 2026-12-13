"""One small offline check suite for the published example and changed boundaries."""
import ast
import contextlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'scripts'))
import demo
import numpy as np
import pandas as pd
from forecast_research.allocation import balanced_shares
from forecast_research.evaluation import crps
from forecast_v2.evaluation import metrics, paired_comparison
from forecast_v2.evidence import publish, read_run, safe_artifact, digest, write_json
from game_research import store

checks = []
skips = []
def require_error(label, fn):
    try:
        fn()
    except ValueError:
        checks.append(label)
    else:
        raise AssertionError(label+' accepted invalid input')

with contextlib.redirect_stdout(io.StringIO()):
    result = demo.main()
assert result['count_conservation'] and result['illustrative_crps'] == .5
checks.append('synthetic demo conserves team counts and excludes inactive player')
w = np.ones((2, 2)); before = w.copy()
s = balanced_shares(w, [1., 0.], [0., 2.], 2., 1)
assert np.allclose(s.sum(axis=0), 1) and np.array_equal(w, before)
checks.append('allocation preserves inputs and normalized shares including zero-count draw')
for index in [-1, 2, .5, True]:
    require_error('invalid residual index '+str(index), lambda index=index: balanced_shares(w, [1.,0.], [1.,2.], 2., index))
require_error('nonfinite budget', lambda: balanced_shares(w, [1.,0.], [1.,2.], float('nan'), 1))
require_error('empty draw population', lambda: balanced_shares(np.ones((2,0)), [1.,0.], [], 2., 1))
for sample, actual in [(1., 1.), ([[0.,2.]], 1.), ([0.,2.], float('nan')), ([], 1.)]:
    require_error('CRPS invalid shape/value '+repr(sample), lambda sample=sample,actual=actual: crps(sample, actual))
assert metrics([0,1], [.25,.75], True)['brier'] == .0625
assert metrics([], []) == {'n':0}
for y,p,binary in [([1,2], [[1],[2]],False), ([1], [float('nan')],False), ([2],[.5],True), ([1],[1.1],True)]:
    require_error('metric shape/finite/support '+repr(y)+repr(p), lambda y=y,p=p,binary=binary: metrics(y,p,binary))
rows = pd.DataFrame({'official_outcome':[1.,3.], 'game_id':['a','b']})
paired = paired_comparison(rows, [1.,3.], [2.,2.])
assert paired['mean_loss_delta'] == -1 and paired['paired_n'] == 2
checks.append('paired comparison uses aligned games')
require_error('empty paired population', lambda: paired_comparison(rows.iloc[:0], [], []))
require_error('missing paired game', lambda: paired_comparison(rows.assign(game_id=None), [1.,3.], [2.,2.]))

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    folder = root/'data/forecast-runs/synthetic'; folder.mkdir(parents=True)
    (folder/'scores.json').write_text('{}', encoding='utf-8')
    publish(root, folder, {'synthetic':True})
    assert read_run(root)[0] == folder.resolve()
    checks.append('forecast manifest roundtrip')
    for name in ['../scores.json', '..\\scores.json', '/scores.json', 'C:scores.json', '']:
        require_error('artifact leaf '+repr(name), lambda name=name: safe_artifact(folder,name))
    (folder/'scores.json').write_text('changed', encoding='utf-8')
    require_error('artifact hash drift', lambda: read_run(root))
    publish(root, folder, {'synthetic':True})
    manifest = json.loads((folder/'manifest.json').read_text())
    manifest['files'] = {'../escape':digest(folder/'scores.json')}
    write_json(folder/'manifest.json', manifest)
    write_json(root/'data/forecast-runs/latest.json', {'run_dir':str(folder.relative_to(root)), 'manifest_sha256':digest(folder/'manifest.json')})
    require_error('reader rejects traversal even with matching manifest hash', lambda: read_run(root))
    try:
        (folder/'alias.json').symlink_to(folder/'scores.json')
    except OSError as exc:
        skips.append('symlink creation unavailable: '+type(exc).__name__)
    else:
        require_error('symlink artifact', lambda: safe_artifact(folder,'alias.json'))
        (folder/'alias.json').unlink()
        (folder/'manifest.json').unlink()
        (folder/'manifest.json').symlink_to(folder/'scores.json')
        require_error('reader rejects manifest symlink before hashing', lambda: read_run(root))
    game = store.folder(root, 'synthetic')
    (game/'scores.json').write_text('{}', encoding='utf-8')
    store.publish(root, game, synthetic=True)
    assert store.read(root, 'synthetic')[0] == game.resolve()
    write_json(game.parent/'latest.json', dict(path='../outside', sha256=''))
    require_error('game reader root escape', lambda: store.read(root, 'synthetic'))

python_files = sorted(ROOT.glob('*.py'))
for directory in ['scripts', 'gui', 'gui_desktop', 'paper_experiments']:
    python_files.extend(sorted((ROOT/directory).rglob('*.py')))
guarded = []
for path in python_files:
    source = path.read_text(encoding='utf-8')
    compile(source, str(path), 'exec')
    if 'Operational entrypoint is disabled in this public export.' in source:
        # The check itself contains this message; only original source is guarded.
        if path.parent == ROOT:
            continue
        try:
            runpy.run_path(str(path), run_name='__main__')
        except SystemExit as exc:
            assert str(exc).startswith('Operational entrypoint is disabled')
        else:
            raise AssertionError(str(path)+' did not fail closed')
        guarded.append(path.relative_to(ROOT).as_posix())
checks.append('all published Python compiles; every disabled operational entrypoint refuses execution')
try:
    import socket
    socket.socket()
except PermissionError:
    checks.append('network audit hook refuses socket creation')
else:
    raise AssertionError('network audit hook missing')
print(json.dumps(dict(status='PASS', synthetic=True, checks=checks, skips=skips,
    python_files=len(python_files), disabled_entrypoints_checked=len(guarded),
    numpy_version=np.__version__, pandas_version=pd.__version__, python=sys.version,
    live_orders_armed=False), sort_keys=True))
