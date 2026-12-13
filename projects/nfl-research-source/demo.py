"""Generated workloads only; no source collection, fitted model or market call."""
import json
from pathlib import Path
import sys

def offline(event, args):
    if (event.startswith('socket.') and event != 'socket.gethostname') or event in (
            'subprocess.Popen', 'os.system', 'os.exec', 'os.spawn'):
        raise PermissionError('This example runs offline in one process')

sys.addaudithook(offline)
sys.path.insert(0, str(Path(__file__).resolve().parent/'scripts'))
import numpy as np
from forecast_research.allocation import balanced_shares
from forecast_research.evaluation import crps

def main():
    # Rows: active player, inactive player, unassigned OTHER workload.
    totals = np.array([0, 8, 12, 10])
    weights = np.array([[1., 1., 1., 0.], [0., 0., 0., 0.], [1., 1., 1., 1.]])
    shares = balanced_shares(weights, [6., 3., 0.], totals, 10., 2)
    rng = np.random.default_rng(606)
    counts = np.stack([rng.multinomial(int(n), shares[:, i]) for i, n in enumerate(totals)], axis=1)
    assert np.array_equal(counts.sum(axis=0), totals)
    assert not counts[1].any()
    result = dict(synthetic=True, live_orders_armed=False, team_counts=totals.tolist(),
        allocated_counts=counts.tolist(), count_conservation=True, inactive_player_count=0,
        illustrative_crps=crps([0., 2.], 1.),
        limitation='Generated example; no accuracy, trading or operational result is measured.')
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result

if __name__ == '__main__':
    main()
