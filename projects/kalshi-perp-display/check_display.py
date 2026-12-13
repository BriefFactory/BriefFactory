"""Synthetic formatting/import boundary only; no ledger, policy or replay."""
import sys
from perp_comparisons import desktop

assert 'perp_comparisons.runtime' not in sys.modules
assert 'perp_comparisons.ledger' not in sys.modules
for value in (None, True, False, {}, [], 'NaN', 'Infinity', '-Infinity', 'bad'):
    assert desktop.money(value) == 'unavailable', repr(value)
assert desktop.money('12.5') == '$12.50'
assert desktop.money('-2') == '$-2.00'
assert desktop.plain('funding_unknown').startswith('Funding information is unavailable.')
assert desktop.DEFAULT_RUN.parent == desktop.ROOT
assert desktop.COVERAGE_RUN.parent == desktop.ROOT
assert desktop.SCREEN.parent == desktop.ROOT
print('PASS: display import excludes runtime/ledger; malformed values unavailable; sample-only defaults. No GUI, payoff or replay.')
