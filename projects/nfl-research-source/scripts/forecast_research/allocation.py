"""Reconcile unconditional workload means with shared participation scenarios.

Balancing uses forecast means and simulated exposure only, never outcomes or
market prices. Zero exposure stays zero; team counts are conserved per draw.
"""
import numpy as np


def balanced_shares(weights, expected, totals, budget, residual_index):
    weights = np.asarray(weights, dtype=float).copy()
    expected = np.asarray(expected, dtype=float).copy()
    totals = np.asarray(totals, dtype=float)
    if (weights.ndim != 2 or expected.shape != (len(weights),)
            or totals.shape != (weights.shape[1],) or budget < 0
            or not np.isfinite(weights).all() or not np.isfinite(expected).all()
            or not np.isfinite(totals).all() or (weights < 0).any()
            or (expected < 0).any() or (totals < 0).any()):
        raise ValueError('Invalid workload allocation inputs')
    if not weights.shape[0] or not weights.shape[1] or not np.isfinite(budget):
        raise ValueError('Nonempty finite allocation population required')
    if isinstance(residual_index, (bool, np.bool_)) or not isinstance(residual_index, (int, np.integer)) or not 0 <= residual_index < len(weights):
        raise ValueError('Residual index must name one allocation row')
    residual = int(residual_index)
    expected[residual] = 0.
    # A zero-probability/inactive player cannot consume any of the team budget.
    supported = weights > 0
    expected[~supported.any(axis=1)] = 0.
    known = np.arange(len(weights)) != residual
    total_mean = float(totals.mean())
    target = expected / max(float(budget), 1e-12) * total_mean
    if target.sum() > total_mean and target.sum() > 0:
        target *= total_mean / target.sum()
    # Preserve unavoidable replacement work in all-absent scenarios. Individual
    # marginal capacity also bounds the work a rare participant can receive.
    capacity = (supported * totals).mean(axis=1)
    target = np.minimum(target, capacity)
    forced = float(totals[~supported[known].any(axis=0)].sum() / len(totals))
    if target.sum() > total_mean - forced and target.sum() > 0:
        target *= max(total_mean - forced, 0.) / target.sum()
    target[residual] = max(total_mean - target.sum(), 0.)
    weights[expected == 0] = 0.
    weights[residual] = 1. if target[residual] > 1e-12 else 0.
    # Iterative proportional fitting avoids the Jensen bias from normalizing
    # conditional means independently in every participation scenario.
    for _ in range(100):
        empty = weights.sum(axis=0) <= 0
        weights[residual, empty] = 1.
        weights /= weights.sum(axis=0)
        actual = (weights * totals).mean(axis=1)
        if np.max(np.abs(actual - target)) <= max(total_mean, 1.) * 1e-6:
            break
        factor = np.divide(target, actual, out=np.zeros_like(target), where=actual > 0)
        weights *= factor[:, None]
    empty = weights.sum(axis=0) <= 0
    weights[residual, empty] = 1.
    return weights / weights.sum(axis=0)
