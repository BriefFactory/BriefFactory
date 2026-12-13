"""Paired populations, proper probability scores and game-cluster uncertainty."""
import numpy as np
import pandas as pd
from .features import BINARY


def metrics(actual, prediction, binary=False):
    actual = np.asarray(actual,float); prediction = np.asarray(prediction,float)
    if actual.ndim != 1 or prediction.shape != actual.shape or not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError('Aligned finite one-dimensional actual/prediction arrays required')
    if binary and (not np.isin(actual, [0, 1]).all() or ((prediction < 0) | (prediction > 1)).any()):
        raise ValueError('Binary labels and probabilities must lie in support')
    if len(actual)==0:
        return {'n':0}
    error = prediction-actual
    result = {'n':len(actual),'mae':float(np.abs(error).mean()),
              'rmse':float(np.sqrt(np.mean(error**2))),'bias':float(error.mean()),
              'absolute_error_p90':float(np.quantile(np.abs(error),.9)),
              'absolute_error_p95':float(np.quantile(np.abs(error),.95)),
              'maximum_absolute_error':float(np.max(np.abs(error)))}
    if binary:
        p = np.clip(prediction,1e-8,1-1e-8)
        result.update(brier=float(np.mean(error**2)),
                      log_loss=float(-np.mean(actual*np.log(p)+(1-actual)*np.log1p(-p))))
        bins = []
        for lo in np.arange(0,1,.1):
            mask = (prediction>=lo)&(prediction<(lo+.1 if lo<.9 else 1.01))
            if mask.any():
                bins.append({'n':int(mask.sum()),'predicted':float(prediction[mask].mean()),
                             'actual':float(actual[mask].mean())})
        result['reliability'] = bins
        result['ece'] = sum(b['n']*abs(b['predicted']-b['actual']) for b in bins)/len(actual)
    return result


def paired_comparison(rows, challenger, baseline, binary=False, seed=606):
    y = rows.official_outcome.to_numpy(float)
    challenger = np.asarray(challenger, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    if rows.empty or rows.game_id.isna().any():
        raise ValueError('Nonempty identified paired game population required')
    metrics(y, challenger, binary)
    metrics(y, baseline, binary)
    loss_c = (challenger-y)**2 if binary else np.abs(challenger-y)
    loss_b = (baseline-y)**2 if binary else np.abs(baseline-y)
    grouped = pd.DataFrame({'game':rows.game_id.to_numpy(),'delta':loss_c-loss_b}).groupby('game').delta.agg(['sum','count'])
    rng = np.random.default_rng(seed)
    sums = grouped['sum'].to_numpy(); counts = grouped['count'].to_numpy()
    indexes = rng.integers(0,len(grouped),size=(1000,len(grouped)))
    boot = sums[indexes].sum(axis=1)/counts[indexes].sum(axis=1)
    return {'mean_loss_delta':float((loss_c-loss_b).mean()),
            'cluster_95_ci':[float(v) for v in np.quantile(boot,[.025,.975])],
            'n_games':len(grouped),'paired_n':len(rows)}


def evaluate_family(rows, model):
    if rows.empty or rows.kickoff_utc.min()<=pd.Timestamp(model.calibration_end):
        raise ValueError('Evaluation overlaps fitting or calibration')
    predictions = model.predict(rows)
    result = {'train_end':model.train_end,'calibration_end':model.calibration_end,
              'evaluation_start':rows.kickoff_utc.min().isoformat(),
              'evidence_class':'DEVELOPMENTAL_REPLAY','promoted':False,
              'reason':'2025 already inspected; prospective validation required',
              'population':'observed player-game labels; not complete pregame roster population',
              'models':{}}
    binary = model.family in BINARY
    for name,pred in predictions.items():
        score = metrics(rows.official_outcome,pred,binary)
        score['vs_baseline'] = paired_comparison(rows,pred,predictions['baseline'],binary)
        score['slices'] = {}
        for label, mask in [('new_or_sparse',rows.prior_n<5),('established',rows.prior_n>=5)]:
            score['slices'][label] = metrics(rows.loc[mask,'official_outcome'],pred[mask],binary)
        for position,indexes in rows.reset_index(drop=True).groupby('position').indices.items():
            score['slices']['position:'+str(position)]=metrics(rows.iloc[indexes].official_outcome,pred[indexes],binary)
        from .distributions import prediction_interval
        intervals=np.array([prediction_interval(model.family,float(mu),model.variance[name],
            getattr(model,'distributions',{}).get(name)) for mu in pred])
        score['interval_80_coverage']=float(np.mean((rows.official_outcome>=intervals[:,0])&(rows.official_outcome<=intervals[:,1])))
        score['interval_80_mean_width']=float(np.mean(intervals[:,1]-intervals[:,0]))
        score['calibration_blocks']=model.calibration_blocks
        score['residual_correlation']=model.residual_correlation.get(name,{})
        if name=='opportunity': score['opportunity_decomposition']=model.opportunity_diagnostics
        result['models'][name] = score
    return result, predictions


def promotion_gate(evidence, expected_identity):
    """All mandatory evidence must refer to this exact source/data/model identity."""
    required = ('prospective','complete_population','cutoffs_valid','quotes_valid','rules_verified',
                'calibration_pass','paired_improvement','coverage_pass','no_leakage','settlement_verified')
    reasons = [key for key in required if evidence.get(key) is not True]
    if evidence.get('model_identity') != expected_identity:
        reasons.append('model_identity_mismatch')
    if evidence.get('n_games',0)<100 or evidence.get('n_weeks',0)<8:
        reasons.append('insufficient_independent_games_or_weeks')
    return {'promoted':not reasons,'blockers':reasons,'live_orders_armed':False}
