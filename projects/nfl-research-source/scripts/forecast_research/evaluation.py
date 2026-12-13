"""Separate forecast evidence from priced-policy evidence; neither grants live authority."""
import numpy as np
import pandas as pd

def crps(samples,actual):
    x=np.asarray(samples,float)
    if x.ndim != 1:raise ValueError('One-dimensional predictive samples required')
    x=np.sort(x);n=len(x)
    if x.ndim != 1 or not n or not np.isfinite(x).all() or not np.isfinite(float(actual)):raise ValueError('Invalid predictive samples or actual')
    return float(np.abs(x-float(actual)).mean()-np.sum((2*np.arange(1,n+1)-n-1)*x)/(n*n))

def holm(pvalues,alpha=.05):
    ordered=sorted(pvalues,key=pvalues.get);accepted={k:False for k in pvalues}
    for i,key in enumerate(ordered):
        if pvalues[key]>alpha/(len(ordered)-i):break
        accepted[key]=True
    return accepted

def latest_eligible(rows):
    """A late refresh cannot displace a timely frozen forecast in evaluation."""
    eligible=rows.loc[rows.prospective_valid.eq(True)]
    return eligible.sort_values('as_of_utc').drop_duplicates(
        ['player_id','game_id','prop_family','model_identity','profile'],keep='last')


def forecast_gate(evidence,identity):
    required=['prospective','complete_population','cutoffs_valid','calibration_pass','coverage_pass',
        'paired_improvement','multiplicity_pass','no_leakage','settlement_verified','distribution_checks_pass']
    blockers=[k for k in required if evidence.get(k) is not True]
    if evidence.get('model_identity')!=identity:blockers.append('model_identity_mismatch')
    if evidence.get('n_games',0)<100:blockers.append('fewer_than_100_games')
    if evidence.get('n_weeks',0)<8:blockers.append('fewer_than_8_weeks')
    return dict(eligible_for_forecast_promotion=not blockers,blockers=blockers,live_orders_armed=False)

def policy_gate(evidence,forecast_approved):
    blockers=[] if forecast_approved is True else ['forecast_not_approved']
    for k in ['frozen_policy','complete_candidate_universe','prospective_quotes','fresh_executable_prices',
              'exact_event_rules','fees_and_voids_verified','multiplicity_pass','settlement_verified']:
        if evidence.get(k) is not True:blockers.append(k)
    if evidence.get('settled_picks',0)<200:blockers.append('fewer_than_200_settled_picks')
    lower=evidence.get('game_cluster_roi_lower95')
    if lower is None or not np.isfinite(lower) or lower<=0:blockers.append('positive_roi_lower_bound_unproven')
    return dict(eligible_for_paper_policy_promotion=not blockers,blockers=blockers,live_orders_armed=False)

def cluster_pvalue(rows):
    """One-sided paired game-cluster sign randomization for the registered baseline comparison."""
    delta=(rows.predicted_mean-rows.official_outcome).abs()-(rows.baseline_mean-rows.official_outcome).abs()
    if rows.stat.iloc[0] in {'anytime_td','first_td','team_first_td'}:
        delta=(rows.predicted_mean-rows.official_outcome)**2-(rows.baseline_mean-rows.official_outcome)**2
    d=pd.DataFrame({'game':rows.game_id,'d':delta}).groupby('game').d.mean().to_numpy()
    if len(d)<2 or d.mean()>=0:return 1.
    rng=np.random.default_rng(606);null=(rng.choice([-1,1],size=(10000,len(d)))*d).mean(axis=1)
    return float((1+(null<=d.mean()).sum())/10001)

def validate_draws(rows,draws):
    from .models import STATS
    from .catalog import PROPS
    if not np.isfinite(draws).all():raise ValueError('Nonfinite simulated outcomes')
    for j,s in enumerate(STATS):
        if PROPS[s].kind=='count' and (np.any(draws[:,:,j]<0) or not np.allclose(draws[:,:,j],np.round(draws[:,:,j]))):raise ValueError('Invalid count support')
        if PROPS[s].kind=='binary' and not np.isin(draws[:,:,j],[0,1]).all():raise ValueError('Invalid binary support')
    for child,parent in [('completions','attempts'),('receptions','targets')]:
        if np.any(draws[:,:,STATS.index(child)]>draws[:,:,STATS.index(parent)]):raise ValueError('Incoherent opportunity counts')
    for td,longest in [('rushing_tds','longest_rush'),('receiving_tds','longest_reception')]:
        if np.any((draws[:,:,STATS.index(td)]>0)&(draws[:,:,STATS.index(longest)]<0)):raise ValueError('Negative scoring-play support')
    for keys,stat in [(['game_id','period'],'first_td'),(['game_id','team','period'],'team_first_td')]:
        for indexes in rows.reset_index(drop=True).groupby(keys).indices.values():
            if np.any(draws[indexes,:,STATS.index(stat)].sum(axis=0)>1):raise ValueError('Multiple first scorers')
    for stat,parents in [('scrimmage_yards',['rushing_yards','receiving_yards']),('passing_rushing_yards',['passing_yards','rushing_yards']),('total_tds',['passing_tds','rushing_tds','receiving_tds'])]:
        if not np.allclose(draws[:,:,STATS.index(stat)],sum(draws[:,:,STATS.index(s)] for s in parents)):raise ValueError('Incoherent combined statistic')
    return dict(finite=True,count_support=True,binary_support=True,opportunity_constraints=True,combined_identities=True,scoring_support=True,first_scorer_competition=True)
