"""Actual-to-date plus remaining schedule simulation; never a survivorship filter."""
import numpy as np
import pandas as pd


def remaining_season(forecasts, history, games, season, asof, simulations=2000, seed=606):
    rng = np.random.default_rng(seed)
    output = []
    team_shocks = {}
    if forecasts.empty:
        return pd.DataFrame()
    actual = history.loc[(history.season==season)&(pd.to_datetime(history.kickoff_utc,utc=True)<pd.Timestamp(asof))]
    actuals = actual.groupby(['player_id','prop_family']).official_outcome.sum().to_dict()
    remaining = games.loc[(games.season==season)&(pd.to_datetime(games.kickoff_utc,utc=True)>pd.Timestamp(asof))].groupby('team').game_id.nunique().to_dict()
    for row in forecasts.to_dict('records'):
        fam = row['prop_family']
        if fam in {'first_td','team_first_td','anytime_td','longest_reception','longest_rush'}:
            continue
        n = remaining.get(row['team'],0)
        # Role/availability scenarios are research sensitivities until fit on archived statuses.
        for role_probability in (.65,.85,1.0):
            active = rng.binomial(n,role_probability,size=simulations)
            mean = float(row['predicted_mean']); variance = float(row['predictive_variance'])
            key=(row['model'],row['team'],role_probability)
            if key not in team_shocks:
                team_shocks[key]=rng.normal(size=simulations)
            # Explicit sensitivity assumption, not a fitted claim of correlation.
            noise=.5*team_shocks[key]+np.sqrt(.75)*rng.normal(size=simulations)
            draws = active*mean+np.sqrt(active*max(variance,0))*noise
            total_so_far = float(actuals.get((row['player_id'],fam),0))
            draws = total_so_far+np.maximum(draws,0)
            output.append({**{k:row[k] for k in ['player_id','prop_family','team','model']},
                'season':season,'actual_to_date':total_so_far,'remaining_games':n,
                'availability_scenario':role_probability,'projected_total':float(draws.mean()),
                'team_correlation_sensitivity':.25,
                'p10':float(np.quantile(draws,.1)),'p50':float(np.quantile(draws,.5)),
                'p90':float(np.quantile(draws,.9)), 'status':'CHALLENGER_SCENARIO_NOT_PROMOTED'})
    return pd.DataFrame(output)


def season_grade(predictions, actuals):
    # Keep every frozen candidate, including retirees/injuries/zero-game seasons.
    merged = predictions.merge(actuals,on=['player_id','prop_family','season'],how='left',validate='many_to_one')
    merged['grade_status'] = np.where(merged.official_outcome.notna(),'OBSERVED','OUTCOME_MISSING_REQUIRES_CONFIRMATION')
    merged['absolute_error'] = (merged.projected_total-merged.official_outcome).abs()
    return merged
