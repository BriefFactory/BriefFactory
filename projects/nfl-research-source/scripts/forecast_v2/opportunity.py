"""Learn team opportunity budgets and allocate them across player forecasts."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BUDGETS={'attempts':('passing_yards','passing_tds','completions','interceptions'),
         'targets':('receiving_yards','receptions','receiving_tds'),
         'rushing_attempts':('rushing_yards','rushing_tds')}


class TeamBudgets:
    def fit(self,features):
        self.models={}
        for family in BUDGETS:
            rows=features.loc[(features.prop_family==family)&(features.season<=2023)]
            grouped=rows.groupby(['game_id','team']).agg(prior=('team_opportunity','first'),actual=('official_outcome','sum'))
            if len(grouped)>30:
                model=Ridge(alpha=100).fit(grouped[['prior']],grouped.actual)
                self.models[family]=model
        return self

    def predict(self,family,prior):
        model=self.models.get(family)
        if model is None: return max(float(prior),0)
        return max(float(model.predict(pd.DataFrame({'prior':[prior]}))[0]),0)


def coherent_challenger(predictions,features,budgets):
    """A separately named, evaluated challenger; raw models remain available."""
    work=predictions.loc[predictions.model.eq('opportunity')].copy()
    if work.empty: return work
    if 'team_opportunity' not in work:
        work=work.merge(features[['player_id','game_id','prop_family','team_opportunity']],
                        on=['player_id','game_id','prop_family'],how='left',validate='one_to_one')
    for (_game,_team),indexes in work.groupby(['game_id','team']).groups.items():
        for family,children in BUDGETS.items():
            ix=[i for i in indexes if work.at[i,'prop_family']==family]
            if not ix: continue
            prior=float(work.loc[ix,'team_opportunity'].mean())
            budget=budgets.predict(family,prior)
            predicted=work.loc[ix,'predicted_mean'].clip(lower=0)
            if predicted.sum()<=0: continue
            scale=budget/predicted.sum()
            work.loc[ix,'predicted_mean']=predicted*scale
            child_ix=[i for i in indexes if work.at[i,'prop_family'] in children]
            work.loc[child_ix,'predicted_mean']*=scale
        # Individual catch/completion probabilities cannot exceed one.
        for player,sub in work.loc[indexes].groupby('player_id'):
            for numerator,denominator in [('receptions','targets'),('completions','attempts')]:
                n=sub.loc[sub.prop_family==numerator]; d=sub.loc[sub.prop_family==denominator]
                if not n.empty and not d.empty:
                    work.loc[n.index,'predicted_mean']=np.minimum(n.predicted_mean,float(d.predicted_mean.iloc[0]))
    work['model']='opportunity_coherent'
    return work
