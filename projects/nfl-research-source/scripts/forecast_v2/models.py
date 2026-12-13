"""Chronologically fitted baseline, shrinkage, opportunity, CatBoost and ensemble."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from .features import FEATURES, BINARY, COUNTS, OPPORTUNITIES, matrix

NAMES = ('baseline','learned_shrinkage','opportunity','catboost','ensemble')


class FamilyModels:
    def __init__(self, family):
        self.family = family
        self.binary = family in BINARY
        self.residuals = {}
        self.variance = {}
        self.calibrators = {}
        self.distributions = {}

    def fit(self, train, calibration):
        if train.empty or calibration.empty or train.kickoff_utc.max()>=calibration.kickoff_utc.min():
            raise ValueError('Training and calibration must be separate chronological blocks')
        x = matrix(train); y = train.official_outcome.to_numpy(float)
        self.train_end = train.kickoff_utc.max().isoformat()
        self.calibration_end = calibration.kickoff_utc.max().isoformat()
        self.n_train = len(train); self.n_calibration = len(calibration)
        self.other_probability = .1
        if self.family in {'first_td','team_first_td'}:
            groups = ['game_id','team'] if self.family=='team_first_td' else ['game_id']
            self.other_probability = float(train.groupby(groups).official_outcome.max().eq(0).mean())
        # Effective-sample shrinkage coefficient is fitted only on training labels.
        player = train.career_mean.to_numpy() if self.binary else train.recent_mean.to_numpy()
        delta = player-train.league_mean.to_numpy()
        self.weight = float(np.clip(np.dot(y-train.league_mean,delta)/(np.dot(delta,delta)+1e-8),0,1))
        numeric = [c for c in FEATURES if c!='position']
        prep = ColumnTransformer([('numeric',StandardScaler(),numeric),
                                  ('position',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['position'])])
        # Opportunity challenger estimates volume and smoothed efficiency separately for yardage.
        self.opportunity_product = self.family in OPPORTUNITIES and not self.binary
        estimator = LogisticRegression(C=.1,max_iter=300) if self.binary and len(np.unique(y))>1 else Ridge(alpha=100)
        self.linear = make_pipeline(prep,estimator)
        target = y
        if self.opportunity_product:
            target = train.target_opportunity.to_numpy(float)
            ratio = np.divide(y,target,out=np.zeros_like(y),where=target>0)
            self.efficiency = make_pipeline(ColumnTransformer([
                ('numeric',StandardScaler(),numeric),
                ('position',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['position'])]),Ridge(alpha=200))
            valid = np.isfinite(target)&(target>0)
            self.efficiency.fit(x.loc[valid],ratio[valid])
        valid_target=np.isfinite(target)
        if not valid_target.any(): raise ValueError("No observed opportunity labels")
        self.linear.fit(x.loc[valid_target],target[valid_target])
        self.classifier = self.binary and len(np.unique(y))>1
        if len(np.unique(y))<2:
            raise ValueError(f'{self.family}: constant training targets; check label coverage before fitting')
        cls = CatBoostClassifier if self.classifier else CatBoostRegressor
        self.cat = cls(iterations=140,depth=4,learning_rate=.05,l2_leaf_reg=12,
                       random_seed=606,thread_count=4,verbose=False,allow_writing_files=False,
                       loss_function='Logloss' if self.classifier else 'RMSE')
        self.cat.fit(x,y,cat_features=['position'])
        # Three nonoverlapping chronological blocks, split on whole kickoff dates.
        from .calibration import chronological_blocks, fit_blend, reliability_uncertainty
        blend, calibration_fit, validation = chronological_blocks(calibration)
        self.calibration_blocks = {label:dict(n=len(block), n_games=block.game_id.nunique(),
            start=block.kickoff_utc.min().isoformat(), end=block.kickoff_utc.max().isoformat())
            for label,block in [('blend',blend),('calibration',calibration_fit),('uncertainty',validation)]}
        raw = self.predict(blend, calibrated=False)
        self.ensemble_weights, self.residual_correlation = fit_blend(raw, blend.official_outcome, NAMES[:-1])
        raw = self.predict(calibration_fit, calibrated=False)
        actual = calibration_fit.official_outcome.to_numpy(float)
        self.position_calibrators = {}
        for name,pred in raw.items():
            if self.binary and len(np.unique(actual))>1:
                calibration_model = LogisticRegression(C=.1,max_iter=200)
                calibration_model.fit(self._logit(pred),actual)
                self.calibrators[name] = calibration_model
                # Position calibration is shrunk toward the pooled calibrator.
                for position,indexes in calibration_fit.reset_index(drop=True).groupby('position').indices.items():
                    y_position=actual[indexes]
                    if len(indexes)>=100 and min(y_position.sum(),len(indexes)-y_position.sum())>=20:
                        local=LogisticRegression(C=.1,max_iter=200).fit(self._logit(pred[indexes]),y_position)
                        self.position_calibrators[(name,position)] = (local,len(indexes)/(len(indexes)+500))
            elif not self.binary and self.family not in COUNTS:
                from .distributions import HurdleResidualDistribution
                self.distributions[name]=HurdleResidualDistribution().fit(pred,actual,
                    lower_bound=0 if self.family in {'longest_rush','longest_reception','passing_yards'} else None)
        validated = self.predict(validation)
        self.probability_uncertainty = {}
        for name,pred in validated.items():
            actual=validation.official_outcome.to_numpy(float)
            residual=actual-pred
            self.residuals[name]=residual.tolist()
            self.variance[name]=float(np.mean(residual**2))
            if self.binary:
                self.probability_uncertainty[name]=reliability_uncertainty(validation.game_id,pred,actual)
            if name in self.distributions:
                self.distributions[name].calibrate_interval(pred,actual)
        self.opportunity_diagnostics = {}
        if self.opportunity_product:
            from .evaluation import metrics
            volume=np.maximum(self.linear.predict(matrix(validation)),0)
            efficiency=np.maximum(self.efficiency.predict(matrix(validation)),0)
            actual_volume=validation.target_opportunity.to_numpy(float)
            present=np.isfinite(actual_volume)&(actual_volume>0)
            self.opportunity_diagnostics=dict(volume=metrics(actual_volume[np.isfinite(actual_volume)],volume[np.isfinite(actual_volume)]),
                efficiency=metrics(actual[present]/actual_volume[present],efficiency[present]),
                zero_opportunity_rows=int((actual_volume==0).sum()),n_nonzero=int(present.sum()))
        return self

    @staticmethod
    def _logit(p):
        p = np.clip(p,1e-5,1-1e-5)
        return np.log(p/(1-p)).reshape(-1,1)

    def predict(self, rows, calibrated=True):
        x = matrix(rows)
        player = rows.career_mean if self.binary else rows.recent_mean
        shrink = self.weight*player+(1-self.weight)*rows.league_mean
        linear = (self.linear.predict_proba(x)[:,1] if hasattr(self.linear,'predict_proba')
                  else self.linear.predict(x))
        if self.opportunity_product:
            linear = np.maximum(linear,0)*np.maximum(self.efficiency.predict(x),0)
        cat = self.cat.predict_proba(x)[:,1] if self.classifier else self.cat.predict(x)
        result = {'baseline':rows.baseline.to_numpy(float),'learned_shrinkage':np.asarray(shrink),
                  'opportunity':np.asarray(linear),'catboost':np.asarray(cat)}
        if hasattr(self,'ensemble_weights'):
            result['ensemble'] = sum(w*result[n] for w,n in zip(self.ensemble_weights,NAMES[:-1]))
        for name,pred in result.items():
            if self.binary:
                pred = np.clip(pred,0,1)
                if calibrated and name in self.calibrators:
                    raw_pred=pred.copy()
                    pred = self.calibrators[name].predict_proba(self._logit(raw_pred))[:,1]
                    for position,indexes in rows.reset_index(drop=True).groupby('position').indices.items():
                        local=getattr(self,'position_calibrators',{}).get((name,position))
                        if local:
                            calibration_model,weight=local
                            pred[indexes]=(1-weight)*pred[indexes]+weight*calibration_model.predict_proba(self._logit(raw_pred[indexes]))[:,1]
            elif self.family not in {'fantasy_points_ppr','rushing_yards','receiving_yards','scrimmage_yards'}:
                pred = np.maximum(pred,0)
            result[name] = pred
        if self.family in {'first_td','team_first_td'}:
            from .distributions import competing_probabilities
            groups = ['game_id','team'] if self.family=='team_first_td' else ['game_id']
            for indexes in rows.reset_index(drop=True).groupby(groups).indices.values():
                for name,pred in result.items():
                    pred[indexes],_ = competing_probabilities(pred[indexes],self.other_probability)
        return result


def attach_training_targets(features):
    """Labels for opportunity fitting only. These columns are excluded by matrix()."""
    out = features.copy()
    keys = ['player_id','game_id','prop_family']
    lookup = out.set_index(keys).official_outcome.to_dict()
    out['target_opportunity'] = [lookup.get((r.player_id,r.game_id,OPPORTUNITIES.get(r.prop_family,r.prop_family)),np.nan)
                                 for r in out.itertuples()]
    out['target_opportunity'] = pd.to_numeric(out.target_opportunity,errors='coerce')
    return out
