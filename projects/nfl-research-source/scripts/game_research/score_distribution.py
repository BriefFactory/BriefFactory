"""Empirical football score pairs and coherent half/final trajectories.

Exponential tilting matches model score expectations without translating NFL
scores onto arbitrary integer support. Calibration games remain disjoint from fit.
"""
import numpy as np
from scipy.optimize import minimize


def probabilities(scores,estimate):
    scores=np.asarray(scores,float);estimate=np.maximum(np.asarray(estimate,float),0)
    z=(scores-scores.mean(axis=0))/np.maximum(scores.std(axis=0),1)
    target=(estimate-scores.mean(axis=0))/np.maximum(scores.std(axis=0),1)
    def loss(theta):
        logits=z@theta;logits-=logits.max();p=np.exp(logits);p/=p.sum()
        # Weak regularization prevents a new matchup collapsing onto one old game.
        value=np.log(np.exp(z@theta-np.max(z@theta)).mean())+np.max(z@theta)-target@theta+.025*np.sum(theta*theta)
        return value,z.T@p-target+.05*theta
    fit=minimize(loss,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-4,4)]*z.shape[1])
    logits=z@fit.x;weights=np.exp(logits-logits.max());return weights/weights.sum()


def sample(scores,estimate,rng,n):
    scores=np.asarray(scores)
    if not len(scores) or not np.isfinite(scores).all():raise ValueError('Invalid football calibration trajectories')
    return scores[rng.choice(len(scores),n,p=probabilities(scores[:,:len(estimate)],estimate))].astype('int16')


def trajectories(calibration):
    optional=[c for c in ['regulation_home','regulation_away'] if c in calibration]
    g=calibration.loc[calibration.period.eq('game'),['game_id','home_points','away_points']+optional]
    h=calibration.loc[calibration.period.eq('first_half'),['game_id','home_points','away_points']]
    joined=h.merge(g,on='game_id',suffixes=('_half','_game'),validate='one_to_one')
    values=joined[['home_points_half','away_points_half','home_points_game','away_points_game']+optional].to_numpy()
    return values[np.all(values[:,2:4]>=values[:,:2],axis=1)&np.isfinite(values).all(axis=1)]
