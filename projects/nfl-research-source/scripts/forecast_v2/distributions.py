"""Proper support, exact contract comparators, and calibrated residual challengers."""
import math
import numpy as np
from scipy.stats import nbinom, poisson
from .features import BINARY, COUNTS


def threshold(line, comparator):
    if comparator == 'at_least':
        return math.ceil(line)
    if comparator == 'over':
        return math.floor(line)+1
    raise ValueError('Unknown contract comparator')


def probability(family, mean, variance, line, comparator='at_least', residuals=None):
    if not all(math.isfinite(x) for x in (mean,variance,line)):
        raise ValueError('Nonfinite distribution parameters')
    k = threshold(line,comparator)
    if family in BINARY:
        if k<=0: return 1.0
        if k>1: return 0.0
        return float(np.clip(mean,0,1))
    if family in COUNTS:
        if k<=0: return 1.0
        if mean<=0: return 0.0
        if variance<=mean+1e-8:
            return float(poisson.sf(k-1,mean))
        size = mean*mean/(variance-mean)
        return float(nbinom.sf(k-1,size,size/(size+mean)))
    # Empirical calibration residuals preserve zeros and negative-yard/fantasy support.
    # Longest props are nonnegative; ordinary rushing/receiving yards may be negative.
    if residuals is None or len(residuals)<30:
        raise ValueError('Insufficient calibration residuals for yardage/fantasy distribution')
    samples = mean + np.asarray(residuals,dtype=float)
    condition = samples >= line if comparator=='at_least' else samples > line
    return float(np.mean(condition))


class HurdleResidualDistribution:
    """Calibration-only zero hurdle and empirical nonzero yardage/fantasy tails."""
    def fit(self,mean,actual,lower_bound=None):
        self.lower_bound=lower_bound
        self.interval_expansion=0.0
        self.interval_calibration_n=0
        from sklearn.linear_model import LogisticRegression
        mean=np.asarray(mean,float); actual=np.asarray(actual,float)
        zero=actual==0
        self.zero_rate=float(zero.mean()); self.zero_model=None
        if len(np.unique(zero))>1:
            self.zero_model=LogisticRegression(C=.1,max_iter=200).fit(np.log1p(np.abs(mean)).reshape(-1,1),zero)
        p=self.zero_prob(mean)
        conditional=mean/np.maximum(1-p,.01)
        self.nonzero_residuals=(actual[~zero]-conditional[~zero]).tolist()
        if len(self.nonzero_residuals)<30:
            raise ValueError('Insufficient nonzero calibration population')
        return self

    def zero_prob(self,mean):
        mean=np.asarray(mean,float)
        if self.zero_model is None: return np.full(mean.shape,self.zero_rate)
        return self.zero_model.predict_proba(np.log1p(np.abs(mean)).reshape(-1,1))[:,1]

    def probability(self,mean,line,comparator):
        if comparator not in {'over','at_least'}: raise ValueError('Unknown comparator')
        p=float(self.zero_prob([mean])[0])
        draws=mean/max(1-p,.01)+np.asarray(self.nonzero_residuals)
        if getattr(self,'lower_bound',None) is not None: draws=np.maximum(draws,self.lower_bound)
        hit=draws>=line if comparator=='at_least' else draws>line
        zero_hit=0>=line if comparator=='at_least' else 0>line
        return p*float(zero_hit)+(1-p)*float(hit.mean())

    def interval(self,mean,level=.8):
        p=float(self.zero_prob([mean])[0])
        # Weighted quantiles of the full empirical mixture, without Monte Carlo noise.
        values=mean/max(1-p,.01)+np.asarray(self.nonzero_residuals)
        if getattr(self,'lower_bound',None) is not None: values=np.maximum(values,self.lower_bound)
        weights=np.full(len(values),(1-p)/len(values))
        values=np.append(values,0); weights=np.append(weights,p)
        order=np.argsort(values); cumulative=np.cumsum(weights[order])
        low,high=(float(values[order[min(np.searchsorted(cumulative,q),len(values)-1)]])
                  for q in ((1-level)/2,(1+level)/2))
        expansion=getattr(self,'interval_expansion',0.) if level==.8 else 0.
        low-=expansion; high+=expansion
        if getattr(self,'lower_bound',None) is not None: low=max(low,self.lower_bound)
        return low,high

    def calibrate_interval(self,mean,actual):
        # Separate, later calibration block. Never score coverage on the fitting block.
        self.interval_expansion=0.
        bounds=np.array([self.interval(float(mu)) for mu in mean])
        actual=np.asarray(actual,float)
        scores=np.maximum.reduce([bounds[:,0]-actual,actual-bounds[:,1],np.zeros(len(actual))])
        self.interval_calibration_n=len(scores)
        if len(scores)<20: raise ValueError('Insufficient held-out interval calibration')
        q=min(1.,np.ceil((len(scores)+1)*.8)/len(scores))
        self.interval_expansion=float(np.quantile(scores,q,method='higher'))
        return self


def prediction_interval(family,mean,variance,distribution=None):
    from scipy.stats import bernoulli
    if family in BINARY: return tuple(bernoulli.ppf([.1,.9],np.clip(mean,0,1)))
    if family in COUNTS:
        if mean<=0: return 0.,0.
        if variance<=mean+1e-8: return tuple(poisson.ppf([.1,.9],mean))
        size=mean*mean/(variance-mean)
        return tuple(nbinom.ppf([.1,.9],size,size/(size+mean)))
    return distribution.interval(mean) if distribution else (np.nan,np.nan)


def competing_probabilities(probabilities, other_probability):
    """Reserve OTHER/NO_TD mass; never assert exhaustive coverage of listed players."""
    p = np.maximum(np.asarray(probabilities,dtype=float),0)
    other = float(np.clip(other_probability,0,1))
    if p.sum()==0:
        return p, 1.0
    return p/p.sum()*(1-other), other


def cash_ev(p_win, price, cash_stake, fee_per_contract):
    if not 0<price<1 or fee_per_contract<0:
        raise ValueError('Invalid executable cost')
    qty = cash_stake/(price+fee_per_contract)
    return qty*p_win-cash_stake
