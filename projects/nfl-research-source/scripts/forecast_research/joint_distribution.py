"""Versioned joint distribution, independent of the frozen mean-model fit."""
import numpy as np
import pandas as pd
from .models import STATS
from .catalog import PROPS

def sample_count(rng,mean,variance,n):
    mean=max(float(mean),0);variance=max(float(variance),mean)
    if mean==0: return np.zeros(n,dtype=int)
    if variance<=mean+1e-8: return rng.poisson(mean,n)
    shape=mean**2/(variance-mean)
    return rng.negative_binomial(shape,shape/(shape+mean),n)

def joint_draws(rows,means,model,n=512,seed=606):
    """Correlated player outcomes. Reconcile team catches/yards/TDs on every draw."""
    rng=np.random.default_rng(seed);out=np.zeros((len(rows),n,len(STATS)));first_times=np.full((len(rows),n),np.inf)
    # Shared pace and game-state shocks; centered so they do not change budgets.
    pace_sigma,script_sigma=getattr(model,'environment_sigma',(0.,0.))
    environment={game:(rng.normal(0,pace_sigma,n),rng.normal(0,script_sigma,n)) for game in rows.game_id.unique()}
    overtime={game:rng.random(n)<getattr(model,'overtime_probability',0.) for game in rows.game_id.unique()}
    activity={key:rng.random(n) for key in rows[['game_id','player_id']].drop_duplicates().itertuples(index=False,name=None)} if 'player_id' in rows else {}
    duration_uniform={key:rng.random(n) for key in activity}
    qb_choice={key:rng.random(n) for key in rows[['game_id','team']].drop_duplicates().itertuples(index=False,name=None)}
    for (_game,_team,period),indexes in rows.reset_index(drop=True).groupby(['game_id','team','period']).indices.items():
        ix=np.asarray(indexes);g=rows.iloc[ix];mu=means[ix].copy();a=out[ix].copy()
        def j(s):return STATS.index(s)
        budgets=model.team_budget(g) if hasattr(model,'team_model') else {}
        ot_probability=max(getattr(model,'overtime_probability',0.),.001)
        if period=='ot':
            budgets={k:v/ot_probability for k,v in budgets.items()}
            # Inputs are unconditional expected OT work. Condition both players and
            # team counts on OT occurring, then apply the one shared OT mask once.
            mu=mu/ot_probability
        residual=np.flatnonzero(g.position.eq('OTHER').to_numpy())
        probabilities=pd.to_numeric(g.get('opportunity_probability',pd.Series(1.,index=g.index)),errors='coerce').fillna(1).clip(0,1).to_numpy()
        participating=np.array([activity.get((r.game_id,r.player_id),np.zeros(n))<probabilities[k] for k,r in enumerate(g.itertuples())]) if 'player_id' in g else np.ones((len(g),n),bool)
        for stat in ['rushing_attempts','targets']:
            expected=np.maximum(mu[:,j(stat)],0)
            expected=np.where(g.position.isin(PROPS[stat].positions),expected,0)
            if 'status' in g:expected=np.where(g.status.eq('INACTIVE'),0,expected)
            budget=float(budgets.get(stat,expected.sum()))
            variance=getattr(model,'team_variance',{}).get(stat,max(budget*1.4,1))
            if period=='ot':variance=max(budget,variance/ot_probability-(1-ot_probability)*budget**2)
            pace,script=environment[_game];sign=1 if str(_team)==sorted(rows.loc[rows.game_id.eq(_game),'team'].unique())[0] else -1
            shock=pace+sign*script*(1 if stat=='targets' else -1)
            # Shared environment consumes part of the already fitted variance;
            # adding it on top would count the same game uncertainty twice.
            maximum_multiplier_variance=max(variance-budget,0)/max(budget*budget+budget,1e-8)
            shock_variance=pace_sigma**2+script_sigma**2
            allowed=min(shock_variance,float(np.log1p(maximum_multiplier_variance)))
            shock=shock*np.sqrt(allowed/shock_variance) if shock_variance>0 else shock
            multiplier=np.exp(shock-allowed/2)
            mv=float(np.expm1(allowed))
            conditional_variance=max(budget,(variance-budget*budget*mv)/(1+mv))
            total=sample_count(rng,budget,conditional_variance,n)
            # Only unassigned work belongs to a residual participant. Never tax every
            # full roster by an extra fixed 5%, or assign all backups work on every draw.
            if len(residual):
                # This reference amount defines efficiency only; allocated residual
                # volume below is exactly the unassigned team budget on each draw.
                oi=residual[0];amount=max(budget-expected.sum(),.05*budget,.1);denom=max(expected.sum(),1e-8)
                children=['receptions','receiving_yards','receiving_tds'] if stat=='targets' else ['rushing_yards','rushing_tds']
                for child in children:mu[oi,j(child)]=amount*mu[:,j(child)].sum()/denom
                mu[oi,j(stat)]=amount;expected[oi]=0
            conditional=np.divide(expected,probabilities,out=np.zeros_like(expected),where=probabilities>0)
            weights=conditional[:,None]*participating
            if 'shortened_probability' in g:
                for k,r in enumerate(g.itertuples()):
                    short=float(getattr(r,'shortened_probability',0));fraction=float(getattr(r,'shortened_fraction',.4))
                    u=duration_uniform.get((r.game_id,r.player_id),np.ones(n))
                    duration=np.where(u<short,fraction,1.)
                    weights[k]*=duration/max(1-short*(1-fraction),.01)
            leftover=np.maximum(budget-weights.sum(axis=0),0)
            if len(residual):weights[oi]=leftover
            else:weights=np.vstack([weights,leftover])
            total=np.rint(total*multiplier).astype(int)
            from .allocation import balanced_shares
            marginal=expected if len(residual) else np.append(expected,0.)
            weights=balanced_shares(weights,marginal,total,budget,oi if len(residual) else len(weights)-1)
            allocation=np.zeros((len(weights),n))
            concentration=float(g.get('allocation_concentration_'+stat,pd.Series(40.,index=g.index)).iloc[0])
            for draw,v in enumerate(total):
                positive=weights[:,draw]>0
                allocation[positive,draw]=rng.multinomial(int(v),rng.dirichlet(weights[positive,draw]*concentration))
            a[:,:,j(stat)]=allocation if len(residual) else allocation[:-1]
        if len(residual):
            oi=residual[0];mu[oi,j('scored_tds')]+=mu[oi,j('rushing_tds')]+mu[oi,j('receiving_tds')]
        for i in range(len(g)):
            for stat,parent in [('receptions','targets'),('rushing_tds','rushing_attempts')]:
                count=a[i,:,j(parent)].astype(int)
                p=np.clip(mu[i,j(stat)]/max(mu[i,j(parent)],1e-8),0,1)
                a[i,:,j(stat)]=rng.binomial(count,p)
            p=np.clip(mu[i,j('receiving_tds')]/max(mu[i,j('receptions')],1e-8),0,1)
            a[i,:,j('receiving_tds')]=rng.binomial(a[i,:,j('receptions')].astype(int),p)
            for stat,parent in [('rushing_yards','rushing_attempts'),('receiving_yards','receptions')]:
                count=a[i,:,j(parent)].astype(int);rate=mu[i,j(stat)]/mu[i,j(parent)] if mu[i,j(parent)]>1e-8 else 0.
                totals=np.zeros(n);longest=np.zeros(n)
                position=g.iloc[i].position
                pool=getattr(model,'play_pools',{}).get(stat+':'+position,getattr(model,'play_pools',{}).get(stat))
                if pool is None or not len(pool):pool=np.asarray(model.residuals.get(('ensemble',stat,period),[0.]))
                desired=model.variance.get((stat,period,position),model.variance.get((stat,period),float(np.var(pool))*max(float(count.mean()),1)))
                conditional_var=max(desired-rate*rate*float(count.var()),0.)/max(float(count.mean()),1.)
                scale=np.sqrt(conditional_var/max(float(np.var(pool)),1e-8)) if len(pool)>1 else 1.
                td_stat='rushing_tds' if stat=='rushing_yards' else 'receiving_tds'
                remaining_td=a[i,:,j(td_stat)].astype(int).copy()
                for k in range(int(count.max(initial=0))):
                    # Empirical residual mixture retains both negative and explosive outcomes.
                    sampled=rng.choice(pool,n);center=float(np.mean(pool))
                    if stat=='rushing_yards' and position=='QB' and 'expected_scrambles' in g:
                        component=np.array([max(float(g.iloc[i].get('expected_'+c,0)),0) for c in ['designed','scrambles','kneels']]);component=component/component.sum() if component.sum()>0 else np.array([1.,0.,0.])
                        kinds=rng.choice(3,n,p=component)
                        for ki,name in enumerate(['designed','scramble','kneel']):
                            sub=getattr(model,'play_pools',{}).get(stat+':QB:'+name,pool)
                            if len(sub):sampled[kinds==ki]=rng.choice(sub,int((kinds==ki).sum()))
                        center=sum(component[ki]*float(np.mean(getattr(model,'play_pools',{}).get(stat+':QB:'+name,pool))) for ki,name in enumerate(['designed','scramble','kneel']))
                    perplay=rate+(sampled-center)*scale
                    scoring=(rng.random(n)<np.divide(remaining_td,np.maximum(count-k,1)))&(count>k)
                    remaining_td-=scoring
                    # A scoring rush/reception cannot have negative yardage.
                    perplay=np.where(scoring,np.maximum(perplay,0),perplay)
                    perplay=np.clip(perplay,-99,99)
                    active=count>k;totals+=np.where(active,perplay,0)
                    longest=np.where(active & (k==0),perplay,np.where(active,np.maximum(longest,perplay),longest))
                a[i,:,j(stat)]=np.round(totals)
                a[i,:,j('longest_rush' if stat=='rushing_yards' else 'longest_reception')]=np.round(longest)
            a[i,:,j('fumbles_lost')]=sample_count(rng,mu[i,j('fumbles_lost')],mu[i,j('fumbles_lost')],n)*participating[i]
            other=max(mu[i,j('scored_tds')]-mu[i,j('rushing_tds')]-mu[i,j('receiving_tds')],0)
            a[i,:,j('scored_tds')]=a[i,:,j('rushing_tds')]+a[i,:,j('receiving_tds')]+rng.poisson(other,n)*participating[i]
            clock=getattr(model,'play_pools',{}).get('td_clock:'+str(g.iloc[i].position)+':'+str(period),np.arange(900))
            for k in range(int(a[i,:,j('scored_tds')].max(initial=0))):
                times=rng.choice(clock,n)+rng.random(n)*.01 if len(clock) else rng.uniform(0,900,n)
                first_times[ix[i]]=np.minimum(first_times[ix[i]],np.where(a[i,:,j('scored_tds')]>k,times,np.inf))
        qbs=np.flatnonzero(g.position.isin(['QB','QB_OTHER']).to_numpy())
        if len(qbs):
            weights=np.maximum(mu[qbs,j('attempts')],0)+.01
            if 'status' in g:weights*=~g.iloc[qbs].status.eq('INACTIVE').to_numpy()
            if weights.sum()==0:raise ValueError('No available QB for coherent passing simulation')
            weights/=weights.sum()
            if 'role_status' in g:
                starters=g.iloc[qbs].role_status.isin(['LISTED_STARTER','CONFIRMED_STARTER']).to_numpy()
                if starters.sum()==1:weights=starters.astype(float)
            total_targets=a[:,:,j('targets')].sum(axis=0).astype(int)
            total_catches=a[:,:,j('receptions')].sum(axis=0).astype(int)
            total_yards=a[:,:,j('receiving_yards')].sum(axis=0)
            total_td=a[:,:,j('receiving_tds')].sum(axis=0).astype(int)
            # A single game scenario chooses the QB, preserving complete passing/receiving identities.
            chosen=qbs[np.searchsorted(np.cumsum(weights),qb_choice[_game,_team],side='right').clip(max=len(qbs)-1)]
            for draw in range(n):
                if not participating[chosen[draw],draw]:
                    available=qbs[participating[qbs,draw]]
                    # A team must have a passer; unseen replacement remains a
                    # roster scenario, never evidence that a held-out starter plays.
                    if len(available):
                        aw=np.maximum(mu[available,j('attempts')],0)+.01;aw/=aw.sum()
                        chosen[draw]=available[min(np.searchsorted(np.cumsum(aw),qb_choice[_game,_team][draw]),len(available)-1)]
            # Shared game exposure: a shortened starter can yield later quarters
            # to a listed backup. All receiving identities stay with that QB.
            if 'role_status' in g and starters.sum()==1 and len(qbs)>1:
                starter=qbs[np.flatnonzero(starters)[0]];r=g.iloc[starter]
                short=float(r.get('shortened_probability',0));fraction=float(r.get('shortened_fraction',.4))
                exit_fraction=np.where(duration_uniform.get((r.game_id,r.player_id),np.ones(n))<short,fraction,1.)
                start={'q1':0.,'q2':.25,'q3':.5,'q4':.75,'ot':1.}.get(period,0.)
                backup=qbs[qbs!=starter]
                if 'status' in g:backup=np.array([q for q in backup if g.iloc[q].status!='INACTIVE'])
                for draw in np.flatnonzero((start>=exit_fraction)&(exit_fraction<1)):
                    available=backup[participating[backup,draw]]
                    if len(available):
                        bw=np.maximum(mu[available,j('attempts')],0)+.01;bw/=bw.sum()
                        chosen[draw]=available[min(np.searchsorted(np.cumsum(bw),qb_choice[_game,_team][draw]),len(available)-1)]
            extra=rng.poisson(max(budgets.get('attempts',mu[qbs,j('attempts')].sum())-budgets.get('targets',mu[:,j('targets')].sum()),0),n)
            for qi in qbs:
                mask=chosen==qi
                a[qi,:,j('attempts')]=np.where(mask,total_targets+extra,0)
                a[qi,:,j('completions')]=np.where(mask,total_catches,0)
                a[qi,:,j('passing_yards')]=np.where(mask,total_yards,0)
                a[qi,:,j('passing_tds')]=np.where(mask,total_td,0)
                longest=np.where(a[:,:,j('receptions')]>0,a[:,:,j('longest_reception')],-np.inf).max(axis=0)
                a[qi,:,j('longest_completion')]=np.where(mask & (total_catches>0),longest,0)
                a[qi,:,j('interceptions')]=rng.binomial(a[qi,:,j('attempts')].astype(int),np.clip(mu[qi,j('interceptions')]/max(mu[qi,j('attempts')],1e-8),0,1))
        a[:,:,j('scrimmage_yards')]=a[:,:,j('rushing_yards')]+a[:,:,j('receiving_yards')]
        a[:,:,j('passing_rushing_yards')]=a[:,:,j('passing_yards')]+a[:,:,j('rushing_yards')]
        a[:,:,j('total_tds')]=a[:,:,j('passing_tds')]+a[:,:,j('rushing_tds')]+a[:,:,j('receiving_tds')]
        a[:,:,j('anytime_td')]=a[:,:,j('scored_tds')]>0
        two_points=np.array([rng.poisson(max(float(v),0)/(ot_probability if period=='ot' else 1),n) for v in g.get('lag_two_points',pd.Series(0,index=g.index))])*participating
        score=.04*a[:,:,j('passing_yards')]+4*a[:,:,j('passing_tds')]+.1*a[:,:,j('scrimmage_yards')]+a[:,:,j('receptions')]+6*a[:,:,j('scored_tds')]+2*two_points
        a[:,:,j('fantasy_points_ppr')]=score-2*a[:,:,j('interceptions')]-2*a[:,:,j('fumbles_lost')]
        a[:,:,j('fantasy_points_pp')]=score-a[:,:,j('interceptions')]-a[:,:,j('fumbles_lost')]
        out[ix]=a*(overtime[_game][None,:,None] if period=='ot' else 1)
    # Competing first scorers, with explicit no-score scenarios.
    for keys,stat in [(['game_id','period'],'first_td'),(['game_id','team','period'],'team_first_td')]:
        for indexes in rows.reset_index(drop=True).groupby(keys).indices.values():
            for draw in range(n):
                counts=out[indexes,draw,STATS.index('scored_tds')]
                times=np.where(counts>0,first_times[indexes,draw],np.inf)
                if np.isfinite(times).any():out[indexes[np.argmin(times)],draw,STATS.index(stat)]=1
    return reconcile_periods(rows,out)


def reconcile_periods(rows,draws):
    """Quarter draws are the primitive outcomes; halves and games use identical scenarios."""
    out=draws.copy();index=rows.reset_index(drop=True)
    for _,ix in index.groupby(['game_id','player_id']).indices.items():
        lookup={index.iloc[i].period:i for i in ix}
        if not all(p in lookup for p in ['q1','q2','q3','q4','ot']):continue
        for parent,children in [('h1',['q1','q2']),('h2',['q3','q4']),('game',['q1','q2','q3','q4','ot'])]:
            if parent not in lookup:continue
            dest=lookup[parent];parts=out[[lookup[p] for p in children]]
            out[dest]=parts.sum(axis=0)
            for stat,count in [('longest_completion','completions'),('longest_reception','receptions'),('longest_rush','rushing_attempts')]:
                v=np.where(parts[:,:,STATS.index(count)]>0,parts[:,:,STATS.index(stat)],-np.inf).max(axis=0)
                out[dest,:,STATS.index(stat)]=np.where(np.isfinite(v),v,0)
            out[dest,:,STATS.index('anytime_td')]=out[dest,:,STATS.index('scored_tds')]>0
            out[dest,:,[STATS.index('first_td'),STATS.index('team_first_td')]]=0
    for parent,children in [('h1',['q1','q2']),('h2',['q3','q4']),('game',['q1','q2','q3','q4','ot'])]:
        for keys,stat in [(['game_id'],'first_td'),(['game_id','team'],'team_first_td')]:
            for _,ix in index.groupby(keys).indices.items():
                g=index.iloc[ix];dest=g.loc[g.period.eq(parent)]
                if dest.empty or not set(children).issubset(set(g.period)):continue
                for draw in range(out.shape[1]):
                    for child in children:
                        candidates=g.loc[g.period.eq(child)]
                        winners=[i for i in candidates.index if out[i,draw,STATS.index(stat)]>0]
                        if winners:
                            pid=index.iloc[winners[0]].player_id
                            target=dest.loc[dest.player_id.eq(pid)].index
                            if len(target):out[target[0],draw,STATS.index(stat)]=1
                            break
    return out
