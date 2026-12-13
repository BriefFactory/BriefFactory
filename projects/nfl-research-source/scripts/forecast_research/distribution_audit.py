"""Final-simulation diagnostics. Historical stress checks never promote a model."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json
from .catalog import PROPS,INTERNAL_PERIODS
from .models import STATS
from .workload import prepare,AnchoredBudget,recipe

# Frozen before looking at the repaired results. These are research-screen checks,
# not evidence of profitability or prospective approval.
POLICY=dict(min_games=20,min_players=40,max_relative_bias=.10,min_coverage80=.65,
            max_coverage_deviation=.10,max_side_calibration_error=.10,min_side_cases=40)


def eligibility(root,model_identity):
    from .pipeline import read
    p,m=read(root,'distribution-validation');w,wm=read(root,'workload-models')
    empty=dict(eligible_categories=[],reason='Final distribution validation pending',promoted=False)
    if not p or not w:return empty
    cal,_=read(root,'final-calibration')
    if cal is None or m.get('final_calibration_sha256')!=digest(cal/'manifest.json'):return empty
    if m.get('mean_model_identity')!=model_identity or m.get('workload_model_identity')!=wm['model_identity'] or m.get('recipe')!=recipe(root) or m.get('audit_sha256')!=digest(__file__):return empty
    hp,hm=read(root,'distribution-holdout')
    if hp is None:return dict(empty,reason='Disjoint historical holdout validation pending')
    for key in ['mean_model_identity','workload_model_identity','recipe','audit_sha256','final_calibration_sha256']:
        if hm.get(key)!=m.get(key):return dict(empty,reason='Historical validation identities do not match')
    data=json.loads((p/'summary.json').read_text());held=json.loads((hp/'summary.json').read_text())
    checks=['finite','count_support','binary_support','opportunity_constraints','combined_identities','scoring_support','first_scorer_competition']
    for report in [data,held]:
        if not report.get('structural_checks') or any(any(r.get(k) is not True for k in checks) for r in report['structural_checks']):
            return dict(empty,reason='Structural simulation checks missing or failed')
    historical={(r['stat'],r['position']) for r in held.get('eligible_slices',[])}
    slices=[r for r in data.get('eligible_slices',[]) if (r['stat'],r['position']) in historical]
    return dict(eligible_categories=sorted({r['stat'] for r in slices}),eligible_slices=slices,
        reason='Matching disjoint historical holdout and current-season research checks; still experimental',
        validation_manifest_sha256=digest(p/'manifest.json'),holdout_manifest_sha256=digest(hp/'manifest.json'),promoted=False)


def threshold_grid(history,population,season):
    """Freeze relevant starter thresholds from an earlier season, including zeros.

    Backups remain in the simulator. Only the comparison threshold population
    matches the starter-only recommendation policy. No current quotes are used.
    """
    starters=population.loc[population.season.eq(season-1)&population.starter_role.eq(1),['game_id','player_id']].drop_duplicates()
    historical=history.loc[history.season.eq(season-1)&history.source_reconciled].merge(starters,on=['game_id','player_id'],how='inner',validate='many_to_one')
    thresholds={}
    for (position,period),g in historical.groupby(['position','period']):
        for stat in STATS:
            if position not in PROPS[stat].positions:continue
            values=pd.to_numeric(g[stat],errors='coerce').dropna()
            if not len(values):continue
            thresholds[position,stat,period]=[.5] if PROPS[stat].kind=='binary' else sorted(set(np.floor(np.quantile(values,[.1,.25,.5,.75,.9]))+.5))
    return thresholds


def role_rows(full,depth):
    from .workload import historical_roles
    return historical_roles(full,depth)


def metrics(frame):
    rows=[]
    if 'period' not in frame:frame=frame.assign(period='game')
    for (profile,stat,position,period),g in frame.groupby(['profile','stat','position','period']):
        mean_actual=float(g.actual.mean());bias=float((g.prediction-g.actual).mean())
        floors={'rushing_attempts':.25,'targets':.25,'receptions':.15,'passing_yards':5.,'rushing_yards':1.,'receiving_yards':1.}
        tolerance=max(floors.get(stat,.03),POLICY['max_relative_bias']*abs(mean_actual))
        reasons=[]
        if g.game_id.nunique()<POLICY['min_games'] or len(g)<POLICY['min_players']:reasons.append('Too few independent games/player outcomes')
        if abs(bias)>tolerance:reasons.append('Directional forecast bias')
        coverage=float(((g.actual>=g.p10)&(g.actual<=g.p90)).mean())
        expected_coverage=float(g.expected_coverage.mean()) if 'expected_coverage' in g else .8
        if coverage<POLICY['min_coverage80'] or abs(coverage-expected_coverage)>POLICY['max_coverage_deviation']:reasons.append('Prediction range coverage')
        sides={}
        for side in ['yes','no']:
            cases=[dict(x,outcome_index=i,game_id=r.game_id) for i,r in enumerate(g.itertuples()) for x in r.side_cases if x['side']==side]
            if cases:
                p=np.array([x['probability'] for x in cases]);y=np.array([x['won'] for x in cases]);error=float(abs(p.mean()-y.mean()))
                outcomes=np.array([x['outcome_index'] for x in cases]);games=np.array([x['game_id'] for x in cases])
                sides[side]=dict(cases=len(cases),independent_outcomes=len(set(outcomes)),predicted=float(p.mean()),observed=float(y.mean()),calibration_error=error,brier=float(np.mean((p-y)**2)))
                if len(set(outcomes))<POLICY['min_side_cases']:reasons.append(side.title()+' probability evidence insufficient')
                if error>POLICY['max_side_calibration_error']:reasons.append(side.title()+' probability check')
                bins=[]
                for low,high in zip([0,.1,.25,.5,.75,.9],[.1,.25,.5,.75,.9,1.00001]):
                    mask=(p>=low)&(p<high)
                    if len(set(outcomes[mask]))>=20 and len(set(games[mask]))>=10:
                        err=float(abs(p[mask].mean()-y[mask].mean()));bins.append(dict(low=low,high=high,n=int(mask.sum()),independent_outcomes=len(set(outcomes[mask])),games=len(set(games[mask])),error=err))
                        if err>POLICY['max_side_calibration_error']:reasons.append(side.title()+' probability-bin calibration')
                sides[side]['bins']=bins
                if PROPS[stat].kind=='binary' and min(int(y.sum()),int((1-y).sum()))<10:reasons.append('Too few observed rare events/non-events')
            else:sides[side]=dict(cases=0);reasons.append(side.title()+' probability check')
        subgroup_checks=[]
        if 'role_cohort' in g:
            for cohort,cg in g.groupby('role_cohort'):
                b=float((cg.prediction-cg.actual).mean());enough=cg.game_id.nunique()>=10 and len(cg)>=20
                ok=enough and abs(b)<=max(floors.get(stat,.03),POLICY['max_relative_bias']*abs(float(cg.actual.mean())))
                subgroup_checks.append(dict(cohort=cohort,games=int(cg.game_id.nunique()),players=len(cg),bias=b,passed=ok,evidence_sufficient=enough))
                if not enough:reasons.append('Usage subgroup evidence insufficient: '+str(cohort))
                elif not ok:reasons.append('Usage subgroup validation: '+str(cohort))
        insufficient=[s for s in reasons if 'insufficient' in s or s.startswith('Too few')]
        defects=[s for s in reasons if s not in insufficient]
        rows.append(dict(profile=profile,stat=stat,position=position,period=period,players=len(g),games=int(g.game_id.nunique()),subgroups=subgroup_checks,
            actual_mean=mean_actual,prediction_mean=float(g.prediction.mean()),bias=bias,mae=float((g.prediction-g.actual).abs().mean()),
            coverage80=coverage,expected_coverage=expected_coverage,sides=sides,experimental_screen_pass=not reasons,blockers=sorted(set(reasons)),
            accuracy_blockers=sorted(set(defects)),evidence_blockers=sorted(set(insufficient)),
            status='ACCURACY_AND_EVIDENCE' if defects and insufficient else 'ACCURACY_FAILED' if defects else 'MORE_EVIDENCE_NEEDED' if insufficient else 'RESEARCH_CHECK_PASSED',
            intended_mean=float(g.intended_mean.mean()) if 'intended_mean' in g else None,
            simulation_mean_shift=float((g.prediction-g.intended_mean).mean()) if 'intended_mean' in g else None))
    return rows


def run(root,season=2026,calibration_mode=False):
    from .pipeline import read,new_folder,publish
    from .sources import read_asset
    from .forward_features import build,read_history_features
    from .simulation import simulate,other_scorer_rates
    from .joint_calibration import build as calibrate
    from .evaluation import validate_draws
    cp,cm=read(root,'context');mp,mm=read(root,'models');wp,wm=read(root,'workload-models')
    source_recipe=recipe(root);audit_recipe=digest(__file__)
    h=pd.read_parquet(cp/'player-periods.parquet');hf=read_history_features(cp/'features.parquet')
    population=pd.read_parquet(wp/'population.parquet');models=joblib.load(mp/'models.joblib')
    health=json.loads((cp/'source-health.json').read_text());depth=read_asset(root,health[str(season)]['assets']['depth'])
    depth=depth.loc[depth.pos_abb.isin(['QB','RB','WR','TE','FB'])].copy();depth['dt']=pd.to_datetime(depth.dt,utc=True)
    full=role_rows(population.loc[population.season.eq(season)].copy(),depth)
    if calibration_mode:
        # Use the actual mean-model calibration partition (including postseason
        # dates in that fit), not a second partition of a different population.
        start=pd.Timestamp(models['core'].blocks['2'][0])
        full=full.loc[full.kickoff_utc.dt.normalize().ge(start)]
    elif season==2025:
        _,cal=read(root,'final-calibration');dates=pd.to_datetime(cal['reserved_validation_dates'],utc=True)
        full=full.loc[full.kickoff_utc.dt.normalize().isin(dates)]
    # Threshold grids come from the earlier season, not today's market prices.
    thresholds=threshold_grid(h,population,season)
    calibration=calibrate(root);variance=json.loads((calibration/'team-variance.json').read_text());other,_=other_scorer_rates(root,cp)
    out=new_folder(root,'distribution-calibration-replay' if calibration_mode else 'distribution-holdout' if season==2025 else 'distribution-validation');write_json(out/'policy.json',POLICY)
    write_json(out/'thresholds.json',[dict(position=k[0],stat=k[1],period=k[2],lines=v,source_season=season-1) for k,v in sorted(thresholds.items())])
    scored=[];checks=[]
    for week,players in full.groupby('week'):
        cutoff=players.kickoff_utc.min();past=h.loc[h.kickoff_utc.lt(cutoff)&h.source_reconciled]
        future=players.drop(columns=[c for c in VOLUMES_FOR_DROP if c in players]).copy()
        future['status']='ROSTER_MEMBER';future['roster_member']=True;future['game_active']=None
        future['role_expires_at_utc']=future.kickoff_utc+pd.Timedelta(hours=1)
        future['as_of_utc']=cutoff.isoformat();future=pd.concat([future.assign(period=p) for p in INTERNAL_PERIODS],ignore_index=True)
        features=build(past,hf,future,development=True)
        actual=h.set_index(['game_id','player_id','period'])
        for profile,model in models.items():
            means=model.predict(features)['ensemble']
            prepared,adjusted,budgets,fractions,_,_=prepare(root,features,means,model,population=population)
            for game,index in prepared.groupby('game_id').groups.items():
                ix=np.array(list(index));g=prepared.loc[ix].reset_index(drop=True)
                from .final_calibration import apply
                model_for_draws=AnchoredBudget(model,budgets,fractions)
                selected_means=adjusted[ix] if calibration_mode else apply(root,g,adjusted[ix],profile,model_for_draws)
                draws=simulate(g,selected_means,model_for_draws,n=256,other_rates=other,team_variances=variance[profile])
                checks.append(dict(game_id=game,profile=profile,**validate_draws(g,draws)))
                for i,r in g.loc[~g.period.eq('ot')&g.role_status.eq('LISTED_STARTER')&g.workload_supported.eq(True)].iterrows():
                    key=(r.game_id,r.player_id,r.period);label=actual.loc[key] if key in actual.index else None
                    for j,stat in enumerate(STATS):
                        if r.position not in PROPS[stat].positions:continue
                        if label is None or not bool(label.source_reconciled) or pd.isna(label[stat]):continue
                        values=draws[i,:,j];y=float(label[stat]);cases=[]
                        for line in thresholds.get((r.position,stat,r.period),[]):
                            p=float((values>line).mean());yes=y>line
                            cases.extend([dict(side='yes',line=line,probability=p,won=int(yes)),dict(side='no',line=line,probability=1-p,won=int(not yes))])
                        lo=float(np.quantile(values,.1));hi=float(np.quantile(values,.9))
                        scored.append(dict(game_id=game,kickoff_utc=r.kickoff_utc,player_id=r.player_id,profile=profile,position=r.position,period=r.period,role_cohort=r.get('role_cohort',r.position),stat=stat,
                            prediction=float(values.mean()),intended_mean=float(selected_means[i,j]),actual=y,p10=lo,p90=hi,expected_coverage=float(((values>=lo)&(values<=hi)).mean()),side_cases=cases))
            print(f'Distribution audit: week {week} / {profile} / {players.game_id.nunique()} games',flush=True)
    frame=pd.DataFrame(scored);summary=metrics(frame)
    slices=[dict(stat=r['stat'],position=r['position']) for r in summary if r['profile']=='core' and r['period']=='game' and r['experimental_screen_pass']]
    eligible=sorted({r['stat'] for r in slices})
    frame.assign(side_cases=frame.side_cases.map(json.dumps)).to_parquet(out/'player-results.parquet',index=False)
    write_json(out/'summary.json',dict(slices=summary,eligible_categories=eligible,eligible_slices=slices,structural_checks=checks,
        evidence_class=f'RETROSPECTIVE_{season}_FINAL_SIMULATION_AUDIT',historical_depth_dates_used=True,prices_in_features=False,threshold_policy='PRIOR_SEASON_LISTED_STARTERS_V2',
        limitation='Historical rosters/depth were retrieved later; this is an engineering research screen, not prospective promotion or priced-policy validation.'))
    if source_recipe!=recipe(root) or audit_recipe!=digest(__file__):raise ValueError('Distribution audit code changed; result not published')
    cal,_=read(root,'final-calibration')
    publish(root,out,dict(mean_model_identity=mm['model_identity'],workload_model_identity=wm['model_identity'],recipe=source_recipe,
        final_calibration_sha256=digest(cal/'manifest.json') if cal and not calibration_mode else None,
        audit_sha256=audit_recipe,context_manifest_sha256=digest(cp/'manifest.json'),promoted=False))
    return out


VOLUMES_FOR_DROP=['attempts','rushing_attempts','targets','usage','package_rush','offense_pct','designed','scrambles','kneels']


def primary_positions(stat):
    if stat in ['rushing_attempts','rushing_yards','longest_rush','rushing_tds']:return ['RB','QB']
    if stat in ['receptions','receiving_yards','longest_reception','receiving_tds','targets']:return ['WR','TE','RB']
    return PROPS[stat].positions
