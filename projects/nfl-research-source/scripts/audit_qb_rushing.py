"""Exploratory subgroup diagnosis of frozen QB forecasts; never promotes models."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import json
from pathlib import Path
import pandas as pd
from forecast_research.pipeline import read,new_folder,publish
from forecast_research.locking import run_lock
from forecast_v2.evidence import write_json,digest

ROOT=Path(__file__).resolve().parents[1]


def audit(root):
    ff,fm=read(root,'forecasts');cf,cm=read(root,'context');af,am=read(root,'distribution-validation')
    h=pd.read_parquet(cf/'player-periods.parquet')
    h=h.loc[h.period.eq('game')&h.position.eq('QB')&h.source_reconciled]
    f=pd.read_parquet(ff/'forecasts.parquet');season=int(f.season.max())
    # Cohorts use only previous-season outcomes. This is an exploratory split,
    # not a post-hoc promotion threshold or a replacement for full-game exposure.
    prior=h.loc[h.season.lt(season)&h.attempts.ge(10)].sort_values('kickoff_utc').groupby('player_id').tail(10)
    prior=prior.groupby('player_id').agg(prior_carries=('rushing_attempts','mean'))
    v=pd.read_parquet(af/'player-results.parquet')
    v=v.loc[v.profile.eq('core')&v.position.eq('QB')&v.stat.eq('rushing_yards')].merge(prior,on='player_id',how='left')
    v['cohort']=v.prior_carries.map(lambda x:'UNKNOWN' if pd.isna(x) else 'HIGHER_RUSHING_WORKLOAD' if x>=5 else 'LOWER_RUSHING_WORKLOAD')
    summaries=[]
    for cohort,g in v.groupby('cohort'):
        cases=[x for s in g.side_cases for x in json.loads(s) if x['side']=='no' and x['probability']>=.6]
        summaries.append(dict(cohort=cohort,player_games=len(g),games=int(g.game_id.nunique()),
            predicted=float(g.prediction.mean()),actual=float(g.actual.mean()),bias=float((g.prediction-g.actual).mean()),
            no_threshold_cases=len(cases),no_probability=sum(x['probability'] for x in cases)/len(cases) if cases else None,
            no_actual=sum(x['won'] for x in cases)/len(cases) if cases else None))
    lamar=f.loc[f.display_name.eq('Lamar Jackson')&f.period.eq('game')&f.profile.eq('core')&f.stat.eq('rushing_yards')]
    pid=lamar.player_id.iloc[0];recent=h.loc[h.player_id.eq(pid)].sort_values('kickoff_utc').tail(10)
    out=new_folder(root,'qb-rushing-audit')
    v.to_parquet(out/'subgroup-player-results.parquet',index=False)
    recent[['game_id','kickoff_utc','rushing_attempts','rushing_yards','attempts']].to_parquet(out/'lamar-history.parquet',index=False)
    write_json(out/'summary.json',dict(cohorts=summaries,lamar_prediction=float(lamar.predicted_mean.iloc[0]),
        lamar_recent10_yards=float(recent.rushing_yards.mean()),pooled_qb_prior=float(h.rushing_yards.mean()),
        lamar_current_season_yards=h.loc[h.player_id.eq(pid)&h.season.eq(season),'rushing_yards'].tolist(),
        evidence_class='EXPLORATORY_RETROSPECTIVE_SUBGROUP_DIAGNOSIS',promotion_eligible=False,
        limitations='Cohorts chosen during diagnosis; thresholds are repeated correlated cases, not independent bets. Does not establish the correct replacement projection.',
        source_notes=['2025 injury-shortened games and DNP remain raw evidence; zero usage is not automatically a healthy full-game workload.',
            'https://www.baltimoreravens.com/news/lamar-jackson-back-injury-update-john-harbaugh-contusion',
            'https://www.packers.com/news/game-recap-5-takeaways-from-packers-loss-to-ravens-week-17-2025']))
    publish(root,out,dict(forecast_manifest_sha256=digest(ff/'manifest.json'),context_manifest_sha256=digest(cf/'manifest.json'),
        validation_manifest_sha256=digest(af/'manifest.json'),model_identity=fm['model_identity'],promoted=False))
    return out


if __name__=='__main__':
    with run_lock(ROOT):print(audit(ROOT))
