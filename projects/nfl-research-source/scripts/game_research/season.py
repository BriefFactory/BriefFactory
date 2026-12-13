"""Remaining regular-season wins under explicitly fixed current team strength."""
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json
from . import store,journal


def build(root):
    fp,fm,f,draws=journal.context(root);cp,cm=store.read(root,'context');schedule=pd.read_parquet(cp/'schedule.parquet')
    season=fm['season'];labels=pd.read_parquet(cp/'features.parquet')
    final_ids=set(labels.loc[labels.event_final,'game_id'])
    completed=schedule.loc[schedule.season.eq(season)&schedule.game_id.isin(final_ids)]
    teams=sorted(set(schedule.loc[schedule.season.eq(season),'home_team'])|set(schedule.loc[schedule.season.eq(season),'away_team']))
    rows=[]
    for method in sorted(f.model.unique()):
        upcoming=f.loc[f.model.eq(method)&f.period.eq('game')];samples={t:np.zeros(draws.shape[1]) for t in teams};played={t:0. for t in teams}
        for r in completed.to_dict('records'):
            if r['home_score']==r['away_score']:continue
            played[r['home_team'] if r['home_score']>r['away_score'] else r['away_team']]+=1
        for r in upcoming.to_dict('records'):
            s=draws[int(r['draw_index'])];samples[r['home_team']]+=(s[:,0]>s[:,1]);samples[r['away_team']]+=(s[:,1]>s[:,0])
        for t in teams:
            rows.append(dict(team=t,method=method,current_wins=played[t],expected_remaining_wins=float(samples[t].mean()),expected_final_wins=float(samples[t].mean()+played[t]),
                final_wins_p10=float(np.quantile(samples[t]+played[t],.1)),final_wins_p90=float(np.quantile(samples[t]+played[t],.9)),
                assumption='Current strength held fixed; no future injury or playoff simulation'))
    p=store.folder(root,'season');pd.DataFrame(rows).to_parquet(p/'scenarios.parquet',index=False);store.publish(root,p,forecast_manifest_sha256=digest(fp/'manifest.json'),scenario_only=True)
