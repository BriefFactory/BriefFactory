"""Keep every season candidate, including injured or departed players, until final labels exist."""
import json
import pandas as pd
import numpy as np
from forecast_v2.evidence import digest,write_json
from .pipeline import read,new_folder,publish
from .sources import read_asset
from .catalog import PROPS

def scenario_labels(values):
    """Unify report labels without reinterpreting or editing old forecast files."""
    return values.map(lambda value:'Unknown legacy scenario' if pd.isna(value) else
        f'Legacy fixed availability {float(value):g}' if isinstance(value,(int,float,np.number)) else str(value))

def grade(root):
    cf,cm=read(root,'context')
    paths=list((root/'data/football-research/season').glob('*/manifest.json'))
    if cf is None or not paths:return None
    h=pd.read_parquet(cf/'player-periods.parquet');h=h.loc[h.period.eq('game')]
    health=json.loads((cf/'source-health.json').read_text());frames=[]
    for path in paths:
        meta=json.loads(path.read_text());file=path.parent/'season-forecasts.parquet'
        if not meta.get('complete') or digest(file)!=meta['files'].get(file.name):raise ValueError('Season forecast evidence changed')
        f=pd.read_parquet(file);f['availability_scenario']=scenario_labels(f.availability_scenario)
        year=int(f.season.iloc[0]);rec=health[str(year)]['assets']['schedule']
        schedule=read_asset(root,rec);games=schedule.loc[schedule.season.eq(year)&schedule.game_type.eq('REG')]
        complete=bool(len(games) and games.home_score.notna().all() and games.away_score.notna().all() and set(games.game_id).issubset(set(h.loc[h.season.eq(year),'game_id'])))
        f['grade_status']='PENDING_SEASON_FINAL';f['official_outcome']=np.nan;f['absolute_error']=np.nan
        if complete:
            history=h.loc[h.season.eq(year)&h.game_id.isin(set(games.game_id))]
            from .season import observed_totals
            totals=observed_totals(history)
            conflicts=set(history.loc[~history.event_final,'player_id'])
            for s,g in f.groupby('prop_family'):
                actual=totals[s]
                valid=g.loc[~g.player_id.isin(conflicts)]
                # Complete season play evidence establishes zero opportunities for absent participants.
                values=valid.player_id.map(actual).fillna(0)
                f.loc[valid.index,'official_outcome']=values
                f.loc[valid.index,'absolute_error']=(valid.predicted_mean-values).abs()
                f.loc[valid.index,'grade_status']='SETTLED'
        f['source_run']=path.parent.name;frames.append(f)
    result=pd.concat(frames,ignore_index=True);folder=new_folder(root,'season-grades')
    result.to_parquet(folder/'results.parquet',index=False)
    scores=result.loc[result.grade_status.eq('SETTLED')].groupby(['season','prop_family','profile','model_identity','availability_scenario']).absolute_error.agg(['count','mean']).reset_index()
    write_json(folder/'summary.json',dict(scores=scores.to_dict('records'),promoted=False,
        limitation='Season scenarios require independent prospective season evidence; game-level sample counts do not approve them.'))
    publish(root,folder,dict(context_manifest_sha256=digest(cf/'manifest.json'),forecast_manifest_hashes={p.parent.name:digest(p) for p in paths}))
    return folder
