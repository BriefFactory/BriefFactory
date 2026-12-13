"""Verified full-game DNP also establishes non-participation in every game period."""
import pandas as pd
from forecast_v2.evidence import read_run
from .catalog import PROPS,PERIODS,code

def labels(root,context_folder):
    current=pd.read_parquet(context_folder/'outcomes.parquet')
    try:folder,_=read_run(root)
    except (ValueError,OSError):return current
    if folder is None:return current
    old=pd.read_parquet(folder/'outcomes.parquet')
    if not {'participation_flag','event_final','player_id','game_id','source_sha256'}.issubset(old):return current
    dnp=old.loc[old.participation_flag.eq('DNP')&old.event_final.eq(True)&old.source_sha256.notna()]
    dnp=dnp.drop_duplicates(['player_id','game_id']);add=[]
    for r in dnp.to_dict('records'):
        hit=current.loc[current.player_id.eq(r['player_id'])&current.game_id.eq(r['game_id'])]
        # Contradictory confirmed participation must remain unresolved, never overwritten.
        if (hit.event_final.eq(True)&hit.participation_flag.eq('PLAYED')).any():continue
        for stat,spec in PROPS.items():
            for period in PERIODS:
                add.append(dict(player_id=r['player_id'],game_id=r['game_id'],prop_family=code(stat,period),period=period,
                    scoring_rule_id=spec.scoring,official_outcome=0.,stat_observed=True,participation_flag='DNP',event_final=True,
                    source_sha256=r['source_sha256'],source_available_at_utc=r.get('source_available_at_utc')))
    if not add:return current
    combined=pd.concat([current,pd.DataFrame(add)],ignore_index=True)
    return combined.drop_duplicates(['player_id','game_id','prop_family','period','scoring_rule_id'],keep='last')
