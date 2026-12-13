"""Read-only projection ordering. A large gap or chance is not an eligible pick."""
import numpy as np
import pandas as pd
from gui_desktop.presentation import BINARY

SORTS=[('Kickoff time','kickoff'),('Game / matchup','game'),('Player A–Z','player'),
       ('Highest model estimate','high'),('Lowest model estimate','low'),
       ('Largest gap above the line','over_gap'),('Largest gap below the line','under_gap'),
       ('Highest Yes / over chance','over_chance'),('Highest No / under chance','under_chance')]


def ranks(forecasts,keys,markets,model,order,draws=None):
    if forecasts.empty or not keys:return [],pd.DataFrame()
    from paper_experiments.suggestions import comparator
    groups={k:g for k,g in forecasts.groupby(['player_id','game_id','prop_family'],sort=False)}
    rows=[];now=pd.Timestamp.now(tz='UTC')
    for i,key in enumerate(keys):
        group=groups[key];selected=group.loc[group.model.eq(model)];first=group.iloc[0]
        row=dict(index=i,player=first.display_name,game=' / '.join(sorted([str(first.team),str(first.opponent)])),kickoff=first.kickoff_utc,estimate=None,gap=None,yes=None,no=None,line=None,venue=None)
        if len(selected)==1:
            f=selected.iloc[0].to_dict();row['estimate']=f['predicted_mean']
            # Prefer the same venue displayed first. Never maximize over alternate lines.
            matches=markets.matched(f) if order in {'over_gap','under_gap','over_chance','under_chance'} else []
            matches=[q for q in matches if markets.status(q,now)=='Fresh' and comparator(q) in {'over','at_least'}]
            preferred=[q for q in matches if q.get('venue')=='kalshi'] or matches
            q=markets.representative(preferred,f['predicted_mean'])
            if q:
                line=float(q['market_line']);row.update(line=line,venue=q['venue'])
                if f['prop_family'] not in BINARY:row['gap']=f['predicted_mean']-line
                if draws is not None and pd.notna(f.get('draw_index')) and 0<=int(f['draw_index'])<len(draws):
                    values=draws[int(f['draw_index'])];p=float(np.mean(values>=line if comparator(q)=='at_least' else values>line))
                    row.update(yes=p,no=1-p)
        rows.append(row)
    frame=pd.DataFrame(rows)
    if frame.empty:return [],frame
    metric={'high':'estimate','low':'estimate','over_gap':'gap','under_gap':'gap','over_chance':'yes','under_chance':'no'}.get(order)
    if metric:
        ascending=order in {'low','under_gap'}
        ranked=frame.sort_values([metric,'kickoff','player'],ascending=[ascending,True,True],na_position='last',kind='stable')
    else:ranked=frame.sort_values({'game':['game','kickoff','player'],'player':['player','kickoff']}.get(order,['kickoff','player']),kind='stable')
    return ranked['index'].tolist(),frame
