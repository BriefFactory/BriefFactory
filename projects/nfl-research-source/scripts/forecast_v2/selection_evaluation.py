"""Grade frozen selection universes. Hypothetical simulation is never an actual fill."""
import json
import numpy as np
import pandas as pd
from .evidence import digest
from .policies import adjudicate
from .evaluation import metrics


def evaluate_selection(root, outcomes):
    frames=[]; rejected=[]
    for path in sorted((root/'data/forecast-runs').glob('*/manifest.json')):
        folder=path.parent
        if not (folder/'selection-policy.json').exists(): continue
        try:
            meta=json.loads(path.read_text())
            if not meta.get('complete') or any(digest(folder/name)!=sha for name,sha in meta['files'].items()):
                raise ValueError('Invalid frozen run')
            review=pd.read_parquet(folder/'decision-review.parquet')
            if review.empty or 'game_id' not in review: continue
            policy=json.loads((folder/'selection-policy.json').read_text())
            registered=pd.Timestamp(policy['registered_at_utc'])
            rows=review.loc[review.game_id.notna()].copy()
            cutoff=pd.to_datetime(rows.kickoff_utc,utc=True)-pd.Timedelta(minutes=30)
            issued=pd.to_datetime(rows.selection_asof_utc,utc=True)
            rows=rows.loc[(issued<=cutoff)&(pd.Timestamp(meta['created_at_utc'])<=cutoff)&(issued>=registered)]
            rules=json.loads((folder/'contract-rules.json').read_text())
            for record in rows.to_dict('records'):
                record['result']=adjudicate(record,outcomes,rules)
                record['source_run']=folder.name
                frames.append(record)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            rejected.append(dict(run=folder.name,reason=type(exc).__name__))
    report=dict(status='COLLECTING_PROSPECTIVE_POLICY_EVIDENCE',policies={},qualified_policy_keys=[],
        actual_fills=False,live_orders_armed=False,rejected_runs=rejected)
    if not frames: return report
    allrows=pd.DataFrame(frames)
    # Last COMPLETE eligible publication for each event/policy; preserve its whole universe.
    latest=allrows.groupby(['policy_sha256','model_identity','game_id']).selection_asof_utc.transform('max')
    frozen=allrows.loc[allrows.selection_asof_utc.eq(latest)].drop_duplicates(
        ['policy_sha256','model_identity','game_id','venue','market_ticker','model'],keep='last')
    for (policy_id,model_id),universe in frozen.groupby(['policy_sha256','model_identity']):
        identity=policy_id+':'+model_id
        selected=universe.loc[universe.get('shadow_selected',pd.Series(False,index=universe.index)).fillna(False).eq(True)]
        settled=[]
        for row in selected.to_dict('records'):
            r=row['result']
            if r['status']=='SETTLED':
                row['won']=r['yes_won'] if row['paper_side']=='BUY_YES' else not r['yes_won']
                row['p_win']=row['p_yes'] if row['paper_side']=='BUY_YES' else 1-row['p_yes']
                row['pnl']=r['pnl_usd']; row['price_band']=f"{min(int(row['paper_entry_price']*5),4)*20}-{(min(int(row['paper_entry_price']*5),4)+1)*20}c"
                settled.append(row)
        frame=pd.DataFrame(settled)
        item=dict(candidate_rows=len(universe),selected=len(selected),settled=len(frame),
            void=sum(r['status']=='VOID' for r in selected.result),
            pending=sum(r['status']=='PENDING_VERIFICATION' for r in selected.result),slices={},qualified=False)
        if not frame.empty:
            groups=frame.groupby('game_id').agg(pnl=('pnl','sum'),stake=('stake_usd','sum'))
            rng=np.random.default_rng(606); indexes=rng.integers(0,len(groups),(1000,len(groups)))
            roi=groups.pnl.to_numpy()[indexes].sum(axis=1)/groups.stake.to_numpy()[indexes].sum(axis=1)
            item.update(n_games=len(groups),n_weeks=int(frame.week.nunique()),
                hypothetical_pnl_usd=float(frame.pnl.sum()),hit_rate=float(frame.won.mean()),
                game_cluster_roi_95_ci=np.quantile(roi,[.025,.975]).tolist())
            for dimension in ('paper_side','prop_family','model','price_band'):
                item['slices'][dimension]={str(k):dict(metrics(g.won,g.p_win,True),
                    hypothetical_pnl_usd=float(g.pnl.sum()),n_games=g.game_id.nunique()) for k,g in frame.groupby(dimension)}
            item['qualified']=len(frame)>=200 and len(groups)>=100 and frame.week.nunique()>=8 and item['game_cluster_roi_95_ci'][0]>0
            if item['qualified']: report['qualified_policy_keys'].append(identity)
        report['policies'][identity]=item
    return report
