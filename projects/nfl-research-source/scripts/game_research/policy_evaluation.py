"""Frozen game suggestions evaluated without inserting them into the paper journal."""
import json
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json
from forecast_research.evaluation import policy_gate,holm
from . import store,journal


def grade(root):
    cp,_=store.read(root,'context')
    if cp is None:return None
    labels=pd.read_parquet(cp/'features.parquet');sp,_=store.read(root,'settlements')
    settlements=json.loads((sp/'contracts.json').read_text()) if sp else {};rows=[];inventory={}
    model_ids={digest(p):json.loads(p.read_text()).get('model_identity','UNKNOWN') for p in (root/'data/game-research/forecasts').glob('*/manifest.json')}
    for p in (root/'data/game-research/suggestions').glob('*/manifest.json'):
        m=json.loads(p.read_text());boards=p.parent/'boards.json'
        if m['files'].get('boards.json')!=digest(boards):raise ValueError('Frozen game board changed')
        inventory[p.parent.name]=digest(p)
        for board in json.loads(boards.read_text()):
            for r in board['selected']:
                entry=dict(r,quote=r,scenario_entry_price=r['price'],scenario_fee=r.get('fee_per_contract',0),stake_usd=1.,line=r['market_line'])
                result=journal.grade(entry,labels,settlements)
                reviewed=m.get('rule_review_policy')=='EXPLICIT_CONTRACT_REVIEW_V1' and bool(r.get('contract_verified'))
                fresh=bool(pd.Timestamp(m['created_at_utc'])-pd.Timedelta(minutes=5)<=pd.Timestamp(r['observed_at_utc'])<=pd.Timestamp(m['created_at_utc'])<pd.Timestamp(r['kickoff_utc']))
                rows.append(dict(policy=m.get('policy_sha256','UNKNOWN'),model_identity=r.get('model_identity',model_ids.get(m.get('forecast_manifest_sha256'),'UNKNOWN')),prop_family='game_'+r['category'],period=r['period'],
                    side=r['side'],ticker=r['ticker'],game_id=r['game_id'],board_created_at=m['created_at_utc'],kickoff_utc=r['kickoff_utc'],
                    model_probability=r['model_probability'],status=result['status'],scenario_pnl=result['scenario_pnl'],actual=result['actual'],
                    reviewed=reviewed,fees_verified=r.get('fee_per_contract') is not None and bool(r.get('fee_series_sha256')),complete_universe='universe' in board,
                    fresh=fresh,actual_fill=False,promotion_eligible=False))
    f=pd.DataFrame(rows);summaries=[]
    if len(f):
        f=f.sort_values('board_created_at').drop_duplicates(['policy','model_identity','game_id','ticker','side'],keep='first')
        for keys,g in f.groupby(['policy','model_identity','prop_family','period','side']):
            settled=g.loc[g.status.isin(['WIN','LOSS','PUSH','PARTIAL_PAYOUT'])];decided=settled.loc[settled.status.isin(['WIN','LOSS'])]
            verified=settled.loc[settled.reviewed&settled.fees_verified&settled.fresh];lower=None;pvalue=1.
            if verified.game_id.nunique()>=2:
                clusters=verified.groupby('game_id').scenario_pnl.agg(['sum','count']).to_numpy();rng=np.random.default_rng(606)
                sampled=clusters[rng.integers(0,len(clusters),size=(2000,len(clusters)))].sum(axis=1)
                lower=float(np.quantile(sampled[:,0]/sampled[:,1],.025));delta=clusters[:,0]
                null=(rng.choice([-1,1],size=(10000,len(delta)))*delta).mean(axis=1)
                pvalue=float((1+(null>=delta.mean()).sum())/10001)
            e=dict(frozen_policy=keys[0]!='UNKNOWN',complete_candidate_universe=bool(g.complete_universe.all()),exact_event_rules=bool(g.reviewed.all()),
                fees_and_voids_verified=bool(g.fees_verified.all()),settlement_verified=bool(len(settled)==len(g)),settled_picks=len(settled),
                prospective_quotes=bool(g.fresh.all()),fresh_executable_prices=bool(g.fresh.all()),multiplicity_pass=False,game_cluster_roi_lower95=lower,pvalue=pvalue)
            summaries.append(dict(policy=keys[0],model_identity=keys[1],prop_family=keys[2],period=keys[3],side=keys[4],selected=len(g),stat_settled=len(settled),
                win_rate=float(decided.status.eq('WIN').mean()) if len(decided) else None,
                brier=float(((decided.model_probability-decided.status.eq('WIN').astype(float))**2).mean()) if len(decided) else None,
                gate=policy_gate(e,False),evidence=e))
    corrected=holm({i:r['evidence']['pvalue'] for i,r in enumerate(summaries)})
    for i,r in enumerate(summaries):r['evidence']['multiplicity_pass']=corrected[i];r['gate']=policy_gate(r['evidence'],False)
    out=store.folder(root,'policy-grades');f.to_parquet(out/'results.parquet',index=False);write_json(out/'summary.json',dict(scores=summaries,promoted=False,live_orders_armed=False,
        explanation='Exact venue settlement of archived suggestions; hypothetical returns never create paper entries or prove fills. Legacy unreviewed rules remain unverified.'))
    store.publish(root,out,source_boards=inventory,recipe_sha256=digest(__file__))
    return out
