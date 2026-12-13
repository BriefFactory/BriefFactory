"""Grade immutable suggested selections without inventing paper orders or fills."""
import json
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json
from .pipeline import read,new_folder,publish
from .evaluation import policy_gate,holm


def grade(root,forecast_results=None):
    if forecast_results is None:
        p,_=read(root,'grades');forecast_results=pd.read_parquet(p/'forecast-results.parquet') if p else pd.DataFrame()
    if len(forecast_results) and 'prospective_valid' not in forecast_results:forecast_results=forecast_results.assign(prospective_valid=False)
    columns=['forecast_id','official_outcome','grade_status','event_final','participation_flag','prospective_valid']
    labels={} if forecast_results.empty else forecast_results.loc[forecast_results.grade_status.eq('SETTLED'),columns].drop_duplicates('forecast_id').set_index('forecast_id').to_dict('index')
    from paper_experiments.core import read_entries
    reviews={(r.get('forecast_id'),r.get('venue'),r.get('market_ticker')):r for r in read_entries(root)}
    records=[];inventory={}
    for path in (root/'data/football-research/suggestions').glob('*/manifest.json'):
        meta=json.loads(path.read_text());board=path.parent/'boards.json'
        if meta['files'].get('boards.json')!=digest(board):raise ValueError('Frozen policy evidence changed')
        inventory[path.parent.name]=digest(path)
        for b in json.loads(board.read_text()):
            for r in b['selected']:
                label=labels.get(r['forecast_id'],{});y=label.get('official_outcome');status='PENDING';won=None
                if label.get('grade_status')=='SETTLED' and y is not None and np.isfinite(y):
                    yes=y>=r['market_line'] if r['comparator']=='at_least' else y>r['market_line']
                    won=bool(yes if r['side']=='yes' else not yes);status='STAT_SETTLED_CONTRACT_UNVERIFIED'
                price=r.get('price');fee=r.get('fee_per_contract');pnl=None if won is None or price is None or fee is None else float(won)-price-fee
                review=reviews.get((r['forecast_id'],r.get('venue'),r.get('market_ticker')),{});rule=review.get('rule',{})
                reviewed=bool(rule.get('verified') is True and review.get('market_line')==r['market_line'] and rule.get('comparator')==r['comparator'] and
                    pd.Timestamp(review['recorded_at_utc'])<pd.Timestamp(r['kickoff_utc']))
                settled=bool(reviewed and label.get('event_final') is True and label.get('grade_status')=='SETTLED')
                if settled and label.get('participation_flag')=='DNP' and rule.get('dnp')=='void':status='VOID';pnl=0.
                elif settled:status='VERIFIED_STAT_RULE_SETTLEMENT'
                fresh=bool(pd.Timestamp(meta['created_at_utc'])-pd.Timedelta(minutes=5)<=pd.Timestamp(r['quote_observed_at_utc'])<=pd.Timestamp(meta['created_at_utc'])<pd.Timestamp(r['kickoff_utc']))
                fresh=fresh and bool(r.get('quote_source_sha256')) and isinstance(r.get('available_size'),(int,float)) and r['available_size']>0
                records.append(dict(policy=meta.get('policy_sha256',meta.get('policy','UNKNOWN')),model_identity=r['model_identity'],
                    forecast_id=r['forecast_id'],game_id=r['game_id'],prop_family=r['prop_family'],side=r['side'],ticker=r.get('market_ticker'),
                    board_run=path.parent.name,board_created_at=meta['created_at_utc'],kickoff_utc=r['kickoff_utc'],quote_observed_at=r['quote_observed_at_utc'],
                    probability=r['probability'],won=won,status=status,scenario_profit_per_contract=pnl,cost=None if price is None or fee is None else price+fee,
                    complete_universe='universe' in b,fees_verified=bool(r.get('fee_evidence_sha256')) and reviewed,reviewed=reviewed,settled=settled,
                    fresh=fresh,forecast_cutoff_valid=bool(label.get('prospective_valid') is True),actual_fill=False,promotion_eligible=False))
    out=new_folder(root,'policy-grades');frame=pd.DataFrame(records);frame.to_parquet(out/'results.parquet',index=False);summaries=[]
    if len(frame):
        # One exposure per contract/policy/event; repeated refreshes are not new bets.
        frame=frame.sort_values('board_created_at').drop_duplicates(['policy','model_identity','game_id','ticker','side'],keep='first')
        for keys,g in frame.groupby(['policy','model_identity','prop_family','side']):
            s=g.loc[g.won.notna()];profit=s.dropna(subset=['scenario_profit_per_contract','cost']);lower=None
            if profit.game_id.nunique()>=2:
                clusters=profit.groupby('game_id')[['scenario_profit_per_contract','cost']].sum().to_numpy();rng=np.random.default_rng(606)
                res=clusters[rng.integers(0,len(clusters),size=(2000,len(clusters)))].sum(axis=1)
                lower=float(np.quantile(res[:,0]/res[:,1],.025))
            verified=s.loc[s.settled.eq(True)&s.fees_verified.eq(True)&s.fresh.eq(True)].dropna(subset=['scenario_profit_per_contract','cost'])
            pvalue=1.
            if verified.game_id.nunique()>=2:
                delta=verified.groupby('game_id').scenario_profit_per_contract.sum().to_numpy();rng=np.random.default_rng(606)
                null=(rng.choice([-1,1],size=(10000,len(delta)))*delta).mean(axis=1)
                pvalue=float((1+(null>=delta.mean()).sum())/10001)
            e=dict(frozen_policy=len(keys[0])==64,complete_candidate_universe=bool(g.complete_universe.all()),
                prospective_quotes=bool(g.forecast_cutoff_valid.all() and (pd.to_datetime(g.quote_observed_at,utc=True)<pd.to_datetime(g.kickoff_utc,utc=True)).all()
                    and (pd.to_datetime(g.board_created_at,utc=True)<pd.to_datetime(g.kickoff_utc,utc=True)).all()),
                fresh_executable_prices=bool(g.fresh.all()),exact_event_rules=bool(g.reviewed.all()),fees_and_voids_verified=bool(g.fees_verified.all()),multiplicity_pass=False,
                settlement_verified=bool(len(g) and g.settled.all()),settled_picks=len(verified),game_cluster_roi_lower95=lower,
                n_games=int(verified.game_id.nunique()),pvalue=pvalue)
            summaries.append(dict(policy=keys[0],model_identity=keys[1],prop_family=keys[2],side=keys[3],selected=len(g),stat_settled=len(s),
                win_rate=float(s.won.astype(float).mean()) if len(s) else None,
                brier=float(((s.probability-s.won.astype(float))**2).mean()) if len(s) else None,
                conditional_scenario_roi_lower95=lower,evidence=e,gate=policy_gate(e,False)))
    corrected=holm({i:r['evidence']['pvalue'] for i,r in enumerate(summaries)})
    for i,r in enumerate(summaries):
        r['evidence']['multiplicity_pass']=corrected[i];r['gate']=policy_gate(r['evidence'],False)
    write_json(out/'summary.json',dict(scores=summaries,promoted=False,live_orders_armed=False,
        explanation='All frozen board selections retained. Stat outcomes and hypothetical returns are separate from verified contract settlement or fills. Legacy missing fee/rule evidence remains unverified.'))
    publish(root,out,dict(source_boards=inventory,recipe_sha256=digest(__file__),promoted=False))
    return out,summaries
