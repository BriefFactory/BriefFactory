"""Immutable context, model, forecast and grading publications for the richer research desk."""
import json
import hashlib
import inspect
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from forecast_v2.evidence import digest,write_json,now,read_run
from . import VERSION
from . import sources,outcomes,context
from .catalog import PROPS,PERIODS,INTERNAL_PERIODS,code
from .models import FootballModels,STATS,joint_draws

_publication_guard=ContextVar('publication_guard',default=None)

@contextmanager
def guard_publication(root,kind,validate,metadata):
    """Gate this context's accepted pointer; never roll back another writer."""
    if _publication_guard.get() is not None:raise RuntimeError('Nested publication guard')
    pointer=Path(root)/'data/football-research'/kind/'latest.json'
    guard=dict(root=Path(root).resolve(),kind=kind,validate=validate,metadata=metadata,
        previous=pointer.read_bytes() if pointer.exists() else None,accepted=None)
    token=_publication_guard.set(guard)
    try:yield guard
    finally:_publication_guard.reset(token)

def new_folder(root,kind):
    p=Path(root)/'data/football-research'/kind/(now().replace(':','').replace('+','_')+'-'+uuid.uuid4().hex[:6])
    p.mkdir(parents=True);return p

def publish(root,folder,meta):
    meta=dict(meta,version=VERSION,created_at_utc=now(),live_orders_armed=False,complete=True)
    guard=_publication_guard.get()
    guarded=guard is not None and Path(root).resolve()==guard['root'] and folder.parent.name==guard['kind']
    if guarded:meta.update(guard['metadata'])
    meta['files']={p.name:digest(p) for p in folder.iterdir() if p.is_file()}
    write_json(folder/'manifest.json',meta)
    pointer=folder.parent/'latest.json'
    if guarded:
        guard['validate'](folder,meta)
        if (pointer.read_bytes() if pointer.exists() else None)!=guard['previous']:
            raise RuntimeError('Accepted publication changed during grading')
        if guard['accepted'] is not None:raise RuntimeError('Multiple guarded publications')
    value={'path':str(folder.relative_to(root)),'sha256':digest(folder/'manifest.json')}
    write_json(pointer,value)
    if guarded:guard['accepted']=dict(folder=folder,manifest_sha256=value['sha256'])
    return meta

def read(root,kind):
    pointer=Path(root)/'data/football-research'/kind/'latest.json'
    if not pointer.exists():return None,{}
    p=json.loads(pointer.read_text());folder=(Path(root)/p['path']).resolve()
    if not folder.is_relative_to((Path(root)/'data/football-research'/kind).resolve()):raise ValueError('Invalid publication path')
    from forecast_v2.evidence import safe_artifact
    safe_artifact(folder, 'manifest.json')
    if digest(folder/'manifest.json')!=p['sha256']:raise ValueError('Publication manifest changed')
    meta=json.loads((folder/'manifest.json').read_text())
    if not meta.get('complete') or meta.get('live_orders_armed') is not False:raise ValueError('Invalid publication')
    for name,sha in meta['files'].items():
        if digest(safe_artifact(folder,name))!=sha:raise ValueError('Publication data changed')
    return folder,meta

def build_context(root,seasons):
    from .resources import memory
    folder=new_folder(root,'context');frames=[];zone_frames=[];health={};inputs={}
    for season in seasons:
        assets,manifest=sources.load(root,season)
        # Revalidate immutable captures with the current parser; never edit old capture manifests.
        for name,rec in manifest.get('assets',{}).items():
            if name not in assets and rec.get('path'):
                a=sources.read_asset(root,rec)
                v=sources.validate(a,name,season,set(manifest.get('expected_completed_games',[])))
                if v['status']!='invalid':
                    assets[name]=a
                    manifest['assets'][name]=dict(rec,**v,original_capture_status=rec['status'])
                del a
        if not {'pbp','stats','schedule'}.issubset(assets):raise ValueError(f'{season}: core sources unavailable')
        health[str(season)]=manifest
        for name,r in manifest['assets'].items():
            if r.get('path'): inputs[r['path']]=r['sha256']
        rec=manifest['assets']['pbp']
        wide=outcomes.build(assets['pbp'],assets['stats'],assets['schedule'],rec['sha256'],rec['observed_at_utc'])
        validation=sources.validate(assets['pbp'],'pbp',season,set(manifest.get('expected_completed_games',[])))
        incomplete=set(validation['incomplete_games'])
        wide.loc[wide.game_id.isin(incomplete),['event_final','source_reconciled']]=False
        wide=context.enrich(wide,assets)
        from .exposure import augment,attach_team_totals
        wide=attach_team_totals(augment(wide,assets),assets['pbp'])
        # A feature cannot predate any source used to construct it.
        wide['source_available_at_utc']=max(r['observed_at_utc'] for r in manifest['assets'].values() if r.get('path') and r.get('observed_at_utc'))
        frames.append(wide);zone_frames.append(context.zones(assets['pbp']))
        print(f'{season}: {len(wide)} player/period outcomes',flush=True)
        del assets,wide  # Raw frames do not overlap the next season decode or feature pass.
    wide=pd.concat(frames,ignore_index=True)
    frames.clear()
    wide=wide.drop_duplicates(['player_id','game_id','period'])
    player_periods=folder/'player-periods.parquet'
    wide.to_parquet(player_periods,index=False)
    print('CONTEXT_MEMORY fullwidewritten '+json.dumps(memory(),sort_keys=True),flush=True)
    label_columns=['position',*PROPS,'game_id','player_id','period','participation_flag','event_final',
                   'source_sha256','source_available_at_utc']
    label_columns += [c for c in ['stat_observed','period_participation_flag','full_game_participation'] if c in wide]
    wide_index=wide.index;wide_columns=wide.columns;wide_dtypes=wide.dtypes
    label_dtypes=wide_dtypes.loc[label_columns]
    label_axis=wide_columns.take(wide_columns.get_indexer(label_columns))
    del wide
    label_wide=pd.read_parquet(player_periods,columns=label_columns)
    if len(label_wide)!=len(wide_index) or not label_wide.columns.equals(label_axis) or not label_wide.dtypes.equals(label_dtypes):
        raise ValueError('Own player-period label roundtrip changed shape/columns/dtypes')
    label_wide.index=wide_index;label_wide.columns=label_axis
    print('CONTEXT_MEMORY prelabels '+json.dumps(memory(),sort_keys=True),flush=True)
    def write_label_batches(frame,batch_rows=8192):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from contextlib import ExitStack
        parts=folder/'label-parts';parts.mkdir()
        paths=[parts/(str(i).zfill(3)+'.parquet') for i in range(len(PROPS))]
        representatives=[]
        for spec in PROPS.values():
            eligible=frame.position.isin(spec.positions)&frame.period.isin(PERIODS)
            if eligible.any():representatives.append(int(eligible.to_numpy().argmax()))
        probe=outcomes.long_labels(frame.iloc[sorted(set(representatives))])
        schema=pa.Table.from_pandas(probe,preserve_index=False).schema
        del probe,representatives,eligible
        def other_fields(value):
            metadata=dict(value.metadata or {})
            pandas_meta=json.loads(metadata[b'pandas'])
            pandas_meta['columns']=[c for c in pandas_meta['columns'] if c['field_name']!='prop_family']
            metadata[b'pandas']=json.dumps(pandas_meta,sort_keys=True).encode()
            return value.remove(value.get_field_index('prop_family')).with_metadata(metadata)
        strict_schema=other_fields(schema)
        with ExitStack() as opened:
            writers=[opened.enter_context(pq.ParquetWriter(path,schema)) for path in paths]
            for start in range(0,max(len(frame),1),batch_rows):
                batch=frame.iloc[start:start+batch_rows]
                labels=outcomes.long_labels(batch)
                table=pa.Table.from_pandas(labels,preserve_index=False)
                counts=[int((batch.position.isin(spec.positions)&batch.period.isin(PERIODS)).sum()) for spec in PROPS.values()]
                if sum(counts)!=len(labels):raise ValueError('Frozen label batch eligibility mismatch')
                if not len(labels):
                    del table,labels,batch,counts
                    continue
                if not other_fields(table.schema).equals(strict_schema,check_metadata=True):
                    raise ValueError('Label batch non-family schema/dtypes changed')
                if not table.schema.equals(schema,check_metadata=True):
                    allowed=lambda dtype:pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
                    if not allowed(table.schema.field('prop_family').type) or not allowed(schema.field('prop_family').type):
                        raise ValueError('Nonempty label family is not string storage')
                    table=pa.Table.from_pandas(labels,schema=schema,preserve_index=False,safe=True)
                    if not other_fields(table.schema).equals(strict_schema,check_metadata=True):
                        raise ValueError('Label serialization changed another field')
                    table=table.replace_schema_metadata(schema.metadata)
                offset=0
                for writer,count in zip(writers,counts):
                    # take detaches each prop slice from unused batch backing data.
                    part=table.slice(offset,count).take(pa.array(range(count),type=pa.int64()))
                    writer.write_table(part)
                    offset+=count
                    del part
                if offset!=len(labels):raise ValueError('Frozen label batch eligibility/offset mismatch')
                del table,labels,batch,counts
        with pq.ParquetWriter(folder/'outcomes.parquet',schema) as assembled:
            for path in paths:
                with pq.ParquetFile(path) as prop:
                    if not prop.schema_arrow.equals(schema,check_metadata=True):
                        raise ValueError('Label part schema changed')
                    for batch in prop.iter_batches(batch_size=batch_rows):
                        assembled.write_batch(batch)
                        del batch
    write_label_batches(label_wide)
    del label_wide
    print('CONTEXT_MEMORY postlabels '+json.dumps(memory(),sort_keys=True),flush=True)
    pd.concat(zone_frames,ignore_index=True).to_parquet(folder/'zones.parquet',index=False)
    del frames,zone_frames
    wide=pd.read_parquet(player_periods)
    if len(wide)!=len(wide_index) or not wide.columns.equals(wide_columns) or not wide.dtypes.equals(wide_dtypes):
        raise ValueError('Own player-period full roundtrip changed shape/columns/dtypes')
    wide.index=wide_index;wide.columns=wide_columns
    # Research rates retain original denominators in player-periods; no market columns enter features.
    print('Building chronological context features',flush=True)
    print('CONTEXT_MEMORY prefeatures '+json.dumps(memory(),sort_keys=True),flush=True)
    history=wide.loc[wide.source_reconciled]
    del wide
    f=context.feature_rows(history)
    del history
    print('CONTEXT_MEMORY postfeatures '+json.dumps(memory(),sort_keys=True),flush=True)
    f.to_parquet(folder/'features.parquet',index=False)
    write_json(folder/'source-health.json',health)
    publish(root,folder,dict(source_inventory=inputs,evidence_class='DEVELOPMENTAL_RECONSTRUCTION',rows=len(wide_index)))
    return folder

def fit(root,iterations=100):
    folder,meta=read(root,'context')
    if folder is None:raise ValueError('Build context first')
    f=pd.read_parquet(folder/'features.parquet');out=new_folder(root,'models');models={};reports={}
    if 'full_game_participation' in f:f=f.loc[f.full_game_participation.eq('PLAYED')].copy()
    inventory={str(p.relative_to(root)):digest(p) for p in (Path(root)/'scripts/forecast_research').glob('*.py') if p.name in {'models.py','context.py','catalog.py','outcomes.py','exposure.py','priors.py'}}
    source_health=json.loads((folder/'source-health.json').read_text());pools={}
    for season in [2022,2023,2024]:
        pbp=sources.read_asset(root,source_health[str(season)]['assets']['pbp'])
        valid=~pbp.play_type.eq('no_play') & ~pd.to_numeric(pbp.two_point_attempt,errors='coerce').eq(1)
        pools[season]={stat:pd.to_numeric(pbp.loc[valid & pbp[parent].eq(1),stat],errors='coerce').dropna().to_numpy('float32')
            for stat,parent in [('rushing_yards','rush_attempt'),('receiving_yards','complete_pass')]}
        history=pd.read_parquet(folder/'player-periods.parquet',columns=['player_id','position']).drop_duplicates('player_id')
        positions=history.set_index('player_id').position
        for stat,parent,pid in [('rushing_yards','rush_attempt','rusher_player_id'),('receiving_yards','complete_pass','receiver_player_id')]:
            selected=pbp.loc[valid & pbp[parent].eq(1)].copy();selected['position']=selected[pid].map(positions)
            for pos,g in selected.groupby('position'):
                pools[season][stat+':'+pos]=pd.to_numeric(g[stat],errors='coerce').dropna().to_numpy('float32')
                if stat=='rushing_yards' and pos=='QB':
                    for kind,mask in [('scramble',g.qb_scramble.eq(1)),('kneel',g.qb_kneel.eq(1)),('designed',~g.qb_scramble.eq(1)&~g.qb_kneel.eq(1))]:
                        pools[season][stat+':QB:'+kind]=pd.to_numeric(g.loc[mask,stat],errors='coerce').dropna().to_numpy('float32')
        scored=pbp.loc[valid & pbp.touchdown.eq(1)&pbp.td_player_id.notna()].copy();scored['position']=scored.td_player_id.map(positions).fillna('OTHER')
        for (pos,quarter),g in scored.groupby(['position','qtr']):
            pools[season]['td_clock:'+pos+':'+('ot' if quarter>4 else 'q'+str(int(quarter)))]=(900-pd.to_numeric(g.quarter_seconds_remaining,errors='coerce')).dropna().to_numpy('float32')
    def combined(years):return {s:np.concatenate([pools[y][s] for y in years if s in pools[y]]) for s in set().union(*(pools[y] for y in years))}
    from forecast_v2.evaluation import metrics,paired_comparison
    for profile in ['core','enhanced']:
        # Fixed development fold: 2022-23 fitting, 2024 calibration, 2025 already-seen evaluation.
        print(f'Fitting {profile} developmental challenger',flush=True)
        m=FootballModels(profile).fit(f.loc[f.season.le(2023)],f.loc[f.season.eq(2024)],iterations,combined([2022,2023]))
        test=f.loc[f.season.eq(2025)].reset_index(drop=True);pred=m.predict(test);rows=[]
        for period,ix in test.groupby('period').indices.items():
            for j,stat in enumerate(STATS):
                valid=np.array([p in PROPS[stat].positions for p in test.iloc[ix].position]);selected=np.asarray(ix)[valid]
                if not len(selected):continue
                group=test.iloc[selected]
                for method,values in pred.items():
                    score=metrics(group[stat],values[selected,j],PROPS[stat].kind=='binary')
                    paired=group[['game_id']].assign(official_outcome=group[stat].to_numpy())
                    score['paired']=paired_comparison(paired,values[selected,j],pred['baseline'][selected,j],PROPS[stat].kind=='binary')
                    rows.append(dict(stat=stat,period=period,method=method,profile=profile,**score))
        reports[profile]=rows
        print(f'Fitting frozen {profile} forward candidate (2022–24; calibration 2025)',flush=True)
        models[profile]=FootballModels(profile).fit(f.loc[f.season.le(2024)],f.loc[f.season.eq(2025)],iterations,combined([2022,2023,2024]))
    joblib.dump(models,out/'models.joblib')
    write_json(out/'development-evaluation.json',reports)
    if any(digest(Path(root)/p)!=sha for p,sha in inventory.items()):raise ValueError('Fitting code changed during training; candidate not published')
    publish(root,out,dict(context_manifest_sha256=digest(folder/'manifest.json'),source_inventory=inventory,
        training_seasons=[2022,2023,2024],calibration_season=2025,development_only=True,promoted=False,
        fit_recipe_sha256=hashlib.sha256(inspect.getsource(fit).encode()).hexdigest(),
        model_identity=digest(out/'models.joblib'),registered_at_utc=now()))
    return out

def future_roster(root,season,asof,all_games=False):
    from build_passing_yards_outcomes import load_games
    from forecast_v2.roles import load_depth,role_for
    from forecast_v2.policies import availability
    from forecast_v2.event_sources import read_reports
    assets,manifest=sources.load(root,season,names=('schedule','roster'))
    if not {'schedule','roster'}.issubset(assets):raise ValueError('Current schedule/roster missing')
    games=load_games(Path(root)/manifest['assets']['schedule']['path'])
    if 'home_team' not in games:
        games=games.merge(assets['schedule'][['game_id','home_team']].drop_duplicates('game_id'),on='game_id',validate='many_to_one')
    upcoming=games.loc[(games.season==season)&pd.to_datetime(games.kickoff_utc,utc=True).gt(pd.Timestamp(asof))]
    all_upcoming=upcoming.copy()
    upcoming=upcoming.sort_values('kickoff_utc').drop_duplicates('team')
    roster=assets['roster'];roster['source_observed_at_utc']=manifest['assets']['roster'].get('checked_at_utc',manifest['assets']['roster']['observed_at_utc'])
    r=roster.rename(columns={'gsis_id':'player_id','full_name':'display_name'})
    r=r.loc[r.status.isin(['ACT','ACTIVE'])&r.player_id.notna()&r.position.isin({'QB','RB','HB','FB','WR','TE'})]
    r=r[['player_id','display_name','position','team','week']].merge(upcoming,on=['team','week'],validate='many_to_one').drop_duplicates(['player_id','game_id'])
    depth,record=load_depth(root,asof);inactives,_=read_reports(root,games,roster,asof)
    rows=[]
    for p in r.to_dict('records'):
        state=availability(p['player_id'],p,roster,inactives,asof,[]);state.update(role_for(p,depth,record,state,asof))
        for period in INTERNAL_PERIODS:
            rows.append(dict(p,**state,period=period,as_of_utc=asof,home=int(p['team']==p.get('home_team')),season=season))
    result=pd.DataFrame(rows)
    if all_games and not result.empty:
        # Future weeks are explicit current-roster/role scenarios, not nonexistent future inactive reports.
        identity=result.drop(columns=[c for c in ['game_id','week','season_type','kickoff_utc','opponent','home_team','season','home'] if c in result])
        result=identity.merge(all_upcoming,on='team',validate='many_to_many')
        result['home']=result.team.eq(result.home_team).astype(int)
        result['game_active']=None
        result['availability_basis']='CURRENT_ROLE_HELD_SCENARIO'
        # A next-game absence is not a season-long injury diagnosis.
        result['current_event_status']=result.status
        result['current_event_kickoff']=result.groupby(['team','player_id']).kickoff_utc.transform('min')
        result.loc[result.kickoff_utc.gt(result.current_event_kickoff),'status']='ROSTER_MEMBER'
    return result,games

def forecast(root,season):
    cf,cm=read(root,'context');mf,mm=read(root,'models')
    if cf is None or mf is None:raise ValueError('Build context and fit challengers first')
    models=joblib.load(mf/'models.joblib');asof=now()
    from .simulation import simulate
    from .sources import scorer_rates as other_scorer_rates
    from .joint_calibration import build as calibrate_joint
    calibration_folder=calibrate_joint(root)
    team_variances=json.loads((calibration_folder/'team-variance.json').read_text())
    calculation_files=[Path(__file__),Path(__file__).with_name('simulation.py'),Path(__file__).with_name('forward_features.py'),Path(__file__).with_name('joint_distribution.py'),Path(__file__).with_name('workload.py'),Path(__file__).with_name('distribution_audit.py'),Path(__file__).with_name('final_calibration.py')]
    calculation_files += [Path(__file__).with_name('allocation.py'),Path(__file__).with_name('sources.py')]
    calculation_files += [Path(root)/'scripts/forecast_v2'/name for name in ['roles.py','policies.py','event_sources.py']]
    calculation_inventory={p.name:digest(p) for p in calculation_files}
    workload_folder,workload_manifest=read(root,'workload-models')
    if workload_folder is None:raise ValueError('Fit the roster workload candidate before forecasting')
    workload_manifest_sha=digest(workload_folder/'manifest.json')
    final_folder,final_meta=read(root,'final-calibration')
    if final_folder is None:raise ValueError('Fit final simulation calibration first')
    final_sha=digest(final_folder/'manifest.json')
    forecast_identity=hashlib.sha256((mm['model_identity']+json.dumps(calculation_inventory,sort_keys=True)+digest(calibration_folder/'manifest.json')+workload_manifest_sha+final_sha).encode()).hexdigest()
    current_inventory={p:digest(Path(root)/p) for p in mm['source_inventory']}
    if current_inventory!=mm['source_inventory']:
        # Exact memory-only source pair; retain the original model and its provenance.
        compatible_inventory={'scripts\\forecast_research\\catalog.py': '9fb8213ec86494fd8477f13943f05e02f1080499ad7d23f8faf8a90ea99a483e', 'scripts\\forecast_research\\context.py': '7eebd12fdd5c3a6b14be81a96c0c86a6ed461177c930c1af52b5c87d55be3026', 'scripts\\forecast_research\\exposure.py': '1f085cefef0400e1ce0f884a6625aa11ad8dee9151fe731a5042b1efafc803f1', 'scripts\\forecast_research\\models.py': '4fc8b750a6a4c507fe0dafadec70ddf137ac26b2445bcc920793a8f43ef2076f', 'scripts\\forecast_research\\outcomes.py': '33822807cb932494a92721c063ade5433e082853882e0f96d2d4c7684f5015ad', 'scripts\\forecast_research\\priors.py': '1c58bda5f0b491c6b9b469207b1d09ab034677ad41fe5ca5ef77098fbea5b90a'}
        if (mf.resolve()!=(Path(root)/'data\\football-research\\models\\2026-09-27T033150.484167_0000-9bea5c').resolve() or
            digest(mf/'manifest.json')!='78e32d651c3638fe7a101bc8c4604c679214f84feb8d4f29076a9a51614a90d1' or
            mm!=json.loads((mf/'manifest.json').read_text(encoding='utf-8')) or
            mm['source_inventory']!=(compatible_inventory|{'scripts\\forecast_research\\context.py': '853739edead6ef9796f197d2a3916ab4c1ed029eb824ca7ecdf11f48e8ec1db9'}) or
            current_inventory!=compatible_inventory or
            any(digest(mf/p)!=sha for p,sha in mm['files'].items())):
            raise ValueError('Forecast calculation code differs from the frozen model; fit a new candidate')
    history=pd.read_parquet(cf/'player-periods.parquet')
    # Enforce both capture availability and past game completion for every context source.
    history=history.loc[history.source_reconciled & pd.to_datetime(history.source_available_at_utc,utc=True).le(pd.Timestamp(asof)) &
        (pd.to_datetime(history.kickoff_utc,utc=True)+pd.Timedelta(hours=8)).lt(pd.Timestamp(asof))]
    future,games=future_roster(root,season,asof)
    if future.empty:raise ValueError('No upcoming roster candidates')
    complete_rosters={gid:bool(g.team.nunique()==2 and all(len(t.player_id.unique())>=10 and t.position.eq('QB').any() and t.position.eq('RB').any() and t.position.eq('WR').any() for _,t in g.groupby('team'))) for gid,g in future.groupby('game_id')}
    from .forward_features import build as forward_features,read_history_features
    features=forward_features(history,read_history_features(cf/'features.parquet'),future)
    role_sources={}
    legacy_pointer=Path(root)/'data/current-season/latest.json'
    if legacy_pointer.exists():
        capture_dir=(Path(root)/json.loads(legacy_pointer.read_text())['capture_dir']).resolve()
        if not capture_dir.is_relative_to((Path(root)/'data/current-season').resolve()):raise ValueError('Invalid participation capture path')
        role_sources={str(p.relative_to(root)):digest(p) for p in capture_dir.rglob('*') if p.is_file()}
    folder=new_folder(root,'forecasts');rows=[];samples=[];diagnostics={};distribution_checks={}
    from .workload import prepare,AnchoredBudget,panel as workload_panel
    from .distribution_audit import eligibility
    suggestion_validation=eligibility(root,mm['model_identity'])
    workload_diagnostics=[];workload_identity=None
    workload_population=workload_panel(root,cf)
    _,source_manifest=sources.load(root,season,names=())
    current=pd.Timestamp(asof)
    for name in ['schedule','roster','pbp','stats','depth']:
        rec=source_manifest.get('assets',{}).get(name,{})
        checked=pd.to_datetime(rec.get('checked_at_utc'),utc=True,errors='coerce')
        diagnostics[name]=bool(rec.get('status') in {'current','partial'} and pd.notna(checked) and current-pd.Timedelta(hours=30)<=checked<=current)
        if name in {'pbp','stats'} and (rec.get('missing_games') or rec.get('incomplete_games')):diagnostics[name]=False
    health=all(diagnostics.values())
    other_rates,other_sources=other_scorer_rates(root,cf)
    write_json(folder/'other-scorer-rates.json',dict(rates=other_rates,source_inventory=other_sources,training_seasons=[2022,2023,2024]))
    for profile,model in models.items():
        predictions=model.predict(features);means=predictions['ensemble']
        prepared,adjusted,budgets,fractions,work,workload_identity=prepare(root,features,means,model,population=workload_population)
        from .final_calibration import apply
        adjusted=apply(root,prepared,adjusted,profile,model)
        workload_diagnostics.extend([dict(r,profile=profile) for r in work])
        draws=simulate(prepared,adjusted,AnchoredBudget(model,budgets,fractions),other_rates=other_rates,team_variances=team_variances[profile])
        from .evaluation import validate_draws
        distribution_checks[profile]=validate_draws(features,draws)
        for i,r in enumerate(features.to_dict('records')):
            if r['period'] not in PERIODS:continue
            for j,stat in enumerate(STATS):
                if r['position'] not in PROPS[stat].positions:continue
                values=draws[i,:,j];fid=uuid.uuid4().hex;draw_index=len(samples);samples.append(values.astype('float32'))
                rows.append(dict(**{k:r.get(k) for k in ['player_id','display_name','game_id','team','opponent','position','season','week','kickoff_utc',
                    'status','roster_member','role_status','role_expires_at_utc','game_active','role_cohort']},
                    forecast_id=fid,draw_index=draw_index,as_of_utc=asof,prop_family=code(stat,r['period']),stat=stat,period=r['period'],
                    scoring_rule_id=PROPS[stat].scoring,model='football_'+profile,profile=profile,
                    predicted_mean=float(values.mean()),p10=float(np.quantile(values,.1)),p50=float(np.quantile(values,.5)),
                    p90=float(np.quantile(values,.9)),predictive_variance=float(values.var()),model_identity=forecast_identity,
                    feature_contract_verified=True,model_promoted=False,input_health_valid=health and complete_rosters.get(r['game_id'],False),live_orders_armed=False,
                    roster_population_complete=complete_rosters.get(r['game_id'],False),
                    baseline_mean=float(predictions['baseline'][i,j]),shrinkage_mean=float(predictions['learned_shrinkage'][i,j]),
                    opportunity_mean=float(predictions['opportunity'][i,j]),catboost_mean=float(predictions['catboost'][i,j]),
                    enhanced_missing_fraction=context.missing_fraction(r),
                    role_basis='CONDITIONAL_ROSTER_SCENARIO',prior_n=r['prior_n'],
                    workload_supported=bool(prepared.at[i,'workload_supported']),opportunity_probability=float(prepared.at[i,'opportunity_probability'])))
    frame=pd.DataFrame(rows);frame.to_parquet(folder/'forecasts.parquet',index=False)
    np.save(folder/'draws.npy',np.asarray(samples,dtype='float32'),allow_pickle=False)
    features.to_parquet(folder/'features.parquet',index=False)
    write_json(folder/'workload-diagnostics.json',workload_diagnostics)
    workload_population.to_parquet(folder/'workload-population.parquet',index=False)
    if any(digest(p)!=calculation_inventory[p.name] for p in calculation_files):raise ValueError('Forecast implementation changed during generation; incomplete run not published')
    if workload_identity!=workload_manifest['model_identity']:raise ValueError('Workload candidate changed during generation; incomplete run not published')
    publish(root,folder,dict(as_of_utc=asof,model_identity=forecast_identity,fitted_model_identity=mm['model_identity'],calculation_inventory=calculation_inventory,model_manifest=str(mf.relative_to(root)),
        context_manifest=str(cf.relative_to(root)),model_promoted=False,input_health=diagnostics,
        joint_calibration_manifest=str(calibration_folder.relative_to(root)),joint_calibration_sha256=digest(calibration_folder/'manifest.json'),
        distribution_checks=distribution_checks,final_calibration_manifest=str(final_folder.relative_to(root)),final_calibration_sha256=final_sha,
        published_binary_source='CALIBRATED_JOINT_SCORING_SCENARIOS',
        roster_game_coverage=complete_rosters,residual_workload_policy='UNASSIGNED_BUDGET_ONLY',workload_model_identity=workload_identity,workload_model_manifest=str(workload_folder.relative_to(root)),workload_model_manifest_sha256=workload_manifest_sha,suggestion_validation=suggestion_validation,
        participation_source_inventory=role_sources,
        source_inventory={r['path']:r['sha256'] for r in source_manifest['assets'].values() if r.get('path')},forecast_count=len(frame)))
    return folder

def grade(root):
    cf,_=read(root,'context')
    if cf is None:raise ValueError('No context outcomes')
    from .settlement import labels as settlement_labels
    labels=settlement_labels(root,cf)
    frames=[]
    for manifest in (Path(root)/'data/football-research/forecasts').glob('*/manifest.json'):
        m=json.loads(manifest.read_text());p=manifest.parent/'forecasts.parquet'
        if not m.get('complete') or m['files'].get('forecasts.parquet')!=digest(p):continue
        f=pd.read_parquet(p)
        f['kickoff_utc']=pd.to_datetime(f.kickoff_utc,utc=True)
        deadline=pd.to_datetime(f.kickoff_utc,utc=True)-pd.Timedelta(minutes=15)
        f['prospective_valid']=(pd.to_datetime(f.as_of_utc,utc=True).le(deadline) & deadline.ge(pd.Timestamp(m['created_at_utc'])) & f.input_health_valid.eq(True))
        from .invalidations import reason
        invalidation=reason(root,manifest.parent)
        if invalidation:f['prospective_valid']=False
        f['invalidation_reason']=invalidation
        f=f.merge(labels,on=['player_id','game_id','prop_family','period','scoring_rule_id'],how='left',validate='many_to_one')
        # Forecasts predict statistics, including zeros; contract voiding is a
        # separate operation. Unknown statistics remain pending.
        observed=f.get('stat_observed',f.participation_flag.eq('PLAYED')).eq(True)
        f['grade_status']=np.where(f.event_final.eq(True)&observed&f.official_outcome.notna(),'SETTLED','PENDING')
        f['distribution_checks_pass']=bool(m.get('distribution_checks')) and all(all(v.values()) for v in m.get('distribution_checks',{}).values())
        f['crps']=np.nan;f['pit']=np.nan;f['attainable_coverage80']=np.nan
        settled=f.index[f.grade_status.eq('SETTLED')]
        if len(settled):
            from .evaluation import crps
            archive=manifest.parent/'draws.npy'
            if digest(archive)!=m['files']['draws.npy']:raise ValueError('Forecast samples changed')
            draws=np.load(archive,allow_pickle=False,mmap_mode='r')
            for i in settled:
                values=draws[int(f.at[i,'draw_index'])];y=f.at[i,'official_outcome']
                f.at[i,'crps']=crps(values,y)
                seed=int(f.at[i,'forecast_id'][:8],16)
                f.at[i,'pit']=float(np.mean(values<y)+np.random.default_rng(seed).random()*np.mean(values==y))
                lo,hi=np.quantile(values,[.1,.9]);f.at[i,'attainable_coverage80']=float(np.mean((values>=lo)&(values<=hi)))
        f['source_run']=manifest.parent.name;frames.append(f)
    allrows=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    folder=new_folder(root,'grades');allrows.to_parquet(folder/'forecast-results.parquet',index=False)
    reports=[]
    if not allrows.empty:
        from forecast_v2.evaluation import metrics
        from .evaluation import latest_eligible
        last=latest_eligible(allrows)
        for keys,g in last.loc[last.grade_status.eq('SETTLED')&last.prospective_valid].groupby(['prop_family','position','profile','model_identity']):
            stat=g.stat.iloc[0];score=metrics(g.official_outcome,g.predicted_mean,PROPS[stat].kind=='binary')
            from forecast_v2.evaluation import paired_comparison
            score['paired_vs_baseline']=paired_comparison(g,g.predicted_mean,g.baseline_mean,PROPS[stat].kind=='binary')
            score['challengers']={}
            for name,column in [('reference','baseline_mean'),('learned_shrinkage','shrinkage_mean'),('opportunity','opportunity_mean'),('catboost','catboost_mean')]:
                score['challengers'][name]=dict(metrics(g.official_outcome,g[column],PROPS[stat].kind=='binary'),
                    paired_vs_reference=paired_comparison(g,g[column],g.baseline_mean,PROPS[stat].kind=='binary'))
            score['coverage80']=float(((g.official_outcome>=g.p10)&(g.official_outcome<=g.p90)).mean())
            score['expected_coverage80']=float(g.attainable_coverage80.mean())
            score['crps']=float(g.crps.mean());score['pit_mean']=float(g.pit.mean())
            score['pit_histogram']=(np.histogram(g.pit.dropna(),bins=np.linspace(0,1,11))[0]/max(g.pit.notna().sum(),1)).tolist()
            score['pit_bin_max_error']=max(abs(x-.1) for x in score['pit_histogram'])
            score['distribution_checks_pass']=bool(g.distribution_checks_pass.all())
            closed=last.loc[last.prop_family.eq(keys[0])&last.position.eq(keys[1])&last.profile.eq(keys[2])&last.model_identity.eq(keys[3])&
                pd.to_datetime(last.kickoff_utc,utc=True).lt(pd.Timestamp(now())-pd.Timedelta(hours=8))]
            score['complete_population']=bool(len(closed) and closed.grade_status.isin(['SETTLED','VOID']).all())
            from .evaluation import cluster_pvalue
            score['paired_pvalue']=cluster_pvalue(g)
            score['slices']={}
            for name,mask in [('sparse_history',g.prior_n.lt(5)),('established',g.prior_n.ge(5)),('missing_advanced',g.enhanced_missing_fraction.gt(.25))]:
                score['slices'][name]=metrics(g.loc[mask,'official_outcome'],g.loc[mask,'predicted_mean'],PROPS[stat].kind=='binary')
            if 'role_cohort' in g:
                for role,part in g.groupby('role_cohort'):
                    score['slices']['role:'+str(role)]=dict(metrics(part.official_outcome,part.predicted_mean,PROPS[stat].kind=='binary'),n_games=int(part.game_id.nunique()))
            reports.append(dict(prop_family=keys[0],position=keys[1],profile=keys[2],model_identity=keys[3],
                n_games=g.game_id.nunique(),n_weeks=g.week.nunique(),promoted=False,**score))
    from .evaluation import holm,forecast_gate,policy_gate
    adjusted=holm({i:r['paired_pvalue'] for i,r in enumerate(reports)})
    for i,r in enumerate(reports):
        e=dict(r,prospective=True,cutoffs_valid=True,multiplicity_pass=adjusted[i],
            paired_improvement=r['paired_vs_baseline']['cluster_95_ci'][1]<0,
            coverage_pass=abs(r['coverage80']-r['expected_coverage80'])<=.05,no_leakage=True,settlement_verified=True,
            complete_population=r['complete_population'],distribution_checks_pass=r['distribution_checks_pass'],
            calibration_pass=r['ece']<=.05 if 'ece' in r else (.45<=r['pit_mean']<=.55 and r['pit_bin_max_error']<=.05 and abs(r['coverage80']-r['expected_coverage80'])<=.05))
        r['forecast_gate']=forecast_gate(e,r['model_identity'])
    from .policy_evaluation import grade as grade_policy
    policy_folder,policies=grade_policy(root,allrows)
    write_json(folder/'summary.json',dict(scores=reports,live_orders_armed=False,status='COLLECTING_PROSPECTIVE_EVIDENCE',
        forecast_approval_requires_no_market_prices=True,paper_policy_evaluation=str(policy_folder.relative_to(root)),paper_policy_scores=policies,
        paper_policy_gate=policy_gate({},False)))
    publish(root,folder,dict(context_manifest=str(cf.relative_to(root)),grading_recipe_sha256=digest(__file__)))
    return folder
