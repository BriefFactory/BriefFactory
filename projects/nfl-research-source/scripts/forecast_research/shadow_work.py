"""Non-frozen orchestration: skip impossible future work, bind successful reuse.

No legacy cache inference, fitted recipe edits, or resource-limit expansion.
"""
import hashlib,json,marshal
from pathlib import Path
from forecast_v2.evidence import now,digest,write_json
from .resources import checkpoint,reclaim,memory_failure,exception_record,ResourceDeferred

def footprint(path):
    """Planning delta for decode plus copy, not a certified peak or row count."""
    import pyarrow as pa,pyarrow.parquet as pq
    with pq.ParquetFile(path) as reader:
        widths=0
        for field in reader.schema_arrow:
            t=field.type
            if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_timestamp(t):widths+=t.bit_width/8
            elif pa.types.is_boolean(t):widths+=1/8
        m=reader.metadata
        encoded=sum(m.row_group(g).column(i).total_uncompressed_size for g in range(m.num_row_groups) for i in range(m.num_columns))
        numeric=int(m.num_rows*widths)
    return dict(rows=m.num_rows,numeric_bytes=numeric,encoded_bytes=encoded,planning_delta=2*numeric+encoded)

def grade_inputs(root,context,grader):
    """Fingerprint actual archive bytes, including rejection inputs and parents."""
    def inventory(folder,meta,required=()):
        files=meta.get('files',{})
        if not isinstance(files,dict) or not set(required).issubset(files):raise ValueError('Required grading inputs absent from inventory')
        actual={}
        for name,expected in files.items():
            if Path(name).name!=name or digest(folder/name)!=expected:raise ValueError('Grading input changed')
            actual[name]=expected
        # Every arm draw the grader could select must be inventoried, even if
        # malformed forecast rows introduce an unexpected arm name.
        if any(p.name not in files for p in folder.glob('*-draws.npy')):raise ValueError('Unlisted grading draws')
        return actual
    context_meta=json.loads((context/'manifest.json').read_text(encoding='utf-8'))
    records={'context':dict(manifest=digest(context/'manifest.json'),files=inventory(context,context_meta,['features.parquet'])),
        'grader':grader,'orchestration':digest(__file__),'archives':{}}
    for manifest in sorted((root/'data/football-research/challenger-forecasts').glob('*/manifest.json')):
        meta=json.loads(manifest.read_text(encoding='utf-8'))
        files=inventory(manifest.parent,meta,['forecasts.parquet']+[arm+'-draws.npy' for arm in grader['arms']])
        item=dict(manifest=digest(manifest),files=files)
        if meta.get('source_forecast_path'):
            parent=(root/meta['source_forecast_path']).resolve()
            if not parent.is_relative_to((root/'data/football-research/forecasts').resolve()):raise ValueError('Invalid parent archive path')
            pm=json.loads((parent/'manifest.json').read_text(encoding='utf-8'))
            actual=inventory(parent,pm,['forecasts.parquet'])
            if digest(parent/'manifest.json')!=meta['source_forecast_sha256']:raise ValueError('Incumbent manifest changed')
            item['parent']=dict(manifest=meta['source_forecast_sha256'],files=actual)
        records['archives'][str(manifest.relative_to(root))]=item
    return hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()

def grader_identity(root,frozen,model_recipe):
    """Admitted model recipe and actual consumed grader implementation."""
    recipe=frozen.recipe(root)
    if not recipe or not set(recipe).issubset(model_recipe):raise ValueError('Incomplete grader source recipe')
    frozen.verify_inventory(root,model_recipe);frozen.verify_inventory(root,recipe)
    implementation=Path(frozen.__file__).resolve()
    relative=str(implementation.relative_to(root.resolve()))
    if relative not in recipe or digest(implementation)!=recipe[relative]:raise ValueError('Grader implementation outside recipe')
    from . import pipeline
    # Format2 avoids reference-tracking bytes changing after first execution.
    loaded={name:hashlib.sha256(marshal.dumps(getattr(frozen,name).__code__,2)).hexdigest() for name in ('grade','scores','crps')}
    return dict(model_recipe=model_recipe,recipe=recipe,implementation=recipe[relative],arms=list(frozen.ARMS),policy=frozen.POLICY,
        loaded_code_sha256=loaded,
        publisher_sha256=digest(pipeline.__file__))

def refresh_shadow(root):
    root=Path(root);stage='admission';result={}
    if not (root/'data/football-research/challenger-models/latest.json').exists():return dict(status='NOT_INITIALIZED')
    try:
        from .pipeline import read,guard_publication
        from . import challenger_program as frozen
        checkpoint()
        mp,mm=read(root,'challenger-models');fp,fm=read(root,'forecasts')
        if mp is None or fp is None:return dict(status='NOT_INITIALIZED')
        frozen.verify_inventory(root,mm['source_recipe'])
        parent_context=(root/fm['context_manifest']).resolve()
        if not parent_context.is_relative_to((root/'data/football-research/context').resolve()):raise ValueError('Invalid context path')
        meta=json.loads((parent_context/'manifest.json').read_text(encoding='utf-8'));frozen.verify_inventory(parent_context,meta['files'])
        import pandas as pd
        times=pd.to_datetime(pd.read_parquet(fp/'features.parquet',columns=['kickoff_utc']).kickoff_utc,utc=True,errors='raise')
        # Empty/expired parent rows cannot produce a future row in forward_inputs.
        expired=not times.isna().any() and not times.gt(pd.Timestamp(now())+pd.Timedelta(minutes=15)).any()
        stage='freeze';folder=None
        if expired:result['forecast_work']='NOT_DUE_EXPIRED_PARENT'
        else:
            plan=footprint(parent_context/'features.parquet');result['freeze_plan']=plan;checkpoint(plan['planning_delta'])
            folder=frozen.freeze(root);result['forecast_work']='CHECKED'
        cp,cm=read(root,'context')
        if cp is None:raise ValueError('No grading context')
        frozen.verify_inventory(root,mm['source_recipe'])
        def inputs():
            _,current_model=read(root,'challenger-models')
            return grade_inputs(root,cp,grader_identity(root,frozen,current_model['source_recipe']))
        key=inputs();cache=root/'data/football-research/challenger-operations/input-cache.json'
        cached=json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else {}
        gp,gm=read(root,'challenger-grades');grade_sha=digest(gp/'manifest.json') if gp else None
        stage='grade'
        if cached.get('input_key')==key and gp and cached.get('grade_manifest_sha256')==grade_sha and gm.get('grading_input_key')==key and gm.get('context_manifest_sha256')==digest(cp/'manifest.json'):
            result['grading_work']='REUSED_UNCHANGED'
        else:
            plan=footprint(cp/'features.parquet');result['grade_plan']=plan;checkpoint(plan['planning_delta'])
            def accept(folder,meta):
                if inputs()!=key or read(root,'context')[0]!=cp or meta.get('context_manifest_sha256')!=digest(cp/'manifest.json'):
                    raise ResourceDeferred('Grading inputs changed; publication not accepted')
            with guard_publication(root,'challenger-grades',accept,dict(grading_input_key=key)) as publication:
                gp=frozen.grade(root)
            accepted=publication['accepted']
            if gp is None or accepted is None or accepted['folder']!=gp:raise ValueError('Grade publication missing or unguarded')
            grade_sha=accepted['manifest_sha256']
            write_json(cache,dict(input_key=key,grade_manifest_sha256=grade_sha,created_at_utc=now()))
            result['grading_work']='COMPLETE'
        stage='review'
        from . import challenger_review
        rp,rm=read(root,'challenger-review')
        if rp and rm.get('grade_manifest_sha256')==grade_sha and rm.get('review_recipe_sha256')==digest(challenger_review.__file__):
            result['review_work']='REUSED_UNCHANGED'
        else:
            checkpoint();review=challenger_review.update(root);result['review']=review
            if review['status']!='OK':
                if memory_failure(review):raise ResourceDeferred('Review memory refusal: '+str(review.get('error')))
                raise RuntimeError('Review failed: '+str(review.get('error')))
            result['review_work']='COMPLETE'
        result.update(status='NOT_DUE_UNCHANGED' if result['grading_work']=='REUSED_UNCHANGED' and result['review_work']=='REUSED_UNCHANGED' else 'OK',forecast=str(folder) if folder else None,grades=str(gp))
    except Exception as exc:
        error=exception_record(exc)
        result.update(error,status='DEFERRED_RESOURCE' if memory_failure(error) else 'FAILED',failed_stage=stage)
        if memory_failure(error):
            try:result['reclaim']=reclaim()
            except Exception as cleanup:result['reclaim_error']=exception_record(cleanup,release=True)
    result.update(observed_at_utc=now(),live_orders_armed=False)
    write_json(root/'data/football-research/challenger-operations/latest.json',result)
    return result
