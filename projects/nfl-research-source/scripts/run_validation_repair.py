"""Rebuild and evaluate one fixed repair recipe without releasing any holds."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import json
import argparse
import time
import sys
from contextlib import contextmanager
from pathlib import Path
from forecast_v2.evidence import digest,write_json
from forecast_research.pipeline import read,new_folder,publish
from forecast_research.locking import run_lock

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


@contextmanager
def repair_lock(root):
    from forecast_v2.evidence import RefreshBusy
    deadline=time.monotonic()+900
    while True:
        lock=run_lock(root)
        try:lock.__enter__();break
        except RefreshBusy:
            if time.monotonic()>=deadline:raise
            print('Waiting for the existing refresh to finish; saved forecasts remain available',flush=True)
            time.sleep(30)
    try:yield
    finally:lock.__exit__(None,None,None)


def compare(before,after):
    keys=['profile','stat','position','period']
    previous={tuple(r.get(k,'game') for k in keys):r for r in before.get('slices',[])}
    rows=[]
    for r in after.get('slices',[]):
        old=previous.get(tuple(r.get(k,'game') for k in keys),{})
        rows.append({**{k:r.get(k,'game') for k in keys},
            'previous_bias':old.get('bias'),'current_bias':r['bias'],
            'previous_mae':old.get('mae'),'current_mae':r['mae'],
            'previous_blockers':old.get('blockers',[]),'current_blockers':r['blockers'],
            'status':r.get('status'),'games':r['games'],'outcomes':r['players'],
            'intended_mean':r.get('intended_mean'),'simulation_mean_shift':r.get('simulation_mean_shift')})
    return rows


def finish(folder):
    """Finish an interrupted publication without refitting or rewriting evidence."""
    from forecast_research import workload,distribution_audit
    folder=Path(folder).resolve()
    if not folder.is_relative_to((ROOT/'data/football-research/validation-repairs').resolve()):
        raise ValueError('Repair folder must be inside this project')
    if (folder/'manifest.json').exists():raise ValueError('Repair is already published')
    for name in ['comparison.json','eligibility.json','preservation.json']:
        if not (folder/name).is_file():raise ValueError('Complete validation before finishing publication')
    baseline=json.loads((folder/'baseline.json').read_text())
    for path,sha in baseline['files'].items():
        if digest(ROOT/path)!=sha:raise ValueError('Prior evidence changed: '+path)
    wp,wm=read(ROOT,'workload-models');cal,_=read(ROOT,'final-calibration');fp,fm=read(ROOT,'forecasts')
    for kind in ['distribution-validation','distribution-holdout']:
        _,m=read(ROOT,kind)
        if (m.get('recipe')!=workload.recipe(ROOT) or m.get('audit_sha256')!=digest(distribution_audit.__file__)
                or m.get('workload_model_identity')!=wm.get('model_identity')
                or m.get('final_calibration_sha256')!=digest(cal/'manifest.json')):
            raise ValueError('Repair validation identities changed')
    if (fm.get('workload_model_manifest_sha256')!=digest(wp/'manifest.json')
            or fm.get('final_calibration_sha256')!=digest(cal/'manifest.json')
            or fm.get('calculation_inventory',{}).get('allocation.py')!=digest(ROOT/'scripts/forecast_research/allocation.py')):
        raise ValueError('Rebuild forward forecasts before finishing publication')
    from forecast_research.journal import freeze_boards
    freeze_boards(ROOT)
    publish(ROOT,folder,dict(promoted=False,holds_released=False,forecast_manifest_sha256=digest(fp/'manifest.json'),
        evidence_class='RETROSPECTIVE_ENGINEERING_REPAIR_COMPARISON',
        limitation='Already inspected historical periods are diagnostic evidence, not fresh promotion tests. New prospective results are required.'))
    print('Completed repair review: '+str(folder),flush=True)


def main():
    from forecast_research import workload,final_calibration,distribution_audit,pipeline
    with repair_lock(ROOT):
        folder=new_folder(ROOT,'validation-repairs');inventory={};before={};baseline={}
        for kind in ['context','models','workload-models','final-calibration','distribution-validation','distribution-holdout','forecasts','suggestion-holds']:
            p,m=read(ROOT,kind)
            if p is None:continue
            baseline[kind]=str(p.relative_to(ROOT))
            for f in p.iterdir():
                if f.is_file():inventory[str(f.relative_to(ROOT))]=digest(f)
            if kind.startswith('distribution-'):before[kind]=json.loads((p/'summary.json').read_text())
        write_json(folder/'baseline.json',dict(artifacts=baseline,files=inventory))
        print('Rebuilding workload artifacts with the fixed allocation recipe',flush=True)
        workload.fit(ROOT)
        print('Calibrating scoring rates on the reserved historical fit partition',flush=True)
        final_calibration.fit(ROOT)
        comparisons={}
        for season,kind in [(2025,'distribution-holdout'),(2026,'distribution-validation')]:
            print(f'Validating {season}; no thresholds or models will be tuned to these results',flush=True)
            p=distribution_audit.run(ROOT,season)
            comparisons[kind]=compare(before.get(kind,{}),json.loads((p/'summary.json').read_text()))
        write_json(folder/'comparison.json',comparisons)
        for path,sha in inventory.items():
            if digest(ROOT/path)!=sha:raise ValueError('Prior evidence changed: '+path)
        write_json(folder/'preservation.json',dict(verified_files=len(inventory),all_unchanged=True))
        _,model=read(ROOT,'models');screen=distribution_audit.eligibility(ROOT,model['model_identity'])
        write_json(folder/'eligibility.json',screen)
        print('Publishing new forward forecasts; existing quality holds remain in force',flush=True)
        pipeline.forecast(ROOT,2026)
        finish(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finish',type=Path,help='Finish a fully validated run after an interrupted final publication')
    args=parser.parse_args()
    if args.finish:
        with repair_lock(ROOT):finish(args.finish)
    else:main()
