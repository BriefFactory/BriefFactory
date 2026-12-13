"""Explicit training; regular refresh performs inference only. No live-order methods."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from game_research import features,models,markets,journal,store
from forecast_research.locking import run_lock


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['context','train','forecast','markets','grade','refresh','tick']);p.add_argument('--season',type=int,default=2026)
    a=p.parse_args()
    with run_lock(ROOT):
        if a.action in {'context','refresh','tick'}:features.build(ROOT,a.season)
        if a.action=='train':
            models.train(ROOT)
            from game_research.bridge import fit
            fit(ROOT)
        if a.action in {'forecast','refresh','tick'}:
            models.forecast(ROOT,a.season)
            from game_research import bridge,season
            bridge.forecast(ROOT);season.build(ROOT)
        if a.action in {'markets','refresh','tick'}:markets.capture(ROOT)
        if a.action in {'grade','refresh','tick'}:
            from game_research.operations import capture_settlements,readiness
            from game_research.bridge import grade
            capture_settlements(ROOT);journal.grade_forecasts(ROOT);grade(ROOT);readiness(ROOT)
            from game_research.policy_evaluation import grade as grade_policy
            grade_policy(ROOT)
    print('Game research complete; paper only.',flush=True)


if __name__=='__main__':
    from forecast_v2.evidence import RefreshBusy
    try:main()
    except RefreshBusy:
        print('Another Lane 06 update is already running. Showing saved data; no duplicate update was started.',flush=True)
        raise SystemExit(75)
