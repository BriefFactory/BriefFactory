"""Explicit repair fit and final-distribution validation; no market-driven tuning."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from forecast_research.locking import run_lock
from forecast_research import workload,distribution_audit

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['fit','validate']);args=parser.parse_args()
    with run_lock(ROOT):
        print(workload.fit(ROOT) if args.action=='fit' else distribution_audit.run(ROOT),flush=True)
