"""Develop and collect paper-only workload challengers without refitting the incumbent."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from forecast_research.challenger_program import run_development,freeze,grade

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['develop','forecast','grade'])
    parser.add_argument('--iterations',type=int,default=100)
    parser.add_argument('--draws',type=int,default=128)
    args=parser.parse_args()
    if args.iterations<1 or args.draws<32:parser.error('Positive iterations and at least 32 draws required')
    if args.action=='develop':
        folder=run_development(ROOT,args.iterations,args.draws)
        from forecast_research.challenger_archive import archive
        print(archive(ROOT,folder))
    elif args.action=='forecast':print(freeze(ROOT))
    else:
        print(grade(ROOT))
        from forecast_research.challenger_review import review
        print(review(ROOT))

if __name__=='__main__':main()
