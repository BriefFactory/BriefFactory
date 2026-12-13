"""Shared Desktop/GUI refresh, with normal overlap distinguished from failure."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



from pathlib import Path
import argparse
import runpy
import sys
from forecast_v2.evidence import RefreshBusy

ROOT=Path(__file__).resolve().parents[1]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season',type=int)
    parser.add_argument('--train',action='store_true')
    args=parser.parse_args(argv)
    season=['--season',str(args.season)] if args.season is not None else []
    commands=[['scripts/run_improvement_program.py','--capture',*season,*(['--train'] if args.train else [])],
              ['scripts/run_football_research.py','refresh',*season],
              ['scripts/run_game_research.py','refresh',*season],
              ['scripts/refresh_paper_prices.py']]
    codes=[];original_argv=sys.argv
    try:
        for command in commands:
            sys.argv=command
            try:runpy.run_path(str(ROOT/command[0]),run_name='__main__');code=0
            except SystemExit as exc:code=exc.code or 0
            except RefreshBusy:
                print('Another Lane 06 update is already running. Showing saved data; no duplicate update was started.',flush=True)
                code=75
            except Exception:
                import traceback
                traceback.print_exc();code=1
            if code==75:
                return 1 if any(codes) else 75
            codes.append(code)
    finally:
        sys.argv=original_argv
    return 1 if any(codes) else 0


if __name__=='__main__':raise SystemExit(main())
