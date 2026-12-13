"""Final short price pass after all forecast and grading calculations."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from forecast_research.locking import RefreshBusy
from paper_experiments.refresh_prices import refresh

if __name__=='__main__':
    try:
        refresh(ROOT)
    except RefreshBusy:
        print('Another update is running; refresh prices after it finishes.',flush=True)
        raise SystemExit(75)
