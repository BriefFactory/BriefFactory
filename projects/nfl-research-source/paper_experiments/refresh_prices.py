"""Read current market quotes without refitting or rerunning forecasts."""

if __name__ == '__main__':
    raise SystemExit('Operational entrypoint is disabled in this public export. Run python demo.py for the offline synthetic example.')



from . import core
from forecast_v2.market_capture import capture_quotes


def refresh(root):
    from forecast_research.locking import run_lock
    with run_lock(root,scope='quotes'):
        return _refresh(root)


def _refresh(root):
    capture_quotes(root)
    from forecast_research.pipeline import read as read_players
    from forecast_research.journal import freeze_boards
    if read_players(root,'forecasts')[0] is not None:
        freeze_boards(root)
    from game_research.markets import capture
    from game_research.store import read
    if read(root,'context')[0] is not None:
        capture(root)


if __name__ == '__main__':
    from forecast_research.locking import RefreshBusy
    try:
        refresh(core.ROOT)
    except RefreshBusy:
        print('Another update is running; refresh prices after it finishes.',flush=True)
        raise SystemExit(75)
