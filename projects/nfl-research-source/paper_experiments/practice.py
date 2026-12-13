"""Pregame prediction journal. Never an execution or model-promotion ledger."""
import math
import os
import uuid
from pathlib import Path
import json
import pandas as pd

from paper_experiments import core
from gui_desktop.presentation import BINARY, starter_rows

KIND = 'PREGAME_PRACTICE_PREDICTION_V1'


def read_picks(root):
    rows = []
    for path in sorted((Path(root) / 'data/paper-experiments/practice-picks').glob('*/manifest.json')):
        if path.parent.name.startswith('.'):
            continue
        meta = json.loads(path.read_text(encoding='utf-8'))
        entry_path = path.parent / 'entry.json'
        if (meta.get('complete') is not True or meta.get('kind') != KIND
                or meta.get('files', {}).get('entry.json') != core.digest(entry_path)):
            raise ValueError('A saved practice pick failed its evidence check. Its files were not changed.')
        row = json.loads(entry_path.read_text(encoding='utf-8'))
        if any(row.get(k) is not False for k in ('actual_fill', 'promotion_eligible', 'live_orders_armed')):
            raise ValueError('Practice picks cannot carry trade or model-approval authority.')
        rows.append(row)
    return sorted(rows, key=lambda r: r['recorded_at_utc'], reverse=True)


def save_pick(root, run_name, forecast_id, *, line, side, comparator='at_least',
              stake=1., entry_price=None, notes='', venue=None, ticker=None, supersedes_id=None, revision_reason='', suggestion_snapshot=None, scenario_fee=0., research_engine=False):
    """Freeze the operator's own prediction, including unresolved source warnings."""
    root = Path(root)
    with core.ledger_lock(root) as base:
        if research_engine:
            from forecast_research.journal import load_context
            context=load_context(root)
        else:
            context = core.load_context(root)
        now = core.utcnow()
        if context.folder.name != run_name:
            raise ValueError('The data changed while this ticket was open. Close it and select your player again.')
        hit = context.forecasts.loc[context.forecasts.forecast_id.eq(forecast_id)]
        if len(hit) != 1 or starter_rows(hit, now).empty:
            raise ValueError('This player no longer has a current listed starting role. Choose another starter.')
        f = core.safe_json(hit.iloc[0].to_dict())
        kickoff = pd.to_datetime(f['kickoff_utc'], utc=True, errors='coerce')
        issued = pd.to_datetime(f['as_of_utc'], utc=True, errors='coerce')
        published = pd.to_datetime(context.manifest['created_at_utc'], utc=True, errors='coerce')
        if pd.isna(kickoff) or now >= kickoff - pd.Timedelta(seconds=1):
            raise ValueError('This game has started or is too close to kickoff. No pick was saved.')
        if pd.isna(issued) or pd.isna(published) or not issued <= now or not published <= now:
            raise ValueError('The forecast timestamp is not valid for a pregame pick.')
        if side not in {'yes', 'no'} or comparator not in {'at_least', 'over'}:
            raise ValueError('Choose Yes or No and the exact practice-line rule.')
        line, stake = float(line), float(stake)
        if not math.isfinite(line) or not -1000 <= line <= 10000:
            raise ValueError('Enter a valid practice line.')
        if not math.isfinite(stake) or not 0 < stake <= 100:
            raise ValueError('Practice amount must be between $0.01 and $100.')
        if f['prop_family'] in BINARY and (line != 1 or comparator != 'at_least'):
            raise ValueError('Touchdown event picks use Yes = happens and No = does not happen.')
        if entry_price is not None:
            entry_price = float(entry_price)
            if not math.isfinite(entry_price) or not 0 < entry_price < 1:
                raise ValueError('An optional scenario price must be between 0 and 100 cents.')
        scenario_fee=float(scenario_fee)
        if not math.isfinite(scenario_fee) or not 0<=scenario_fee<=.2:
            raise ValueError('Enter a research fee allowance between 0 and 20 cents.')
        if suggestion_snapshot:
            if research_engine:
                from forecast_research.suggestion_holds import current,reason
                holds,_=current(root);blocked=reason(holds,f['position'],f['stat'])
                if blocked:raise ValueError('This suggestion is withheld: '+blocked+'. You may record a separately labeled personal prediction from research.')
            stamp=pd.to_datetime(suggestion_snapshot.get('built_at_utc'),utc=True,errors='coerce')
            if pd.isna(stamp) or stamp>now:
                raise ValueError('The suggestion timestamp is invalid.')
            selected=[r for r in suggestion_snapshot.get('selected',[]) if r.get('forecast_id')==forecast_id]
            if len(selected)!=1:
                raise ValueError('The selected suggestion is missing from its saved board.')
            quote_time=pd.to_datetime(selected[0].get('quote_observed_at_utc'),utc=True,errors='coerce')
            if pd.isna(quote_time) or quote_time>now:
                raise ValueError('The suggestion price timestamp is invalid.')
            if entry_price is not None and (stamp<now-pd.Timedelta(minutes=5) or quote_time<now-pd.Timedelta(minutes=5)):
                raise ValueError('The suggested market price expired. Refresh prices or turn off profit/loss to save an unpriced prediction.')
            if suggestion_snapshot.get('source_run')!=run_name:
                raise ValueError('This suggestion belongs to an older forecast run.')
            if suggestion_snapshot.get('source_manifest_sha256')!=core.digest(context.folder/'manifest.json'):
                raise ValueError('The suggestion forecast evidence changed.')
            if suggestion_snapshot.get('market_capture'):
                from .market_context import with_prices
                context=with_prices(root,context,suggestion_snapshot['market_capture'])
            _,observed_quote=core.get_pair(context,forecast_id,venue,ticker)
            selected_quote=selected[0]
            if (selected_quote['ticker']!=ticker or pd.Timestamp(observed_quote['retrieved_at_utc'])!=quote_time
                    or float(observed_quote[selected_quote['side']+'_ask'])!=selected_quote['price']):
                raise ValueError('The suggestion does not match its archived quote.')
        previous = read_picks(root)
        previous_entry=None
        if supersedes_id:
            matches=[r for r in previous if r['practice_id']==supersedes_id]
            if len(matches)!=1 or any(r.get('supersedes_id')==supersedes_id for r in previous):
                raise ValueError('Choose the latest saved version of this pick to revise.')
            previous_entry=matches[0]
            if any(previous_entry[k]!=f[k] for k in ('player_id','game_id','prop_family')):
                raise ValueError('A revision must refer to the same player, game and prop.')
            if not str(revision_reason).strip():
                raise ValueError('Enter why you are revising the pick. The original will be preserved.')
        superseded={r.get('supersedes_id') for r in previous if r.get('supersedes_id')}
        for row in previous:
            if row['practice_id']==supersedes_id or row['practice_id'] in superseded: continue

            if (all(row[k] == f[k] for k in ('player_id', 'game_id', 'prop_family'))
                    and row['line'] == line and row['side'] == side and row['comparator'] == comparator):
                raise ValueError('You already saved this pick. Open My paper picks to see it.')
        quote = None
        if ticker and venue:
            # Comparison evidence only: date/player hints do NOT verify an exchange contract.
            _, quote = core.get_pair(context, forecast_id, venue, ticker)
        warnings = []
        if not f.get('game_active'):
            warnings.append('Game participation is not confirmed; this is a listed-starter prediction.')
        if f.get('input_health_valid') is not True:
            warnings.append('Some forecast input checks are unresolved.')
        if entry_price is not None:
            warnings.append('Price is your hypothetical assumption; fees, availability and contract rules are not verified.')
        elif suggestion_snapshot:
            warnings.append('Unpriced prediction: archived suggestion prices are comparison evidence only; no profit/loss is claimed.')
        peers = context.forecasts
        for field in ('player_id', 'game_id', 'prop_family'):
            peers = peers.loc[peers[field].eq(f[field])]
        key = uuid.uuid4().hex
        entry = dict(f, practice_id=key, kind=KIND, recorded_at_utc=now.isoformat(),
                     source_run=run_name, source_manifest_sha256=core.digest(context.folder / 'manifest.json'),
                     line=line, side=side, comparator=comparator, stake_usd=stake,
                     scenario_entry_price=entry_price,scenario_fee_per_contract=scenario_fee,
                     suggestion_snapshot=suggestion_snapshot,price_source='USER_SCENARIO' if entry_price is not None else None,
                     supersedes_id=supersedes_id,revision_reason=str(revision_reason).strip()[:2000],
                     original_contract=None if previous_entry is None else {k:previous_entry[k] for k in ('line','side','comparator','scenario_entry_price','recorded_at_utc')},
                     notes=str(notes)[:2000], warnings=warnings, quote_comparison_snapshot=quote,
                     comparison_forecasts=peers.to_dict('records'),
                     actual_fill=False, promotion_eligible=False, live_orders_armed=False,
                     model_promoted=False, dnp_policy='VOID_IF_CONFIRMED_DNP_OTHERWISE_PENDING',
                     grading_policy='EXACT_GAME_FINAL_STAT_ONLY_NOT_VENUE_SETTLEMENT')
        parent = base / 'practice-picks'
        parent.mkdir(exist_ok=True)
        stage = parent / ('.pending-' + key)
        stage.mkdir()
        (stage / 'entry.json').write_bytes(core.encoded(entry))
        completed = core.utcnow()
        if completed < now or completed >= kickoff - pd.Timedelta(seconds=1):
            raise ValueError('Kickoff passed while saving. No pick was published.')
        (stage / 'manifest.json').write_bytes(core.encoded(dict(complete=True, kind=KIND,
            completed_at_utc=completed.isoformat(), files={'entry.json': core.digest(stage / 'entry.json')},
            promotion_eligible=False, live_orders_armed=False)))
        os.rename(stage, parent / key)
        return core.safe_json(entry)


def grade_pick(entry, outcomes):
    result = dict(status='PENDING', actual=None, scenario_pnl=None,
                  explanation='Waiting for an exact-game final result.')
    if outcomes.empty:
        return result
    hit = outcomes
    for key in ('player_id', 'game_id', 'prop_family'):
        hit = hit.loc[hit[key].eq(entry[key])]
    for key in ('period','scoring_rule_id'):
        if entry.get(key) is not None:
            if key not in hit:return dict(result,explanation='Exact period or scoring-rule evidence is unavailable.')
            hit=hit.loc[hit[key].eq(entry[key])]
    if len(hit) != 1:
        return dict(result, explanation='Missing or ambiguous exact-game statistic; not counted as zero.')
    actual = core.safe_json(hit.iloc[0].to_dict())
    if actual.get('event_final') is not True or not actual.get('source_sha256'):
        return result
    if actual.get('participation_flag') == 'DNP':
        return dict(result, status='VOID', explanation='Confirmed did not play; prediction void.',
                    source_sha256=actual['source_sha256'])
    if actual.get('participation_flag') != 'PLAYED':
        return dict(result, explanation='Participation is not confirmed; result remains pending.')
    value = actual.get('official_outcome')
    if value is None or not math.isfinite(float(value)):
        return result
    yes = value >= entry['line'] if entry['comparator'] == 'at_least' else value > entry['line']
    won = yes if entry['side'] == 'yes' else not yes
    price = entry['scenario_entry_price']
    pnl = None if price is None else entry['stake_usd'] * (float(won)/(price+entry.get('scenario_fee_per_contract',0))-1)
    return dict(result, status='WIN' if won else 'LOSS', actual=value, scenario_pnl=pnl,
                explanation='Final stat grade. P/L is hypothetical; includes only the recorded fee assumption.',
                source_sha256=actual['source_sha256'])


def results(root):
    rows = read_picks(root)
    if not rows:
        return []
    folder, manifest = core.read_run(root)
    outcomes = pd.DataFrame() if folder is None else pd.read_parquet(folder / 'outcomes.parquet')
    superseded={r.get('supersedes_id') for r in rows if r.get('supersedes_id')}
    from forecast_research.pipeline import read
    research_folder,_=read(root,'context')
    from forecast_research.settlement import labels as research_labels
    research_outcomes=research_labels(root,research_folder) if research_folder else pd.DataFrame()
    result=[]
    for r in rows:
        research=str(r.get('model','')).startswith('football_')
        source=research_folder if research else folder
        result.append(dict(r,is_current_version=r['practice_id'] not in superseded,
            result=grade_pick(r,research_outcomes if research else outcomes),
            outcome_run=None if source is None else source.name,
            outcome_manifest_sha256=None if source is None else core.digest(source/'manifest.json')))
    return result


def concentration(rows,asof=None):
    """Current intended practice exposure; previous versions stay in the result history."""
    now=core.utcnow() if asof is None else pd.Timestamp(asof)
    superseded={r.get('supersedes_id') for r in rows if r.get('supersedes_id')}
    current=[r for r in rows if r['practice_id'] not in superseded and pd.Timestamp(r['kickoff_utc'])>now]
    by_game={}; by_player={}
    for r in current:
        by_game[r['game_id']]=by_game.get(r['game_id'],0)+r['stake_usd']
        by_player[r['display_name']]=by_player.get(r['display_name'],0)+r['stake_usd']
    return dict(current_picks=len(current),total_stake_usd=sum(r['stake_usd'] for r in current),
        by_game=by_game,by_player=by_player,
        correlated_exposure_note='Picks on the same player or game are related; they are not independent bets.')
