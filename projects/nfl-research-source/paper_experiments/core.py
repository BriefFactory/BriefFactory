"""Experimental selection, immutable receipts and exact-event practice grading.

Prices only enter contract probability/decision calculations. This module never
fits a forecast, edits a forecast publication, or supplies model promotion flags.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import uuid

import joblib
import pandas as pd
from gui_desktop.presentation import starter_rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from forecast_v2.evidence import read_run, digest
from forecast_v2.policies import recommend, adjudicate
from forecast_v2.distributions import probability

POLICY = 'MANUAL_EXPERIMENT_V1'
MAX_FILE_BYTES = 20_000_000


def utcnow():
    return pd.Timestamp.now(tz='UTC')


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if hasattr(value, 'tolist'):
        return safe_json(value.tolist())
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in list(value)]
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, 'item'):
        return value.item()
    return value


def encoded(value):
    return json.dumps(safe_json(value), sort_keys=True, indent=2, allow_nan=False).encode('utf-8')


@contextmanager
def ledger_lock(root):
    import msvcrt
    base = root / 'data/paper-experiments'
    base.mkdir(parents=True, exist_ok=True)
    with (base / 'write.lock').open('a+b') as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise ValueError('Another experimental record is being saved. Try again.') from None
        try:
            yield base
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


@dataclass
class Context:
    folder: Path
    manifest: dict
    forecasts: pd.DataFrame
    quotes: pd.DataFrame
    models: dict


def load_context(root):
    folder, manifest = read_run(root)
    if folder is None:
        raise ValueError('Refresh current data before opening the experimental board.')
    model_files = [p for p in manifest['source_inventory'] if p.endswith('/models.joblib')]
    if len(model_files) != 1:
        raise ValueError('The saved forecast does not identify one fitted model artifact.')
    model_path = (root / model_files[0]).resolve()
    if not model_path.is_relative_to((root / 'data/model-research').resolve()):
        raise ValueError('Model artifact is outside this lane’s model archive.')
    if digest(model_path) != manifest['source_inventory'][model_files[0]]:
        raise ValueError('Model artifact failed verification.')
    meta = json.loads((model_path.parent / 'manifest.json').read_text())
    if meta['model_identity'] != manifest['model_identity']:
        raise ValueError('The model artifact does not match these forecasts.')
    for name in ('features', 'models', 'distributions', 'opportunity'):
        relative = f'scripts/forecast_v2/{name}.py'
        if meta['inventory'].get(relative) != digest(root / relative):
            raise ValueError('Forecast calculation code changed. Refit and refresh before recording an experiment.')
    calibration_source='scripts/forecast_v2/calibration.py'
    if calibration_source in meta['inventory'] and meta['inventory'][calibration_source]!=digest(root/calibration_source):
        raise ValueError('Calibration code changed. Refit and refresh before recording an experiment.')
    return Context(folder, manifest, pd.read_parquet(folder / 'forecasts.parquet'),
                   pd.read_parquet(folder / 'quotes.parquet'), joblib.load(model_path))


def starter_projections(context, model, family=None, query='', day='today', now=None):
    """Forecast availability is independent of market coverage."""
    now = utcnow() if now is None else pd.Timestamp(now)
    f = context.forecasts
    if f.empty:
        return f.copy()
    f = starter_rows(f.loc[f.model.eq(model)].copy(), now)
    kickoff = pd.to_datetime(f.kickoff_utc, utc=True, errors='coerce')
    f = f.loc[kickoff.gt(now)]
    if day == 'today':
        f = f.loc[pd.to_datetime(f.kickoff_utc, utc=True).dt.tz_convert('America/New_York').dt.date == now.tz_convert('America/New_York').date()]
    if family:
        f = f.loc[f.prop_family.eq(family)]
    if query.strip():
        mask = f.display_name.str.contains(query.strip(), case=False, regex=False)
        mask |= f.team.str.contains(query.strip(), case=False, regex=False)
        f = f.loc[mask]
    return f.copy()


def candidates(context, model, family=None, query='', day='today', now=None):
    """A visible review queue, not verified market-event joins or approved picks."""
    f = starter_projections(context, model, family, query, day, now)
    q = context.quotes
    if f.empty or q.empty:
        return pd.DataFrame()
    q = q.loc[q.market_scope.eq('game') & q.player_id.notna() & q.market_line.notna()].copy()
    q = q.drop_duplicates(['venue', 'market_ticker'], keep=False)
    q = q.rename(columns={'kickoff_utc': 'market_time_hint'})
    columns = ['venue', 'market_ticker', 'player_id', 'prop_family', 'market_line', 'question',
               'market_time_hint', 'rules_primary', 'yes_ask', 'no_ask', 'retrieved_at_utc']
    merged = f.merge(q[[c for c in columns if c in q]], on=['player_id', 'prop_family'], how='inner')
    if merged.empty:
        return merged
    # Date is a candidate hint only; operator review must establish the actual game.
    forecast_day = pd.to_datetime(merged.kickoff_utc, utc=True).dt.tz_convert('America/New_York').dt.date
    market_day = pd.to_datetime(merged.market_time_hint, utc=True, errors='coerce').dt.tz_convert('America/New_York').dt.date
    merged = merged.loc[forecast_day == market_day].copy()
    merged['experiment_status'] = 'Needs contract and player review'
    return merged.sort_values(['kickoff_utc', 'display_name', 'market_line']).reset_index(drop=True)


def board_rows(context, model, family=None, query='', day='today', now=None):
    """Show every eligible forecast, including those without a captured contract.

    Projection-only rows are display records and never synthetic market quotes.
    candidates/get_pair/prepare retain their existing contract requirements.
    """
    now = utcnow() if now is None else pd.Timestamp(now)
    projections = starter_projections(context, model, family, query, day, now)
    contracts = candidates(context, model, family, query, day, now)
    contracts = contracts.assign(has_contract=True)
    linked = contracts.forecast_id if 'forecast_id' in contracts else []
    missing = projections.loc[~projections.forecast_id.isin(linked)].copy() if not projections.empty else projections.copy()
    missing['has_contract'] = False
    for column in ('market_line', 'yes_ask', 'no_ask', 'market_ticker', 'venue', 'question', 'retrieved_at_utc'):
        missing[column] = None
    frames = [frame for frame in (contracts, missing) if not frame.empty]
    if not frames:
        return missing
    return pd.concat(frames, ignore_index=True).sort_values(
        ['kickoff_utc', 'display_name', 'prop_family', 'market_line'], na_position='last').reset_index(drop=True)


def get_pair(context, forecast_id, venue, ticker):
    f = context.forecasts.loc[context.forecasts.forecast_id.eq(forecast_id)]
    q = context.quotes.loc[context.quotes.venue.eq(venue) & context.quotes.market_ticker.eq(ticker)]
    if len(f) != 1 or len(q) != 1:
        raise ValueError('The selected forecast or market is missing or ambiguous. Reload the board.')
    forecast, quote = f.iloc[0].to_dict(), q.iloc[0].to_dict()
    if quote.get('market_scope') != 'game' or any(quote.get(k) != forecast[k] for k in ('player_id', 'prop_family')):
        raise ValueError('The selected market does not match the player and prop.')
    return forecast, quote


def source_bytes(path):
    path = Path(path)
    if not path.is_file() or not 0 < path.stat().st_size <= MAX_FILE_BYTES:
        raise ValueError('Attach a nonempty source file smaller than 20 MB.')
    if path.suffix.lower() not in {'.txt', '.html', '.htm', '.pdf', '.png', '.jpg', '.jpeg', '.json'}:
        raise ValueError('Use a saved report, screenshot, PDF or JSON source file.')
    return path.read_bytes()


def review_rule(forecast, quote, review, now):
    if review.get('identity_confirmed') is not True:
        raise ValueError('Confirm the exact player, teams, game date, prop and threshold against the contract.')
    if review.get('comparator') not in {'at_least', 'over'} or review.get('dnp') not in {'void', 'zero'}:
        raise ValueError('Verify the threshold comparison and non-participation rule.')
    fee = float(review.get('fee_per_contract', -1))
    if not math.isfinite(fee) or fee < 0:
        raise ValueError('Enter the verified fee per contract, including zero only if verified.')
    if review.get('game_status') not in {'ACTIVE', 'STARTER', 'INACTIVE'}:
        raise ValueError('Verify this player’s status for this exact game.')
    observed = pd.to_datetime(review.get('availability_observed_at_utc'), utc=True, errors='coerce')
    kickoff = pd.Timestamp(forecast['kickoff_utc'])
    if pd.isna(observed) or not kickoff - pd.Timedelta(hours=48) <= observed <= now < kickoff:
        raise ValueError('Player-status evidence must be current, observed before recording, and specific to this upcoming game.')
    for key in ('contract_url', 'availability_url', 'review_notes'):
        if not str(review.get(key, '')).strip():
            raise ValueError('Provide both source references and a short explanation of the exact-game match.')
    contract = source_bytes(review.get('contract_file', ''))
    availability = source_bytes(review.get('availability_file', ''))
    rule = {key: forecast[key] for key in ('player_id', 'game_id', 'prop_family')}
    rule.update(market_ticker=quote['market_ticker'], verified=True, comparator=review['comparator'],
                dnp=review['dnp'], fee_per_contract=fee,
                verification='OPERATOR_REVIEWED_EXPERIMENT_ONLY', source_sha256=hashlib.sha256(contract).hexdigest())
    return rule, {'contract.source': contract, 'availability.source': availability}


def model_probability(context, forecast, line, comparator):
    if '__football_draws__' in context.models:
        from forecast_research.journal import probability as research_probability
        return research_probability(context,forecast,line,comparator)
    family, name = forecast['prop_family'], forecast['model']
    model = context.models.get(family)
    if model is None:
        raise ValueError('No matching distribution artifact exists for this prop.')
    distribution = getattr(model, 'distributions', {}).get(name)
    if distribution is not None:
        return float(distribution.probability(forecast['predicted_mean'], line, comparator))
    return probability(family, forecast['predicted_mean'], forecast['predictive_variance'], line,
                       comparator, getattr(model, 'residuals', {}).get(name))


def experimental_decision(forecast, quote, rule, exposures, now):
    """Only the model promotion requirement is waived for this separate experiment."""
    result = recommend(forecast, quote, rule, {'promoted': False}, exposures, now.isoformat())
    blockers = [x for x in result['blockers'] if x != 'MODEL_NOT_PROMOTED']
    if not blockers and (result.get('cash_ev_usd') is None or result['cash_ev_usd'] < .05):
        blockers.append('INSUFFICIENT_NET_EV')
    result.update(eligible=not blockers, blockers=blockers, model_promoted=False,
                  evidence_class='MANUALLY_SELECTED_EXPERIMENT', promotion_eligible=False,
                  live_orders_armed=False, policy=POLICY)
    return result


def read_entries(root):
    entries = []
    for folder in sorted((root / 'data/paper-experiments/entries').glob('*')):
        if not folder.is_dir() or folder.name.startswith('.'):
            continue
        manifest = json.loads((folder / 'manifest.json').read_text())
        if not manifest.get('complete') or manifest.get('live_orders_armed') is not False:
            raise ValueError('An experimental receipt is incomplete or unsafe.')
        for name, sha in manifest['files'].items():
            if Path(name).name != name or digest(folder / name) != sha:
                raise ValueError('An experimental receipt failed verification. Saving and grading are blocked; preserve the files for review.')
        row = json.loads((folder / 'entry.json').read_text())
        if row.get('live_orders_armed') is not False or row.get('promotion_eligible') is not False:
            raise ValueError('An experimental receipt contains invalid authority flags.')
        entries.append(row)
    return entries


def prepare(context, root, forecast_id, venue, ticker, review, now=None):
    now = utcnow() if now is None else pd.Timestamp(now)
    forecast, raw_quote = get_pair(context, forecast_id, venue, ticker)
    if starter_rows(pd.DataFrame([forecast]), now).empty:
        raise ValueError('Paper experiments are starters-only. This player has no current supported starting role.')
    rule, sources = review_rule(forecast, raw_quote, review, now)
    forecast['game_active'] = review['game_status'] in {'ACTIVE', 'STARTER'}
    forecast['status'] = review['game_status']
    # A known exact-game inactive cannot be contradicted by a stale manual active report.
    original = context.forecasts.loc[context.forecasts.forecast_id.eq(forecast_id)].iloc[0]
    if original.get('status') == 'INACTIVE':
        forecast['game_active'] = False
    quote = dict(raw_quote, game_id=forecast['game_id'], observed_at_utc=raw_quote.get('retrieved_at_utc'))
    forecast['p_yes'] = model_probability(context, forecast, float(quote['market_line']), rule['comparator'])
    entries = read_entries(root)
    exposures = {'total': 0.}
    outcomes = pd.read_parquet(context.folder / 'outcomes.parquet') if entries else pd.DataFrame()
    for entry in entries:
        # Release exposure only after an exact final outcome is verified; old entries remain immutable.
        if adjudicate(entry, outcomes, {entry['rule_id']: entry['rule']})['status'] in {'SETTLED', 'VOID'}:
            continue
        for key in ('total', entry['game_id'], entry['player_id']):
            exposures[key] = exposures.get(key, 0.) + float(entry['stake_usd'])
    result = experimental_decision(forecast, quote, rule, exposures, now)
    if raw_quote.get('closed') is True or raw_quote.get('status') not in {'active', 'open'}:
        result.update(eligible=False, blockers=result['blockers'] + ['MARKET_NOT_OPEN'])
    if any(e['venue'] == venue and e['market_ticker'] == ticker for e in entries):
        result.update(eligible=False, blockers=result['blockers'] + ['EXISTING_EXPERIMENT'])
    if pd.Timestamp(context.manifest['created_at_utc']) > now or pd.Timestamp(forecast['as_of_utc']) > now:
        result.update(eligible=False, blockers=result['blockers'] + ['FUTURE_DATED_FORECAST'])
    if pd.Timestamp(forecast['as_of_utc']) >= pd.Timestamp(forecast['kickoff_utc']):
        result.update(eligible=False, blockers=result['blockers'] + ['FORECAST_NOT_PREGAME'])
    return forecast, quote, rule, sources, result


def record_pick(root, run_name, forecast_id, venue, ticker, review):
    """Recheck from immutable source artifacts at click time, then publish once."""
    with ledger_lock(root) as base:
        context = load_context(root)
        if context.folder.name != run_name:
            raise ValueError('The forecast update changed. Reload and review the current candidate before recording.')
        now = utcnow()
        forecast, quote, rule, sources, result = prepare(context, root, forecast_id, venue, ticker, review, now)
        if not result['eligible']:
            raise ValueError('Cannot record yet: ' + ', '.join(result['blockers']))
        key = uuid.uuid4().hex
        rule_id = 'experiment-' + key
        entry = dict(forecast, **{k: v for k, v in result.items() if k not in forecast})
        entry.update(fill_key=key, experiment_id=key, recorded_at_utc=now.isoformat(),
                     venue=venue, market_ticker=ticker, rule_id=rule_id, market_line=quote['market_line'],
                     source_run=context.folder.name, source_manifest_sha256=digest(context.folder / 'manifest.json'),
                     quote_observed_at_utc=quote['observed_at_utc'], rule=rule,
                     quote_snapshot=quote, review=review,
                     status='OPEN', starters_only=True, model_promoted=False, promotion_eligible=False, live_orders_armed=False)
        comparison = context.forecasts.loc[context.forecasts.player_id.eq(forecast['player_id']) &
                                           context.forecasts.game_id.eq(forecast['game_id']) &
                                           context.forecasts.prop_family.eq(forecast['prop_family'])].copy()
        entry['comparison_forecasts'] = comparison.to_dict('records')
        parent = base / 'entries'
        parent.mkdir(exist_ok=True)
        stage = parent / ('.pending-' + key)
        stage.mkdir()
        (stage / 'entry.json').write_bytes(encoded(entry))
        for name, content in sources.items():
            (stage / name).write_bytes(content)
        completed = utcnow()
        quote_time = pd.Timestamp(quote['observed_at_utc'])
        if (completed < now or completed >= pd.Timestamp(forecast['kickoff_utc']) - pd.Timedelta(seconds=1)
                or completed - quote_time > pd.Timedelta(minutes=5)):
            # Keep the incomplete attempt as evidence, but never publish it as a position.
            raise ValueError('The game or price cutoff passed while saving. No experimental pick was recorded.')
        manifest = {'files': {p.name: digest(p) for p in stage.iterdir()},
                    'complete': True, 'completed_at_utc': completed.isoformat(),
                    'live_orders_armed': False, 'policy': POLICY}
        (stage / 'manifest.json').write_bytes(encoded(manifest))
        os.rename(stage, parent / key)
        return safe_json(entry)


def grade_entries(root, persist=False):
    """Calculate from exact final outcomes. Preserve each prior grading snapshot."""
    folder, manifest = read_run(root)
    if folder is None:
        raise ValueError('No outcome publication is available. Refresh current data.')
    outcomes = pd.read_parquet(folder / 'outcomes.parquet')
    records = []
    for entry in read_entries(root):
        result = adjudicate(entry, outcomes, {entry['rule_id']: entry['rule']})
        comparisons = []
        if result['status'] == 'SETTLED':
            for forecast in entry.get('comparison_forecasts', []):
                comparisons.append({'model': forecast['model'], 'prediction': forecast['predicted_mean'],
                                    'absolute_error': abs(forecast['predicted_mean'] - result['actual_outcome'])})
        records.append(dict(entry, settlement=result, comparison_errors=comparisons))
    if persist:
        with ledger_lock(root) as base:
            grades = base / 'grades'
            grades.mkdir(exist_ok=True)
            payload = {'graded_at_utc': utcnow().isoformat(), 'outcome_run': folder.name,
                       'outcome_manifest_sha256': digest(folder / 'manifest.json'),
                       'records': records, 'live_orders_armed': False, 'promotion_eligible': False}
            path = grades / (uuid.uuid4().hex + '.json')
            with path.open('xb') as stream:
                stream.write(encoded(payload))
    return records
