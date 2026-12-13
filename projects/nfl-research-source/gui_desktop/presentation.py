"""Read-only, plain-language views of one verified forecast publication.

These helpers never select a winning model, alter eligibility or write evidence.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

MODELS = {
    'baseline': 'Reference model',
    'opportunity_coherent': 'Team workload model',
    'catboost': 'Pattern learning model',
    'learned_shrinkage': 'Player + position model',
    'opportunity': 'Workload and efficiency',
    'ensemble': 'Combined model',
    'football_core': 'Core data model',
    'football_enhanced': 'Enhanced data model',
}
BINARY = {s+suffix for s in ('anytime_td','first_td','team_first_td') for suffix in ('','__h1','__h2','__q1','__q2','__q3','__q4')}
FAMILIES = {'anytime_td': 'Anytime touchdown', 'first_td': 'First touchdown of game',
            'team_first_td': 'First touchdown for team', 'attempts': 'Passing attempts',
            'completions': 'Passing completions', 'passing_tds': 'Passing touchdowns',
            'rushing_tds': 'Rushing touchdowns', 'receiving_tds': 'Receiving touchdowns',
            'fantasy_points_ppr': 'Fantasy points (point per reception)'}
EASTERN = 'America/New_York'


def plain(value):
    if '__' in str(value) or str(value) in {'fantasy_points_pp','passing_rushing_yards','total_tds','scored_tds','longest_completion'}:
        try:
            from forecast_research.catalog import title
            return title(value)
        except (ImportError,ValueError): pass
    return FAMILIES.get(str(value), str(value).replace('_', ' ').capitalize())


def number(value, family=''):
    if value is None or pd.isna(value):
        return 'Not available'
    return f'{float(value):.1%}' if family in BINARY else f'{float(value):,.1f}'


def local_time(value):
    stamp = pd.to_datetime(value, utc=True, errors='coerce')
    return 'Time not available' if pd.isna(stamp) else stamp.tz_convert(EASTERN).strftime('%a %b %d · %I:%M %p %Z')


def availability(row):
    status = str(row.get('status', ''))
    if status == 'INACTIVE':
        return 'Confirmed out'
    if status == 'STARTER':
        return 'Confirmed starter'
    if row.get('role_status') == 'BACKUP':
        return 'Backup · excluded from paper picks'
    if row.get('role_status') == 'ROLE_CONFLICT':
        return 'Starting role disputed · needs checking'
    if row.get('role_status') == 'LISTED_STARTER':
        return 'Listed starter · ' + ('active confirmed' if status == 'ACTIVE' else 'game status pending')
    if status == 'ACTIVE':
        return 'Confirmed active; role may vary'
    if row.get('roster_member') is True or row.get('roster_member') == True:
        return 'On roster; game status unconfirmed'
    return 'Roster and game status need checking'


def starter_rows(frame, now=None):
    """Only current supported starting roles; never infer them from roster membership."""
    required = {'role_status', 'role_expires_at_utc', 'roster_member', 'status'}
    if not required.issubset(frame.columns):
        return frame.iloc[:0].copy()
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    expiry = pd.to_datetime(frame.role_expires_at_utc, utc=True, errors='coerce')
    return frame.loc[frame.role_status.isin(['LISTED_STARTER', 'CONFIRMED_STARTER']) &
                     frame.roster_member.eq(True) & ~frame.status.eq('INACTIVE') & expiry.gt(now)].copy()


@dataclass
class Snapshot:
    manifest: dict
    forecasts: pd.DataFrame
    recommendations: pd.DataFrame
    readiness: dict
    health: dict
    prospective: dict
    evaluation: dict
    decisions: pd.DataFrame


def load_snapshot(root: Path):
    from gui_desktop.paths import ensure_gui_path
    ensure_gui_path()
    # evidence.py is also the authoritative loader used by the research screens.
    import sys
    scripts = str(root / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from forecast_v2.evidence import read_run
    folder, manifest = read_run(root)
    if folder is None:
        raise ValueError('No complete forecast update has been saved yet.')
    def read(name):
        return json.loads((folder / name).read_text(encoding='utf-8'))
    return Snapshot(manifest, pd.read_parquet(folder / 'forecasts.parquet'),
                    pd.read_csv(folder / 'recommendations.csv'), read('readiness.json'),
                    read('data-health.json'), read('prospective-evaluation.json'),
                    read('evaluation.json') if (folder / 'evaluation.json').exists() else {},
                    pd.read_parquet(folder / 'decision-review.parquet'))


def filter_forecasts(frame, period='upcoming', family=None, query='', now=None):
    if frame.empty:
        return frame.copy()
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    kick = pd.to_datetime(frame.kickoff_utc, utc=True, errors='coerce')
    mask = pd.Series(True, index=frame.index)
    if period != 'all':
        mask &= kick > now
        if period in {'today', 'tomorrow'}:
            day = now.tz_convert(EASTERN).date() + pd.Timedelta(days=int(period == 'tomorrow'))
            mask &= kick.dt.tz_convert(EASTERN).dt.date == day
    if family:
        mask &= frame.prop_family.eq(family)
    if query.strip():
        match = pd.Series(False, index=frame.index)
        for col in ('display_name', 'team', 'opponent'):
            if col in frame:
                match |= frame[col].fillna('').astype(str).str.contains(query.strip(), case=False, regex=False)
        mask &= match
    return frame.loc[mask].copy()


def load_research_projections(root):
    """Load the same verified publication used by Player research."""
    import sys
    scripts = str(root / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from forecast_research.pipeline import read
    from forecast_research.invalidations import reason
    folder, manifest = read(root, 'forecasts')
    if folder is None:
        raise ValueError('No upgraded forecast update has been published yet.')
    finding = reason(root, folder)
    if finding:
        raise ValueError('This upgraded forecast was excluded: ' + finding)
    return pd.read_parquet(folder / 'forecasts.parquet'), dict(manifest,projection_draws_path=str(folder/'draws.npy'))


def projection_rows(frame, markets=None,anchor_model='football_core'):
    """One row per exact player/event/prop; no averaging or model promotion."""
    rows, keys = [], []
    if frame.empty:
        return pd.DataFrame(), keys
    for key, group in frame.groupby(['player_id', 'game_id', 'prop_family'], sort=False):
        first = group.iloc[0]
        family = key[2]
        row = {'Player': first.display_name, 'Prop': plain(family)}
        if markets is not None:
            anchor = group.loc[group.model.eq(anchor_model)]
            if anchor.empty:
                anchor = group.loc[group.model.eq('baseline')]
            row.update(markets.overview((anchor.iloc[0] if not anchor.empty else first).to_dict()))
        models = ('football_core', 'football_enhanced') if group.model.str.startswith('football_').any() else ('baseline', 'opportunity_coherent', 'catboost')
        for model in models:
            values = group.loc[group.model.eq(model), 'predicted_mean']
            row[MODELS[model]] = number(values.iloc[0], family) if len(values) == 1 else 'Not available'
        row['Game'] = f'{first.team} vs {first.opponent}'
        row['Kickoff (Eastern)'] = local_time(first.kickoff_utc)
        means = pd.to_numeric(group.predicted_mean, errors='coerce').dropna()
        row['All-model spread'] = (f'{number(means.min(), family)} – {number(means.max(), family)}'
                                   if len(means) > 1 else 'Not enough models')
        row['Player status'] = availability(first.to_dict())
        rows.append(row)
        keys.append(key)
    return pd.DataFrame(rows), keys


def current_picks(snapshot, now=None):
    """Do not present a saved, expired recommendation as current."""
    rows = snapshot.recommendations.copy()
    if not snapshot.readiness.get('promoted') or rows.empty:
        return rows.iloc[:0]
    rows = starter_rows(rows, now)
    required = {'quote_observed_at_utc', 'kickoff_utc', 'eligible'}
    if not required.issubset(rows.columns):
        return rows.iloc[:0]
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    quote = pd.to_datetime(rows.quote_observed_at_utc, utc=True, errors='coerce')
    kickoff = pd.to_datetime(rows.kickoff_utc, utc=True, errors='coerce')
    decision_time = pd.to_datetime(snapshot.manifest.get('decision_as_of_utc'), utc=True, errors='coerce')
    if pd.isna(decision_time) or decision_time > now:
        return rows.iloc[:0]
    age = now - quote
    return rows.loc[rows.eligible.eq(True) & quote.le(decision_time) & age.ge(pd.Timedelta(0)) &
                    age.le(pd.Timedelta(minutes=5)) & kickoff.gt(now)]


def next_steps(snapshot, now=None):
    steps = []
    if not snapshot.readiness.get('promoted'):
        steps.append('Models are still being tested. Record forecasts before games, then compare them with final results. Refreshing alone cannot finish this testing.')
    health = snapshot.health
    if health.get('blockers'):
        steps.append('Some input data failed checks. Refresh the data; unresolved source problems block approved recommendations. Your own practice predictions can still be saved with those limitations recorded.')
    unconfirmed = health.get('game_availability', {}).get('unconfirmed', 0)
    if unconfirmed:
        steps.append(f'{unconfirmed:,} player/game records lack confirmed game status in this update. Refresh when game-specific active/inactive reports are available.')
    codes = set()
    if 'blockers' in snapshot.decisions:
        for items in snapshot.decisions.blockers:
            if isinstance(items, (list, tuple)) or hasattr(items, 'tolist'):
                codes.update(str(x) for x in items)
    if 'EXACT_EVENT_CONTRACT_MAPPING_UNVERIFIED' in codes or 'rules_verified' in snapshot.readiness.get('blockers', []):
        steps.append('Market contracts still need verification: the exact player, game, threshold, fees and non-participation rules must match.')
    explanations = {
        'INSUFFICIENT_NET_EV': 'Some contracts do not offer enough estimated value after fees. A projection alone does not make a price worthwhile.',
        'PORTFOLIO_EXPOSURE_CAP': 'Some selections exceed the practice limits for a player, game or the whole portfolio. Review existing positions in Advanced.',
        'EXISTING_POSITION': 'Some contracts already have an open paper position, so another entry is excluded.',
        'NO_EXECUTABLE_SIDE_WITH_SIZE': 'Some markets lack an available price with enough displayed size. Refresh the market information.',
        'QUOTE_IDENTITY_MISMATCH': 'Some market records do not match the exact player, game and prop. Those records need review.',
        'INVALID_PROBABILITY': 'Some model probabilities failed checks. Those forecasts need review before they can support a pick.',
        'RULE_OR_FEES_UNVERIFIED': 'Some contract rules or fees are unverified. Check those terms against the source contract.',
    }
    steps.extend(text for code, text in explanations.items() if code in codes)
    if len(current_picks(snapshot, now)) == 0:
        steps.append('No approved selections pass all checks. You can still save your own practice prediction in Paper picks → Place a paper pick. Verified trade simulations require fresh prices and available size; old positions remain in Advanced.')
    return steps or ['Review current paper selections and refresh immediately before recording a paper entry.']


def evaluation_rows(report, prospective=False):
    records = []
    if prospective:
        entries = []
        for key, score in report.get('scores', {}).items():
            identity, family, model = key.rsplit(':', 2)
            entries.append((family, model, score, identity))
    else:
        entries = [(family, model, score, '') for family, detail in report.get('families', {}).items()
                   for model, score in detail.get('models', {}).items()]
    for family, model, score, identity in entries:
        binary = 'brier' in score
        metric = 'brier' if binary else 'mae'
        record = {'Prop': plain(family), 'Model': MODELS.get(model, plain(model)),
                  'Scored forecasts': score.get('n', 0),
                  'Error measure': 'Probability error (lower is better)' if binary else 'Average miss (prop units)',
                  'Error': round(score[metric], 4 if binary else 2)}
        record['Large-miss error (RMSE)']=round(score['rmse'],2) if score.get('rmse') is not None else None
        record['95th-percentile miss']=round(score['absolute_error_p95'],2) if score.get('absolute_error_p95') is not None else None
        coverage=score.get('interval_80_coverage')
        record['Inside estimated 80% range']=f'{coverage:.1%}' if coverage is not None else 'Not measured'
        if prospective:
            record['Games'] = score.get('n_games', 0)
            record['Weeks'] = score.get('n_weeks', 0)
            record['Version'] = identity[:12]
            record['Approved for paper use'] = 'Yes' if score.get('promoted') else 'No'
        else:
            baseline = report['families'][family]['models'].get('baseline', {}).get(metric)
            change = (1 - score[metric] / baseline) * 100 if baseline else None
            record['Compared with reference'] = ('Reference' if model == 'baseline' else
                'Not comparable' if change is None else f'{abs(change):.1f}% {"less" if change >= 0 else "more"} error')
        records.append(record)
    return pd.DataFrame(records)
