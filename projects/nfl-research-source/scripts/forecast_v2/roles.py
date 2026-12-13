"""Current, exact-team listed roles; depth-chart membership is not game-active proof."""
import json
import pandas as pd
from .evidence import digest


def load_depth(root, asof):
    pointer = root / 'data/current-season/latest.json'
    if not pointer.exists():
        return pd.DataFrame(), {}
    folder = (root / json.loads(pointer.read_text())['capture_dir']).resolve()
    if not folder.is_relative_to((root / 'data/current-season').resolve()):
        raise ValueError('Invalid role capture path')
    manifest = json.loads((folder / 'manifest.json').read_text())
    record = manifest['assets'].get('depth.parquet', {})
    if record.get('status') != 'OK':
        return pd.DataFrame(), record
    path = folder / 'depth.parquet'
    if digest(path) != record['sha256']:
        raise ValueError('Depth-chart source checksum mismatch')
    observed = pd.to_datetime(record.get('observed_at_utc'), utc=True, errors='coerce')
    now = pd.Timestamp(asof)
    if pd.isna(observed) or not now - pd.Timedelta(hours=30) <= observed <= now:
        return pd.DataFrame(), record
    depth = pd.read_parquet(path)
    required = {'dt', 'team', 'gsis_id', 'pos_abb', 'pos_slot', 'pos_rank'}
    if not required.issubset(depth):
        raise ValueError('Depth-chart schema unavailable')
    depth['source_dt'] = pd.to_datetime(depth.dt, utc=True, errors='coerce')
    depth = depth.loc[depth.source_dt.le(now) & depth.source_dt.ge(now - pd.Timedelta(hours=30))].copy()
    if depth.empty:
        return depth, record
    latest = depth.groupby('team').source_dt.transform('max')
    depth = depth.loc[depth.source_dt.eq(latest)].copy()
    depth['pos_abb'] = depth.pos_abb.replace({'PK': 'K', 'HB': 'RB'})
    depth['listed_rank'] = pd.to_numeric(depth.pos_rank, errors='coerce')
    # The live feed numbers WRs across multiple formation slots (1, 2, 3...),
    # not just their depth within each slot. Keep every slot's first listed player.
    groups = ['team', 'pos_abb', 'pos_slot'] + (['pos_grp_id'] if 'pos_grp_id' in depth else [])
    depth['listed_rank'] = depth.groupby(groups).listed_rank.rank(method='dense')
    return depth, record


def role_for(player, depth, record, state, asof):
    now = pd.Timestamp(asof)
    role = {'role_status': 'ROLE_UNKNOWN', 'listed_rank': None, 'listed_starter': False,
            'role_source_sha256': record.get('sha256'), 'role_observed_at_utc': record.get('observed_at_utc'),
            'role_source_dt': None, 'role_expires_at_utc': None}
    if state.get('status') == 'INACTIVE' or not state.get('roster_member'):
        return dict(role, role_status='UNAVAILABLE')
    if state.get('starter') is True and state.get('status') == 'STARTER':
        return dict(role, role_status='CONFIRMED_STARTER', listed_starter=True,
                    role_expires_at_utc=player['kickoff_utc'])
    if depth.empty:
        return role
    team = depth.loc[depth.team.eq(player['team'])]
    matches = team.loc[team.gsis_id.astype(str).eq(str(player['player_id'])) & team.pos_abb.eq(player['position'])]
    if matches.empty:
        return role
    ranks = matches.listed_rank.dropna()
    if ranks.empty:
        return role
    first = matches.iloc[0]
    expiry = min(pd.Timestamp(player['kickoff_utc']), first.source_dt + pd.Timedelta(hours=30))
    role.update(listed_rank=float(ranks.min()), role_source_dt=first.source_dt.isoformat(),
                role_expires_at_utc=expiry.isoformat())
    if expiry <= now:
        return role
    # A shared first rank at one formation slot is unresolved, not two starters.
    for slot in matches.loc[matches.listed_rank.eq(1), 'pos_slot'].unique():
        rank_one = team.loc[team.pos_slot.eq(slot) & team.pos_abb.eq(player['position']) & team.listed_rank.eq(1)]
        if rank_one.gsis_id.nunique(dropna=False) != 1:
            return dict(role, role_status='ROLE_CONFLICT')
    if player['position'] == 'QB':
        if team.loc[team.pos_abb.eq('QB') & team.listed_rank.eq(1), 'gsis_id'].nunique(dropna=False) != 1:
            return dict(role, role_status='ROLE_CONFLICT')
    return dict(role, role_status='LISTED_STARTER' if ranks.min() == 1 else 'BACKUP', listed_starter=bool(ranks.min() == 1))


def retain_starting_qbs(future, states):
    """Conditional QB forecasts are only meaningful for one supported starter per team."""
    if future.empty:
        return future
    accepted = set()
    qbs = future.loc[future.position.eq('QB')].drop_duplicates(['player_id', 'game_id'])
    for (_game, _team), rows in qbs.groupby(['game_id', 'team']):
        keys = [(row.player_id, row.game_id) for row in rows.itertuples()]
        confirmed = [key for key in keys if states[key].get('role_status') == 'CONFIRMED_STARTER']
        listed = [key for key in keys if states[key].get('listed_starter') is True]
        chosen = confirmed if confirmed else listed
        if len(chosen) == 1:
            accepted.add(chosen[0])
        for key in keys:
            if key not in accepted and states[key].get('listed_starter'):
                states[key].update(listed_starter=False, role_status='ROLE_CONFLICT' if len(chosen)>1 else 'BACKUP')
    mask = [row['position'] != 'QB' or (row['player_id'], row['game_id']) in accepted
            for row in future.to_dict('records')]
    return future.loc[mask].copy()
