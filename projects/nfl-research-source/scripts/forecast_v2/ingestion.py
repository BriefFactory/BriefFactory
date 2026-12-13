"""Append captures; never relabel retrieval time or overwrite legacy canonical data."""
import io
import json
from pathlib import Path
import urllib.request
import urllib.error
import pandas as pd
from .evidence import now, digest, write_json

BASE = 'https://github.com/nflverse/nflverse-data/releases/download'


def capture(root, season):
    folder = root / 'data/current-season' / now().replace(':', '').replace('+', '_')
    folder.mkdir(parents=True)
    assets = {'games.csv': f'{BASE}/schedules/games.csv',
              'stats.parquet': f'{BASE}/stats_player/stats_player_week_{season}.parquet',
              'rosters.parquet': f'{BASE}/weekly_rosters/roster_weekly_{season}.parquet',
              'depth.parquet': f'{BASE}/depth_charts/depth_charts_{season}.parquet',
              'pbp.parquet': f'{BASE}/pbp/play_by_play_{season}.parquet'}
    records = {}
    for name, url in assets.items():
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                payload = response.read()
                modified = response.headers.get('Last-Modified')
            (folder / name).write_bytes(payload)
            records[name] = {'url': url, 'observed_at_utc': now(), 'http_last_modified': modified,
                             'sha256': digest(folder / name), 'bytes': len(payload), 'status': 'OK'}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            records[name] = {'url': url, 'observed_at_utc': now(), 'status': 'UNAVAILABLE',
                             'error_type': type(exc).__name__}
        print(f"capture {name}: {records[name]['status']}", flush=True)
    # Discover published reports for every weekday; never guess future article URLs.
    if records['games.csv']['status']=='OK':
        from build_passing_yards_outcomes import load_games
        from .event_sources import capture_sources
        capture_sources(folder, load_games(folder/'games.csv'), records)
    write_json(folder / 'manifest.json', {'season': season, 'assets': records})
    write_json(root / 'data/current-season/latest.json', {'capture_dir': str(folder.relative_to(root))})
    return folder


def current_inactives(root,games,rosters,asof):
    from .event_sources import read_reports
    return read_reports(root, games, rosters, asof)[0]


def load_inputs(root, season, fresh=False):
    from build_player_prop_outcomes import build_family_rows
    from build_passing_yards_outcomes import load_games, latest_capture
    from prop_families import PROGRAM_FAMILIES
    historic_path = root / 'data/canonical/player-prop-outcomes.parquet'
    history = pd.read_parquet(historic_path)
    # Legacy timestamps describe reconstructed data; never claim prospective availability.
    history['evidence_class'] = 'RECONSTRUCTED_HISTORICAL'
    paths = [historic_path]
    pointer = root / 'data/current-season/latest.json'
    folder = capture(root, season) if fresh else (
        root / json.loads(pointer.read_text())['capture_dir'] if pointer.exists() else None)
    health = {'season': season, 'blockers': [], 'historical_evidence': 'RECONSTRUCTED'}
    old = latest_capture(root)
    schedule_path = old / 'schedules/games.csv'
    rosters = pd.DataFrame()
    if folder:
        manifest = json.loads((folder / 'manifest.json').read_text())
        paths.append(folder / 'manifest.json')
        health['capture'] = manifest
        for name, record in manifest['assets'].items():
            event_asset = name.startswith(('event-', 'inactives-week-'))
            if record['status'] != 'OK':
                if not event_asset:
                    health['blockers'].append('CURRENT_' + name.upper() + '_UNAVAILABLE')
                continue
            path = folder / name
            if digest(path) != record['sha256']:
                raise ValueError('Capture content hash mismatch')
            paths.append(path)
            age = (pd.Timestamp.now(tz='UTC') - pd.Timestamp(record['observed_at_utc'])).total_seconds()/3600
            if age > 30 and not event_asset:
                health['blockers'].append('STALE_' + name.upper())
        if (folder / 'games.csv').exists():
            schedule_path = folder / 'games.csv'
        if (folder / 'rosters.parquet').exists():
            rosters = pd.read_parquet(folder / 'rosters.parquet')
            rosters['source_observed_at_utc'] = manifest['assets']['rosters.parquet']['observed_at_utc']
    games = load_games(schedule_path)
    raw_schedule = pd.read_csv(schedule_path,usecols=['game_id','home_score','away_score'])
    final_ids = set(raw_schedule.loc[raw_schedule.home_score.notna() & raw_schedule.away_score.notna(),'game_id'])
    games['event_final'] = games.game_id.isin(final_ids)
    paths.append(schedule_path)
    if folder and (folder / 'stats.parquet').exists():
        stats = pd.read_parquet(folder / 'stats.parquet')
        observed = manifest['assets']['stats.parquet']['observed_at_utc']
        frames = [build_family_rows(stats, games, spec, folder.name, observed)
                  for spec in PROGRAM_FAMILIES.values() if spec.wave == 1]
        current = pd.concat(frames, ignore_index=True)
        current['evidence_class'] = 'OBSERVED_CAPTURE'
        current['source_available_at_utc'] = observed
        history = pd.concat([history, current], ignore_index=True).drop_duplicates(
            ['player_id', 'game_id', 'prop_family'], keep='last')
    if history.loc[history.season == season].empty:
        health['blockers'].append('NO_CURRENT_SEASON_OUTCOMES')
    if rosters.empty:
        health['blockers'].append('NO_CURRENT_ROSTER')
    health['outcome_rows'] = len(history)
    health['latest_outcome_kickoff'] = str(history.kickoff_utc.max())
    health['current_outcome_rows'] = int((history.season == season).sum())
    # Targets are an internal opportunity label, never a sportsbook feature.
    from prop_families import FamilySpec,PASS_CATCHERS
    target_spec=FamilySpec('targets','receiving targets','targets',PASS_CATCHERS,'count')
    target_frames=[]
    historic_manifest=json.loads((old/'manifest.json').read_text())
    for s in range(2022,season):
        stat_path=old/'stats_player'/f'stats_player_week_{s}.parquet'
        if stat_path.exists():
            target_frames.append(build_family_rows(pd.read_parquet(stat_path),games,target_spec,old.name,historic_manifest['retrieved_at_utc']))
            paths.append(stat_path)
    if folder and (folder/'stats.parquet').exists():
        target_frames.append(build_family_rows(stats,games,target_spec,folder.name,observed))
    if target_frames:
        history=pd.concat([history,*target_frames],ignore_index=True).drop_duplicates(['player_id','game_id','prop_family'],keep='last')
    from .labels import repair_pbp_labels
    from build_pbp_prop_outcomes import load_pbp
    old_seasons = [s for s in range(2022,season) if (old/'pbp'/f'play_by_play_{s}.parquet').exists()]
    pbp_paths = [old/'pbp'/f'play_by_play_{s}.parquet' for s in old_seasons]
    if old_seasons:
        old_manifest = json.loads((old/'manifest.json').read_text())
        history = repair_pbp_labels(history,games,load_pbp(old,old_seasons),old.name,old_manifest['retrieved_at_utc'])
        paths += pbp_paths
    if folder and (folder/'pbp.parquet').exists():
        columns = ['game_id','play_id','touchdown','td_player_id','td_team','yards_gained',
                   'complete_pass','rush_attempt','receiver_player_id','rusher_player_id']
        history = repair_pbp_labels(history,games,pd.read_parquet(folder/'pbp.parquet',columns=columns),
                                   folder.name,manifest['assets']['pbp.parquet']['observed_at_utc'])
    history['event_final'] = history.game_id.isin(final_ids)
    history['source_sha256'] = digest(historic_path)
    if folder and (folder/'stats.parquet').exists():
        history.loc[history.season==season,'source_sha256'] = digest(folder/'stats.parquet')
    if folder and (folder/'pbp.parquet').exists():
        history.loc[(history.season==season)&history.prop_family.isin(['first_td','team_first_td','longest_reception','longest_rush']),
                    'source_sha256']=digest(folder/'pbp.parquet')
    expected=set(games.loc[(games.season==season)&games.event_final,'game_id'])
    present=set(history.loc[history.season==season,'game_id'])
    health['final_games_expected']=len(expected)
    health['final_games_with_labels']=len(expected & present)
    health['missing_final_games']=sorted(expected-present)
    if expected-present: health['blockers'].append('MISSING_COMPLETED_GAME_LABELS')
    health['unsupported_asof_features']=['historical game-active lists','historical routes','timestamped historical weather']
    health['outcome_rows'] = len(history)
    health['current_outcome_rows'] = int((history.season==season).sum())
    return history, games, rosters, health, paths
