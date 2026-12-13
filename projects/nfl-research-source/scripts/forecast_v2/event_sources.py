"""Discover official availability sources and bind reports to scheduled events."""
import html as html_lib
import json
import re
import urllib.request
from urllib.parse import urljoin, urlparse
import pandas as pd
from .evidence import now, digest


def text(value):
    return ' '.join(html_lib.unescape(re.sub('<[^>]+>', ' ', value)).split())


def capture_sources(folder, games, assets):
    """No guessed article slugs, day-of-week restriction, or active-by-absence inference."""
    def fetch(name, url):
        try:
            with urllib.request.urlopen(url, timeout=25) as response:
                payload = response.read()
            (folder/name).write_bytes(payload)
            assets[name] = dict(url=url, status='OK', observed_at_utc=now(),
                                sha256=digest(folder/name), bytes=len(payload), scope='EVENT_AVAILABILITY')
            return payload.decode('utf-8', errors='replace')
        except (OSError, TimeoutError) as exc:
            assets[name] = dict(url=url, status='UNAVAILABLE', observed_at_utc=now(),
                                error_type=type(exc).__name__, scope='EVENT_AVAILABILITY')
            return ''
    fetch('event-injuries.html', 'https://www.nfl.com/injuries/')
    index = fetch('event-news.html', 'https://www.nfl.com/news/')
    links = sorted({urljoin('https://www.nfl.com', html_lib.unescape(link))
                    for link in re.findall(r'href=["\']([^"\']+)', index)
                    if 'inactive' in link.lower()})
    for i, url in enumerate(links[:40]):
        parsed = urlparse(url)
        if parsed.scheme == 'https' and parsed.netloc == 'www.nfl.com' and parsed.path.startswith('/news/'):
            fetch(f'event-inactives-{i:02}.html', url)


def injury_items(document, games):
    """Official game-status column only. Practice DNP is never game DNP."""
    from nfl_inactives import TEAM_NICK_TO_ABBR
    season = re.search(r'(20\d\d) NFL Injury Report', document)
    week = re.search(r'Injuries\s*-\s*WEEK\s+(\d+)', document, re.I)
    if not season or not week:
        return []
    expected = games.loc[(games.season == int(season[1])) & (games.week == int(week[1]))]
    rows = []
    for match in re.finditer(r'<section class="nfl-o-injury-report__unit">(.*?)</section>', document, re.S):
        section = match[1]
        teams = re.findall(r'class="nfl-c-matchup-strip__team-abbreviation">(.*?)</span>', section, re.S)
        teams = {text(t).replace('LAR','LA').replace('WSH','WAS') for t in teams}
        if len(teams) != 2:
            continue
        group = expected.loc[expected.team.isin(teams) & expected.opponent.isin(teams)]
        if group.game_id.nunique() != 1:
            continue
        # Date headings precede each day; require the published day as well as week/pair.
        headings = re.findall(r'<h2 class="d3-o-section-title">(.*?)</h2>', document[:match.start()], re.S)
        if not headings:
            continue
        day = re.sub(r'(\d+)(ST|ND|RD|TH)', r'\1', text(headings[-1]), flags=re.I).split(',')[-1].strip()
        date = pd.to_datetime(f'{day} {season[1]}', errors='coerce')
        if pd.isna(date) or set(pd.to_datetime(group.kickoff_utc, utc=True).dt.tz_convert('America/New_York').dt.date) != {date.date()}:
            continue
        tables = re.findall(r'd3-o-section-sub-title"><span>(.*?)</span>.*?<tbody>(.*?)</tbody>', section, re.S)
        for label, body in tables:
            team = TEAM_NICK_TO_ABBR.get(text(label).upper())
            if team not in teams:
                continue
            for tr in re.findall(r'<tr[^>]*>(.*?)</tr>', body, re.S):
                cells = [text(c) for c in re.findall(r'<td[^>]*>(.*?)</td>', tr, re.S)]
                if len(cells) == 5 and cells[4].upper() in {'OUT','DOUBTFUL','QUESTIONABLE'}:
                    rows.append(dict(game_id=group.iloc[0].game_id, team=team, display_name_raw=cells[0],
                                     injury_designation=cells[4].upper(),
                                     status='INACTIVE' if cells[4].upper()=='OUT' else 'INJURY_UNCERTAIN'))
    return rows


def read_reports(root, games, rosters, asof):
    from nfl_inactives import parse_ldjson_dates, parse_inactive_items
    pointer = root/'data/current-season/latest.json'
    if not pointer.exists() or rosters.empty:
        return pd.DataFrame(), {}
    folder = (root/json.loads(pointer.read_text())['capture_dir']).resolve()
    if not folder.is_relative_to((root/'data/current-season').resolve()):
        raise ValueError('Availability source outside lane archive')
    manifest = json.loads((folder/'manifest.json').read_text())
    cutoff = pd.Timestamp(asof)
    kickoff = pd.to_datetime(games.kickoff_utc, utc=True)
    upcoming = games.loc[(kickoff>cutoff)&(kickoff<cutoff+pd.Timedelta(days=7))]
    health = {str(r.game_id):dict(kickoff_utc=r.kickoff_utc, reports=[],
        status='NOT_DUE' if pd.Timestamp(r.kickoff_utc)-cutoff>pd.Timedelta(minutes=90) else 'UNCONFIRMED')
        for r in upcoming.drop_duplicates('game_id').itertuples()}
    normalize = lambda value: re.sub('[^a-z0-9]', '', str(value).lower())
    rows = []
    for name, asset in manifest['assets'].items():
        if not (name.startswith('event-') or name.startswith('inactives-week-')) or name == 'event-news.html':
            continue
        observed = pd.to_datetime(asset.get('observed_at_utc'), utc=True, errors='coerce')
        if asset.get('status')!='OK' or pd.isna(observed) or not cutoff-pd.Timedelta(hours=30)<=observed<=cutoff:
            continue
        path = folder/name
        if digest(path)!=asset['sha256']:
            raise ValueError('Availability evidence checksum mismatch')
        document = path.read_text(encoding='utf-8', errors='replace')
        items = []
        if name=='event-injuries.html':
            items = injury_items(document, upcoming)
        else:
            dates = parse_ldjson_dates(document)
            published = pd.to_datetime(dates['date_published'], utc=True, errors='coerce')
            if pd.isna(published) or published>observed or cutoff-published>pd.Timedelta(hours=48):
                continue
            for item in parse_inactive_items(document):
                match = upcoming.loc[upcoming.team.eq(item['team']) &
                    pd.to_datetime(upcoming.kickoff_utc, utc=True).le(published+pd.Timedelta(hours=48))]
                if match.game_id.nunique()==1:
                    items.append(dict(item, game_id=match.iloc[0].game_id, status='INACTIVE',
                                      injury_designation='OFFICIAL_INACTIVE'))
        for item in items:
            match = upcoming.loc[upcoming.game_id.eq(item['game_id']) & upcoming.team.eq(item['team'])]
            if len(match)!=1:
                continue
            event = match.iloc[0]
            roster = rosters.loc[rosters.team.eq(event.team)&rosters.season.eq(event.season)&rosters.week.eq(event.week)]
            player = roster.loc[roster.full_name.map(normalize).eq(normalize(item['display_name_raw']))]
            if len(player)!=1:
                continue
            rows.append(dict(item, player_id=player.iloc[0].gsis_id, observed_at_utc=observed.isoformat(),
                expires_at_utc=event.kickoff_utc, source_sha256=asset['sha256'], source_url=asset['url']))
            health[str(event.game_id)]['reports'].append(dict(team=event.team, source_url=asset['url'],
                source_sha256=asset['sha256'], observed_at_utc=observed.isoformat(), status=item['status']))
    for event in health.values():
        if event['reports']:
            event['status']='PARTIAL_REPORTS_GAME_ACTIVE_STILL_UNCONFIRMED'
    return pd.DataFrame(rows), health
