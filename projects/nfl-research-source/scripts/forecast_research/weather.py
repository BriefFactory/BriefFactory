"""Prospective NWS weather evidence. Unknown venues/roof state stay explicit."""
import io
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from forecast_v2.evidence import digest,now,write_json
from .pipeline import new_folder,publish
from .sources import load

STADIUMS='https://github.com/user-attachments/files/17464644/stadiums.csv'

def capture(root,season,opener=urllib.request.urlopen):
    folder=new_folder(root,'weather');assets,manifest=load(root,season,names=('schedule',))
    schedule=assets.get('schedule',pd.DataFrame())
    if schedule.empty:raise ValueError('Weather requires a current schedule')
    def fetch(url,path):
        request=urllib.request.Request(url,headers={'User-Agent':'Lane06FootballResearch/1.0','Accept':'application/geo+json'})
        with opener(request,timeout=15) as response:payload=response.read()
        path.write_bytes(payload);return payload
    try:
        raw=fetch(STADIUMS,folder/'stadiums.csv');locations=pd.read_csv(io.BytesIO(raw))
        locations=locations.drop_duplicates(['stadium_id','latitude','longitude']).drop_duplicates('stadium_id',keep=False)
    except Exception as exc:
        write_json(folder/'weather.json',[dict(status='VENUE_SOURCE_UNAVAILABLE',error_type=type(exc).__name__)])
        publish(root,folder,dict(status='UNAVAILABLE',feature_eligible=False));return folder
    stamp=pd.Timestamp(now());days=pd.to_datetime(schedule.gameday,utc=True)
    schedule=schedule.loc[schedule.season.eq(season)&days.ge(stamp.normalize())&days.le(stamp+pd.Timedelta(days=6))]
    joined=schedule.merge(locations,on='stadium_id',how='left',validate='many_to_one',suffixes=('','_location'))
    def game_weather(g):
        row={k:g.get(k) for k in ['game_id','stadium_id','stadium','roof','latitude','longitude','country']}
        row={k:None if pd.isna(v) else v for k,v in row.items()}
        row.update(observed_at_utc=now(),feature_eligible=False,feature_reason='Prospective weather archive; no historical as-of training coverage')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',str(g['game_id'])):return dict(row,status='INVALID_EVENT_ID')
        if pd.isna(g.get('latitude')) or g.get('country')!='United States':return dict(row,status='VENUE_UNSUPPORTED')
        try:
            points=json.loads(fetch(f"https://api.weather.gov/points/{g['latitude']:.4f},{g['longitude']:.4f}",folder/(g['game_id']+'-points.json')))
            url=points['properties']['forecastHourly']
            if not url.startswith('https://api.weather.gov/'):raise ValueError('Unexpected weather endpoint')
            payload=json.loads(fetch(url,folder/(g['game_id']+'-hourly.json')))
            kickoff=pd.Timestamp(str(g['gameday'])+' '+str(g['gametime']),tz='America/New_York').tz_convert('UTC')
            periods=[p for p in payload['properties']['periods'] if kickoff<=pd.Timestamp(p['endTime']) and pd.Timestamp(p['startTime'])<kickoff+pd.Timedelta(hours=4)]
            return dict(row,status='CURRENT' if periods else 'OUTSIDE_FORECAST_HORIZON',
                published_at_utc=payload['properties'].get('generatedAt'),url=url,periods=periods,
                roof_note='Outdoor weather; an unknown or retractable roof is not assumed open')
        except Exception as exc:return dict(row,status='UNAVAILABLE',error_type=type(exc).__name__)
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(game_weather,joined.to_dict('records')))
    write_json(folder/'weather.json',rows)
    publish(root,folder,dict(stadium_source=STADIUMS,stadium_source_sha256=digest(folder/'stadiums.csv'),
        source_documentation='https://www.weather.gov/documentation/services-web-api',feature_eligible=False))
    return folder
