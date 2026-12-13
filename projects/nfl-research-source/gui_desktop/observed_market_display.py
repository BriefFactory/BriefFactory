"""Root-proved observed display only; never supplies numeric execution inputs."""
import hashlib
import json
from pathlib import Path
import math
import re
import pandas as pd

IDENTITY=('player_id','game_id','team','opponent','kickoff_utc','period','prop_family')


def identity(forecast):
    values={k:forecast.get(k) for k in IDENTITY}
    if values['kickoff_utc'] is not None:
        kickoff=pd.Timestamp(values['kickoff_utc'])
        if kickoff.tzinfo is None:raise ValueError('Forecast kickoff timezone required')
        values['kickoff_utc']=kickoff.tz_convert('UTC').isoformat()
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def bytes_checked(path,limit):
    if path.resolve()!=path.absolute() or path.is_symlink() or path.stat().st_nlink!=1 or path.stat().st_size>limit:raise ValueError('Display proof/input alias or size refused')
    raw=path.read_bytes()
    if len(raw)>limit:raise ValueError('Display input size refused')
    return raw


def sha(raw):return hashlib.sha256(raw).hexdigest()


def unique_pairs(items):
    result={}
    for key,value in items:
        if key in result:raise ValueError('Duplicate proof field')
        result[key]=value
    return result


def stamp(value):
    if not isinstance(value,str) or not re.search(r'(Z|[+-]\d\d:\d\d)$',value):raise ValueError('Explicit observation/review timezone required')
    result=pd.to_datetime(value,utc=True,errors='raise')
    if pd.isna(result):raise ValueError('Missing display clock')
    return result


class DisplayOnly:
    def __init__(self,records=(),error=''):
        self._records=records;self.error=error

    def details(self,forecast,now):
        from gui_desktop.presentation import local_time
        from gui_desktop.market_comparison import price
        found=[]
        try:forecast_key=identity(forecast)
        except (TypeError,ValueError,OverflowError):return found
        for binding,raw in self._records:
            if binding['forecast_identity_sha256']!=forecast_key:continue
            observed=stamp(raw['retrieved_at_utc']);age=now-observed
            if age<pd.Timedelta(0):continue
            line=binding['market_line'];rule=binding['comparator']
            found.append({'Venue':{'kalshi':'Kalshi','polymarket_us':'Polymarket US'}[binding['venue']],
                'Market line':f'{line:g}+' if rule=='at_least' else f'Over {line:g}',
                'Line / price status':'Fresh observation' if age<=pd.Timedelta(minutes=5) else f'Stale · {int(age.total_seconds()/60)} min old',
                'Observed Yes bid':price(raw.get('yes_bid')),'Observed Yes quote':price(raw.get('yes_ask')),
                'Observed No bid':price(raw.get('no_bid')),'Observed No quote':price(raw.get('no_ask')),
                'Observed UTC':raw['retrieved_at_utc'],'Observed (Eastern)':local_time(raw['retrieved_at_utc']),
                'Root review UTC':binding['_reviewed_at_utc'],'Contract':binding['market_ticker'],
                'Use':'RESEARCH_ONLY · SETTLEMENT_UNVERIFIED · no model edge or execution',
                'Yes available ask':'Unavailable','No available ask':'Unavailable',
                'Yes verified fee':'Unavailable','No verified fee':'Unavailable',
                'Displayed depth':'Unavailable; never inferred from volume',
                'Game / period':binding['game_id']+' / '+binding['period'],
                'Comparator':rule,'Rules':'SETTLEMENT_UNVERIFIED: no DNP/void/push assertion'})
        return found

    def notice(self):
        return ('Observed research display unavailable: '+self.error if self.error else
                f'{len(self._records)} Root-proved display bindings; RESEARCH_ONLY / SETTLEMENT_UNVERIFIED, original clocks; venue activity is not player availability')


def load(root,reference,now=None):
    root=Path(root).resolve();now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    try:
        # Fixed Root-managed local sidecars, never a path supplied by the proof.
        home=root/'data/market-evidence'
        pin=bytes_checked(home/'display-only-proof.sha256',128).decode().strip()
        if not re.fullmatch(r'[0-9a-f]{64}',pin):raise ValueError('Root proof hash pin missing')
        proof_raw=bytes_checked(home/'display-only-proof.json',1024**2)
        if sha(proof_raw)!=pin:raise ValueError('Root proof hash changed')
        proof=json.loads(proof_raw,object_pairs_hook=unique_pairs)
        if set(proof)!={'schema','authority','reviewed_at_utc','market_manifest_sha256','observations_sha256','bindings'}:raise ValueError('Exact fixed proof fields required; no proof-supplied paths')
        if proof.get('schema')!='nfl-observed-display-v1' or proof.get('authority')!='ROOT_RESEARCH_DISPLAY_ONLY':raise ValueError('Display-only Root authority required')
        reviewed=stamp(proof['reviewed_at_utc'])
        if reviewed>now:raise ValueError('Future review refused')
        if proof['market_manifest_sha256']!=reference['manifest_sha256']:raise ValueError('Proof belongs to another market packet')
        folder=root/reference['capture_dir']
        if not folder.resolve().is_relative_to(home) or folder.resolve().parent!=home:raise ValueError('Fixed imported market path required')
        meta_raw=bytes_checked(folder/'manifest.json',1024**2)
        if sha(meta_raw)!=reference['manifest_sha256']:raise ValueError('Imported manifest changed')
        meta=json.loads(meta_raw)
        raw=bytes_checked(folder/'observations.parquet',64*1024**2)
        if sha(raw)!=proof['observations_sha256'] or meta.get('files',{}).get('observations.parquet')!=sha(raw):raise ValueError('Original observations hash changed')
        import io
        observations=pd.read_parquet(io.BytesIO(raw)).to_dict('records')
        bindings=proof['bindings']
        if not isinstance(bindings,list) or not 1<=len(bindings)<=6:raise ValueError('One to six exact Root bindings required')
        records=[];seen=set()
        for binding in bindings:
            if set(binding)!={*IDENTITY,'forecast_identity_sha256','purpose','settlement_status','venue','market_ticker','event_ticker','raw_display_name','quote_source_sha256','market_line','comparator','side_mapping'}:raise ValueError('Exact binding fields required')
            if binding.get('purpose')!='RESEARCH_ONLY' or binding.get('settlement_status')!='UNVERIFIED':raise ValueError('Not a display-only proof')
            key=(binding['venue'],binding['market_ticker'])
            if key in seen or key[0] not in {'kalshi','polymarket_us'}:raise ValueError('Duplicate or unknown venue binding')
            seen.add(key)
            if any(not isinstance(binding.get(k),str) or not binding[k] for k in IDENTITY):raise ValueError('Complete exact forecast identity required')
            if binding['forecast_identity_sha256']!=identity(binding):raise ValueError('Forecast identity proof mismatch')
            matches=[q for q in observations if (q.get('venue'),q.get('market_ticker'))==key]
            if len(matches)!=1:raise ValueError('Raw contract identity missing/ambiguous')
            q=matches[0]
            if q.get('market_scope')!='game' or binding['period']!='game':raise ValueError('No season/unknown period substitution')
            if binding['quote_source_sha256']!=q.get('quote_source_sha256') or not any(a.get('sha256')==binding['quote_source_sha256'] for a in meta['raw_assets']):raise ValueError('Wrong raw response binding')
            if binding['raw_display_name']!=q.get('display_name_raw') or binding['prop_family']!=q.get('prop_family'):raise ValueError('Wrong raw player/stat proof')
            line=binding['market_line']
            if isinstance(line,bool) or not isinstance(line,(float,int)) or not math.isfinite(line) or line!=q.get('market_line'):raise ValueError('Wrong exact threshold')
            from paper_experiments.suggestions import comparator
            if binding['comparator'] not in {'at_least','over'} or comparator(q)!=binding['comparator']:raise ValueError('Wrong threshold comparator')
            expected={'yes':'at_least','no':'below'} if binding['comparator']=='at_least' else {'yes':'over','no':'at_most'}
            if binding.get('side_mapping')!=expected:raise ValueError('Wrong observed side mapping')
            if binding.get('event_ticker')!=q.get('event_ticker'):raise ValueError('Wrong exact raw event proof')
            if q['venue']=='kalshi':
                token=str(q['event_ticker']).split('-')[-1]
                day=stamp(binding['kickoff_utc']).tz_convert('America/New_York').strftime('%y%b%d').upper()
                aliases={'LA':['LA','LAR'],'WAS':['WAS','WSH'],'GB':['GB','GBP'],'NE':['NE','NEP'],'NO':['NO','NOS'],'TB':['TB','TBB'],'SF':['SF','SFO'],'KC':['KC','KCC'],'LV':['LV','LVR']}
                a=aliases.get(binding['team'],[binding['team']]);b=aliases.get(binding['opponent'],[binding['opponent']])
                if not any(token in {day+x+y,day+y+x} for x in a for y in b):raise ValueError('Wrong raw event date/team')
            if q['venue']=='polymarket_us' and (q.get('game_id')!=binding['game_id'] or q.get('period')!=binding['period']):raise ValueError('US exact game/period not bound')
            observed=stamp(q['retrieved_at_utc'])
            if observed>reviewed or observed>now:raise ValueError('Review predates bound raw or quote is future')
            stamp(binding['kickoff_utc'])
            records.append((dict(binding,_reviewed_at_utc=proof['reviewed_at_utc']),q))
        return DisplayOnly(records)
    except (OSError,ValueError,KeyError,TypeError,OverflowError) as exc:
        return DisplayOnly(error=type(exc).__name__+': '+str(exc))
