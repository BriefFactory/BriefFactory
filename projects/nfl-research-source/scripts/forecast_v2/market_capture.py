"""Fresh venue captures in an isolated decision-only namespace. No order methods."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd
from .evidence import now,digest,write_json


def capture_quotes(root):
    from kalshi_player_props import PLAYER_PROP_SERIES,extract_market,join_market_row
    from gamma_player_props import build_identity_index
    folder=root/'data/market-evidence'/now().replace(':','').replace('+','_')
    folder.mkdir(parents=True)
    identity_path=root/'data/canonical/player-identity.parquet'
    index=build_identity_index(pd.read_parquet(identity_path).to_dict('records'))
    rows=[]; records=[]; coverage={}; counts={}
    base='https://api.elections.kalshi.com/trade-api/v2/markets'
    for series in sorted(PLAYER_PROP_SERIES):
        from forecast_research.fees import capture as capture_fees
        def fee_fetch(url):
            with urllib.request.urlopen(url,timeout=20) as response:return response.read()
        fee_terms=capture_fees(folder,series,fee_fetch,root=root)
        cursor=None
        seen_cursors=set()
        counts[series]={'raw':0,'parsed':0,'unparsed':0}
        for page in range(100):
            params={'series_ticker':series,'status':'open','limit':1000}
            if cursor: params['cursor']=cursor
            url=base+'?'+urllib.parse.urlencode(params)
            try:
                with urllib.request.urlopen(url,timeout=20) as response: raw=response.read()
                data=json.loads(raw)
                path=folder/f'{series}-{page}.json'; path.write_bytes(raw)
                observed=now()
                sha=digest(path)
                records.append({'path':path.name,'sha256':sha,'observed_at_utc':observed})
                for item in data.get('markets',[]):
                    counts[series]['raw']+=1
                    parsed=extract_market(item,series)
                    if parsed is None:
                        counts[series]['unparsed']+=1
                        continue
                    counts[series]['parsed']+=1
                    row=join_market_row(parsed,index)
                    # Explicit unit handling for the API's legacy cents fields.
                    for side in ('yes','no'):
                        for kind in ('ask','bid'):
                            key=f'{side}_{kind}'
                            if item.get(key+'_dollars') is not None:
                                row[key]=float(item[key+'_dollars'])
                            elif item.get(key) is not None:
                                row[key]=float(item[key])/100
                        size=item.get(side+'_ask_size_fp',item.get(side+'_ask_size'))
                        row[side+'_ask_size']=float(size) if size is not None else None
                    # Verified binary reciprocity: NO ask depth is the observed
                    # YES bid depth at the complementary price, not lifetime volume.
                    if row.get('no_ask_size') is None and row.get('no_ask') is not None and row.get('yes_bid') is not None:
                        bid_size=item.get('yes_bid_size_fp',item.get('yes_bid_size'))
                        if bid_size is not None and abs(row['no_ask']-(1-row['yes_bid']))<1e-6:
                            row['no_ask_size']=float(bid_size)
                    if row.get('prop_family') in {'anytime_td','first_td','team_first_td'} and row.get('market_line') is None:
                        row['market_line']=.5
                    row.update(venue='kalshi',retrieved_at_utc=observed,quote_source_sha256=sha)
                    row.update(fee_terms)
                    rows.append(row)
                cursor=data.get('cursor')
                coverage[series]='COMPLETE' if not cursor else 'PAGINATING'
                if not cursor: break
                if cursor in seen_cursors:
                    coverage[series]='TRUNCATED_REPEATED_CURSOR'
                    break
                seen_cursors.add(cursor)
                time.sleep(.2)
            except Exception as exc:
                coverage[series]='UNAVAILABLE_'+type(exc).__name__
                break
        if cursor and coverage.get(series)=='PAGINATING': coverage[series]='TRUNCATED_PAGE_LIMIT'
        print(f'market capture {series}: {coverage[series]}',flush=True)
    venues={'kalshi':{'series_coverage':coverage,'series_counts':counts,'n_rows':len(rows)},
            'polymarket_us':{'status':'NOT_CAPTURED'}}
    # Reuse the existing authenticated read client if credentials are already configured.
    # No credentials, exception bodies, account data or order methods enter artifacts.
    try:
        from polymarket_us_creds import load_polymarket_us_creds
        if load_polymarket_us_creds(required=False):
            from polymarket_us_nfl import PolymarketUSNflClient
            from capture_polymarket_us_nfl_player_props import _list_nfl_prop_event_slugs,_fetch_markets_via_events
            from polymarket_us_player_props import normalize_us_market,looks_like_nfl_player_prop
            from gamma_player_props import join_gsis
            client=PolymarketUSNflClient(required_creds=True)
            from polymarket_schedule import scheduled_events
            from game_research import store as game_store
            context_folder,_=game_store.read(root,'context')
            games=[]
            if context_folder:
                schedule=pd.read_parquet(context_folder/'schedule.parquet');stamp=pd.Timestamp(now())
                games=schedule.loc[schedule.kickoff_utc.gt(stamp)&schedule.kickoff_utc.le(stamp+pd.Timedelta(days=8))].to_dict('records')
            events,event_coverage=scheduled_events(client,games)
            raw=[];event_games={}
            for event in events:
                slug=event['slug']
                for game in games:
                    day=str(pd.Timestamp(game['kickoff_utc']).tz_convert('America/New_York').date())
                    away={'LA':'LAR'}.get(game['away_team'],game['away_team']).lower()
                    home={'LA':'LAR'}.get(game['home_team'],game['home_team']).lower()
                    if slug==f'nfl-{away}-{home}-{day}':event_games[slug]=game
                for item in event.get('markets',[]):
                    raw.append(dict(item,_event={k:event.get(k) for k in ['id','slug','title','startTime','startDate']}))
            path=folder/'polymarket-us-markets.json'
            path.write_text(json.dumps(raw,default=str),encoding='utf-8')
            observed=now(); sha=digest(path); n=0
            for item in raw:
                row=normalize_us_market(item,event=item.get('_event'))
                if row is None or not looks_like_nfl_player_prop(row): continue
                game=event_games.get(row['event_slug'])
                if row['market_scope']!='game' or game is None:continue
                row.update(join_gsis(row['display_name_raw'],row['prop_family'],index))
                row.update(game_id=game['game_id'],kickoff_utc=pd.Timestamp(game['kickoff_utc']).isoformat(),period='game')
                # Retain unresolved identities as untradeable catalog observations.
                row.update(venue='polymarket_us',retrieved_at_utc=observed,quote_source_sha256=sha)
                rows.append(row); n+=1
            records.append({'path':path.name,'sha256':sha,'observed_at_utc':observed})
            venues['polymarket_us']={'status':'CATALOG_ONLY_SIZE_AND_IDENTITY_REQUIRE_VERIFICATION','n_rows':n,
                                      'event_coverage':event_coverage,'n_events':len(events)}
        else:
            venues['polymarket_us']={'status':'CREDENTIALS_UNAVAILABLE'}
    except Exception as exc:
        venues['polymarket_us']={'status':'UNAVAILABLE','error_type':type(exc).__name__}
    print('market capture polymarket_us: '+venues['polymarket_us']['status'],flush=True)
    table=pd.DataFrame(rows)
    table.to_parquet(folder/'quotes.parquet',index=False)
    write_json(folder/'manifest.json',{'observed_at_utc':now(),'raw_assets':records,'venues':venues,
        'fee_assets':{p.name:digest(p) for p in folder.iterdir() if p.name.startswith('fee-') or p.name.endswith('-fee-series.json')},
        'quotes_sha256':digest(folder/'quotes.parquet'),'identity_sha256':digest(identity_path),
        'live_orders_armed':False})
    write_json(root/'data/market-evidence/latest.json',{'capture_dir':str(folder.relative_to(root))})
    return table,venues,folder
