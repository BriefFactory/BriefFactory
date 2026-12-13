"""Read exact scheduled NFL events instead of a truncated general search."""
import pandas as pd


def scheduled_events(client, games):
    events=[]; coverage=[]
    for g in games:
        day=str(pd.Timestamp(g['kickoff_utc']).tz_convert('America/New_York').date())
        teams=[str(g[k]).lower() for k in ('away_team','home_team')]
        teams=[{'la':'lar','jax':'jax'}.get(t,t) for t in teams]
        slug=f'nfl-{teams[0]}-{teams[1]}-{day}'
        try:
            payload=client.raw.events.retrieve_by_slug(slug)
            event=payload.get('event',payload)
            if event.get('slug')!=slug:raise ValueError('Event identity mismatch')
            events.append(event);coverage.append(dict(slug=slug,status='CAPTURED',markets=len(event.get('markets',[]))))
        except Exception as exc:
            coverage.append(dict(slug=slug,status='UNAVAILABLE',error_type=type(exc).__name__))
    return events,coverage
