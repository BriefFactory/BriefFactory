"""Pregame cohorts and observed-exposure histories shared by replay and inference."""
import numpy as np


def usable(records):
    return [r for r in records if r.get('full_game_participation','PLAYED') not in {'DNP','UNKNOWN'}]


def cohort(position,records):
    recent=usable(records)[-10:]
    def avg(c):
        v=[float(r.get(c,0) or 0) for r in recent]
        return float(np.nanmean(v)) if v else 0.
    if position=='QB':return 'QB_RUN' if avg('rushing_attempts')>=5 else 'QB_PASS'
    if position in {'RB','HB','FB'}:return 'RB_RECEIVING' if avg('targets')>avg('rushing_attempts')*.4 else 'RB_RUSH'
    return position


def exposure_records(records,position):
    recent=usable(records)[-10:]
    # Only normalize observed shortened exposure relative to this player's earlier
    # normal usage; low RB/WR snap share alone is not evidence of injury.
    result=[]
    previous=[]
    for r in recent:
        d=dict(r);share=r.get('offense_pct',np.nan)
        normal=float(np.median(previous[-8:])) if previous else (1. if position=='QB' else np.nan)
        if np.isfinite(share) and share>0:
            if r.get('period','game')=='game' and np.isfinite(normal) and share<normal*.6:
                scale=min(normal/share,3.)
                for c in ['attempts','completions','passing_yards','passing_tds','interceptions','rushing_attempts','rushing_yards','rushing_tds','targets','receptions','receiving_yards','receiving_tds','scrambles','kneels','dropbacks','sacks']:
                    if c in d and np.isfinite(d[c]):d[c]*=scale
            previous.append(float(share))
        result.append(d)
    return result
