"""Bounded, attributable schedule evidence; current series fees are fetched separately."""
import json
import re
import uuid
from pathlib import Path
from datetime import datetime,timedelta,timezone
from forecast_v2.evidence import digest,now,write_json

URL='https://kalshi.com/docs/kalshi-fee-schedule.pdf'
FORMULA='2026-07-07-taker-centicent'
MAX_AGE=timedelta(hours=72)
RECHECK=timedelta(hours=6)


def publish(root,source,kind,observed=None):
    base=Path(root)/'data/market-fee-schedules';out=base/(now().replace(':','').replace('+','_')+'-'+uuid.uuid4().hex[:6]);out.mkdir(parents=True)
    name='schedule.pdf' if kind=='downloaded_pdf' else 'review.json'
    (out/name).write_bytes(source)
    meta=dict(source_url=URL,formula=FORMULA,evidence_kind=kind,observed_at_utc=observed or now(),file=name,sha256=digest(out/name))
    write_json(out/'manifest.json',meta);write_json(base/'latest.json',dict(path=out.name,sha256=digest(out/'manifest.json')))
    return out,meta


def reviewed(root,*,source_url,effective_date,confirmed,notes):
    """Explicit review of the official document when its download transport is unavailable."""
    if not confirmed or source_url!=URL or effective_date!='2026-07-07':raise ValueError('Unsupported or unreviewed fee schedule')
    receipt=dict(source_url=source_url,effective_date=effective_date,reviewed_at_utc=now(),
        evidence_kind='official_document_text_review',formula=FORMULA,taker_coefficient=.07,
        rounding='Combined position cost and fee rounded upward to USD 0.0001',
        multiplier='Must come from current series API evidence',notes=notes)
    result=publish(root,json.dumps(receipt,indent=2).encode(),'official_document_text_review')
    write_json(Path(root)/'data/market-fee-schedules/fetch-state.json',dict(next_check_utc=(datetime.now(timezone.utc)+RECHECK).isoformat()))
    return result


def cached(root):
    base=Path(root)/'data/market-fee-schedules';pointer=base/'latest.json'
    if not pointer.exists():return None,None
    p=json.loads(pointer.read_text());out=(base/p['path']).resolve()
    if not out.is_relative_to(base.resolve()) or digest(out/'manifest.json')!=p['sha256']:raise ValueError('Fee schedule evidence changed')
    m=json.loads((out/'manifest.json').read_text())
    if Path(m['file']).name!=m['file'] or digest(out/m['file'])!=m['sha256'] or m['formula']!=FORMULA or m['source_url']!=URL:raise ValueError('Fee schedule evidence changed')
    return out,m


def obtain(root,folder,fetch):
    stamp=datetime.now(timezone.utc);out,meta=cached(root) if root else (None,None)
    age=stamp-datetime.fromisoformat(meta['observed_at_utc']) if meta else None
    if age is not None and age<timedelta(0):raise ValueError('Future fee evidence timestamp')
    state_path=Path(root)/'data/market-fee-schedules/fetch-state.json' if root else folder/'fee-fetch-state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    next_check=datetime.fromisoformat(state['next_check_utc']) if state.get('next_check_utc') else stamp
    due=not meta or age>=RECHECK
    if due and stamp>=next_check:
        try:
            raw=fetch(URL)
        except Exception as exc:
            failure=dict(observed_at_utc=now(),error_type=type(exc).__name__,http_status=getattr(exc,'code',None))
            write_json(folder/'fee-schedule-unavailable.json',failure)
            delay=RECHECK
            retry=getattr(exc,'headers',{}).get('Retry-After') if getattr(exc,'headers',None) else None
            if retry:
                try:delay=max(delay,timedelta(seconds=float(retry)))
                except ValueError:
                    from email.utils import parsedate_to_datetime
                    try:delay=max(delay,parsedate_to_datetime(retry)-stamp)
                    except (ValueError,TypeError):pass
            state=dict(**failure,next_check_utc=(stamp+delay).isoformat(),review_required=state.get('review_required',False))
            write_json(state_path,state)
        else:
            target=folder/'fee-schedule.pdf';target.write_bytes(raw)
            if not raw.startswith(b'%PDF'):raise ValueError('Fee schedule was not a PDF')
            from pypdf import PdfReader
            text=re.sub(r'\s+',' ',''.join(p.extract_text() or '' for p in PdfReader(target).pages[:2])).lower()
            if not all(s in text for s in ['july 7, 2026','0.07','centicent','fee + positioncost']):
                # A changed document supersedes old evidence; never fall back here.
                write_json(state_path,dict(next_check_utc=(stamp+RECHECK).isoformat(),review_required=True))
                raise ValueError('Changed fee schedule requires review')
            if root:out,meta=publish(root,raw,'downloaded_pdf');age=timedelta(0)
            else:meta=dict(file=target.name,sha256=digest(target),evidence_kind='downloaded_pdf',observed_at_utc=now(),formula=FORMULA);out=folder;age=timedelta(0)
            state=dict(next_check_utc=(stamp+RECHECK).isoformat())
            write_json(state_path,state)
    if state.get('review_required'):raise ValueError('Changed fee schedule requires review')
    if meta is None or age>MAX_AGE:raise ValueError('Recent verified fee schedule unavailable')
    name='fee-schedule.pdf' if meta['evidence_kind']=='downloaded_pdf' else 'fee-schedule-review.json'
    target=folder/name
    if target!=out/meta['file']:target.write_bytes((out/meta['file']).read_bytes())
    return dict(fee_schedule_sha256=digest(target),fee_formula=FORMULA,fee_source_url=URL,
        fee_schedule_observed_at_utc=meta['observed_at_utc'],fee_evidence_kind=meta['evidence_kind'],fee_schedule_max_age_hours=72)
