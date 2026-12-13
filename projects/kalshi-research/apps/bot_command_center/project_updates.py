"""Deterministic bubble copy from retained exports, with per-message provenance."""
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

def count(value):
    if type(value) is int and value >= 0:return value
    if isinstance(value,str) and value.isascii() and value.isdigit() and len(value)<16:return int(value)
    return None

def stamp(value):
    try:
        date=datetime.fromisoformat(value.replace('Z','+00:00'))
        if date.tzinfo:
            try:
                return date.astimezone(ZoneInfo('America/New_York')).strftime('%H:%M:%S ET')
            except ZoneInfoNotFoundError:
                return date.astimezone(timezone.utc).strftime('%H:%M:%S UTC')
    except (AttributeError,TypeError,ValueError):pass
    return 'time unknown'

def amount(value):
    if isinstance(value,bool):return None
    try:
        number=Decimal(str(value))
        if number.is_finite() and number>=0:return f'${number:,.2f}'
    except (InvalidOperation,ValueError):pass
    return None

def build_updates(bot, source):
    """Reported facts, never invented inner thoughts, actions, wins or permissions."""
    rows=[];fact_timestamp=bot.get('heartbeat')
    def add(text,evidence,tone='progress',timestamp=None,export='status'):
        if text not in [row['text'] for row in rows]:
            rows.append(dict(text=text,evidence=evidence,tone=tone,stamp=stamp(timestamp or fact_timestamp),export=export))
    state=bot.get('state','unavailable')
    if state=='unavailable':add('No readable status export. Current project activity is unknown.','status.json','warning');return rows
    if state=='error':add('The status export reports an error. Current progress is not confirmed.','error / phase','warning');return rows
    if state=='unknown':add('Heartbeat time is missing or invalid. Current activity is unknown.','heartbeat','warning');return rows
    if state=='stale':
        age=bot.get('age')
        add(f'Status is stale: last heartbeat {int(age)}s ago. Current activity is unknown.' if isinstance(age,(int,float)) else 'Status is stale. Current activity is unknown.','heartbeat','warning');return rows
    if state=='stopped':add('The export reports paused or stopped. No ongoing work is inferred.','phase / paused / stopping','warning');return rows
    if bot.get('phase')=='exchange_closed':add('Exchange closed, according to this export. Waiting for the market to reopen.','waiting.reason','waiting')
    elif state=='waiting':add('The source reports a wait state. See the lab report for details.','waiting','waiting')

    ident=bot.get('id')
    if ident=='learning' and 'result_as_of' in bot:
        fact_timestamp=bot.get('result_as_of') or 'time unknown'
        result_age=bot.get('result_age')
        if result_age is None or result_age < -5 or result_age>120:
            add('Learning results are retained or have an invalid time. New results are not confirmed.','as_of / heartbeat','warning');return rows
    reference=source.get('main_reference')
    if isinstance(reference,dict) and reference.get('status') in ('held','pending','unavailable'):
        add('The Main comparison reference is held or unavailable in this export.','main_reference.status','warning')
    holds=source.get('current_holds')
    if isinstance(holds,dict) and holds:add(f'The source lists {len(holds)} current hold categories. See the lab report.','current_holds','warning')
    if source.get('funding_unresolved') is True:add('Funding is unresolved in the export. Fully accounted results are not confirmed.','funding_unresolved','warning')
    if source.get('pairing_error'):add('Pairing review has an error. Its retained review may be outdated.','pairing_error','warning')
    pending=count(source.get('pending_labels',source.get('pending_event_count')))
    if pending is not None:add(f'{pending:,} pending labels/events reported; this is not a completed result.','pending_labels / pending_event_count')

    if ident=='supervisor':
        lanes=[v for v in source.get('lanes',[]) if isinstance(v,dict)] if isinstance(source.get('lanes'),list) else []
        if lanes:
            stopped=sum(v.get('intentional_stop') is True for v in lanes)
            active=[v for v in lanes if v.get('intentional_stop') is not True]
            mismatch=sum(v.get('identity_matches') is False for v in active)
            stalled=sum(v.get('economic_progress_stalled') is True for v in active)
            if mismatch:add(f'Supervisor flags {mismatch} non-stopped lane(s) with identity mismatches.','lanes[].identity_matches','warning')
            if stalled:add(f'Supervisor flags {stalled} non-stopped lane(s) with stalled economic progress.','lanes[].economic_progress_stalled','warning')
            add(f'Supervisor export lists {len(lanes)} lanes; {stopped} are intentionally stopped.','lanes / lanes[].intentional_stop')
            if all(v.get('identity_matches') is True for v in active) and active:add(f'All {len(active)} non-stopped lane identities match in the supervisor export.','lanes[].identity_matches')
    if ident=='learning':
        candidates=source.get('comparisons')
        if isinstance(candidates,list):
            valid=[v for v in candidates if isinstance(v,dict)]
            held=sum(v.get('evidence_hold') is True for v in valid)
            if held:add(f'{held} candidate views carry evidence holds; no adoption is implied.','comparisons[].evidence_hold','warning')
            add(f'{len(valid)} candidate evaluation views are in the current export.','comparisons')
        observed=count(source.get('observation_count'))
        if observed is not None:add(f'{observed:,} observations reported by the learning export.','observation_count')
        if source.get('auto_adoption') is False:add('Automatic adoption is disabled in this export.','auto_adoption')
        hashes=count(source.get('verified_raw_hashes'));hits=count(source.get('verification_cache_hits'))
        if hashes is not None and hits is not None:add(f'Learning export: {hashes:,} raw-hash verifications and {hits:,} cache hits reported.','verified_raw_hashes / verification_cache_hits')
    if ident=='calibrators':
        report=source.get('report') if isinstance(source.get('report'),dict) else {}
        readiness=report.get('readiness') if isinstance(report.get('readiness'),dict) else {}
        events=count(readiness.get('complete_events'));days=count(readiness.get('test_days'))
        if events is not None and days is not None:add(f'Matched calibration report: {events:,} complete events across {days} test days. Scores are not trading P&L.','report.readiness.complete_events / test_days')
        if readiness.get('promotion_authorized') is False:add('Calibration report does not authorize promotion.','report.readiness.promotion_authorized')
    if ident in ('perps','coverage'):
        fee_age=bot.get('fee_age')
        if fee_age is not None and fee_age>=0:add('The exported fee scenario has expired. New-entry fee validity is not confirmed.','fee_valid_until','warning')
        misses=count(source.get('missing_horizon'))
        if misses:add(f'{misses} future direction-check horizons are missing. They are not counted as losses or zero returns.','missing_horizon','warning')
        for report in bot.get('retained_reports',[]):
            matched=count(report.get('matched'))
            if matched is not None:add(f'Dated matched evaluation: {matched} asset/time buckets. Research only; no promotion implied.','EVALUATION.json.matched_observations.same_asset_bucket_and_candle_end',timestamp=report.get('timestamp'),export='evaluation')
        if source.get('policy') in ('multi_perp_1x_v1','multi_perp_coverage_v2'):
            add('Original contiguous-candle experiment. Its banks remain separate.' if source['policy']=='multi_perp_1x_v1' else 'Separate sparse-coverage experiment. Greater activity does not establish an edge.','policy')
        for asset,v in bot.get('assets',{}).items():
            name=asset.removeprefix('KX').removesuffix('PERP')
            if v.get('funding_unknown') is True or v.get('funding_error_reported') is True:add(f'{name}: funding is unresolved or reports an error.','assets.'+asset+'.funding_unknown / funding_error','warning')
            if any(v.get(k) is True for k in ('hold_reported','entry_hold_reported','input_error_reported')):add(f'{name}: the export reports an input or entry hold. See the lab report.','assets.'+asset+'.hold / entry_hold / input_error','warning')
            coverage=v.get('coverage',{});observed=count(coverage.get('observed'));expected=count(coverage.get('expected'));missing=count(coverage.get('missing'))
            if observed is not None and expected is not None and missing is not None:
                reason=v.get('reasons',{}).get('momentum')
                add(f'{name}: {observed}/{expected} minute observations, {missing} missing.'+(f' Momentum: {reason}.' if reason else ''),'assets.'+asset+'.candle_coverage / last_entry_reasons.momentum')
    if ident=='timing':
        report=source.get('report') if isinstance(source.get('report'),dict) else {}
        pending=count(report.get('pending_events'))
        if pending is not None:add(f'Timing report: {pending} pending events; missing labels stay pending.','report.pending_events')
        scenarios=report.get('scenarios') if isinstance(report.get('scenarios'),dict) else {}
        for key,v in scenarios.items():
            if not isinstance(v,dict):continue
            missing=count(v.get('missing_probes'))
            if missing:
                add(f'Probe {str(key)[:35]}: {missing} missing probe results. No fill is inferred.',f'report.scenarios.{key}.missing_probes','warning');break
        slots=report.get('slots') if isinstance(report.get('slots'),dict) else {}
        for key in ('30','20','10'):
            v=slots.get(key)
            if not isinstance(v,dict):continue
            forecasts=count(v.get('forecasts'));priced=count(v.get('priced_events'))
            if forecasts is not None and priced is not None:add(f'{key}s slot: {forecasts} forecasts and {priced} priced events reported.',f'report.slots.{key}.forecasts / priced_events')
        for key,v in scenarios.items():
            if not isinstance(v,dict):continue
            no_fills=count(v.get('observed_no_fills'))
            if no_fills:
                add(f'Probe {str(key)[:35]}: {no_fills} observed no-fills. These are not missing probes.',f'report.scenarios.{key}.observed_no_fills');break
    if ident=='cross':
        counters=source.get('counts') if isinstance(source.get('counts'),dict) else {}
        for key,description in [('strike_selection','strike-selection records'),('basket','basket observations; these are not trades')]:
            number=count(counters.get(key))
            if number is not None:add(f'Feasibility export: {number:,} {description}.',f'counts.{key}')
    if ident=='research':
        age=bot.get('report_age')
        if isinstance(age,(int,float)) and age>=0:
            add(f'The separate research report was {int(age)}s old when read. Its findings have their own timestamp.','REPORT.json.created_at','warning' if age>600 else 'progress',timestamp=bot.get('report_created_at'),export='report')
    if ident=='flow':
        for key,description in [('complete_captures','complete tape captures'),('incomplete_or_invalid_captures','incomplete/invalid captures')]:
            number=count(source.get(key))
            if number is not None:add(f'The flow export reports {number:,} {description}.',key)
    if ident=='main':
        families=source.get('experiments')
        if isinstance(families,dict):
            for family,v in families.items():
                if not isinstance(v,dict):continue
                decisions=count(v.get('decisions'))
                if decisions is not None:add(f'{str(family)[:30]}: {decisions:,} decisions in the export.',f'experiments.{family}.decisions')

    rp=bot.get('reference',{})
    cap=amount(rp.get('event_cost_cap'));loss=amount(rp.get('net_loss_cap'))
    if cap is not None and loss is not None:add(f'Reported reference limits: {cap}/event and {loss} net-loss cap.','reference_policy / reference.policy')
    books=bot.get('books',{})
    for key,v in books.items():
        halted=v.get('halt') is True or isinstance(v.get('halt'),str) and bool(v['halt']) or v.get('sticky_halt') is True or v.get('halted') is True
        if halted:add(f'{str(key)[:35]}: the paper bank reports a halt.',f'books.{key}.halted' if ident in ('perps','coverage') else 'bank.halt / arms[].bank.halt','warning')
        if v.get('loss_warning') is True:add(f'{str(key)[:35]}: the paper bank reports a loss warning.','bank.loss_warning / arms[].bank.loss_warning','warning')
        for metric,description in [('open_positions','reported open positions'),('matched_final_events','matched final events (study cohort)'),('completed_events','completed paper events'),('completed_event_clusters','completed paper event clusters')]:
            number=count(v.get(metric))
            if number is not None:
                add(f'{str(key)[:35]}: {number:,} {description}.',f'books/arms.{key}.{metric}');break
    phase=bot.get('phase')
    if state=='fresh':
        labels={'running':'running','observing':'observing','collecting_tape':'collecting tape','settling':'settling','forecasting':'forecasting','scanning':'scanning','calculating':'calculating'}
        add(f'The latest status export reports {labels[phase]}. File freshness does not prove worker liveness.' if phase in labels else 'Status export is fresh. Current phase details are in the lab report.','phase / heartbeat')
    if source.get('money_authority') is False:add('This export reports no money authority. Observations are not trades.','money_authority')
    cycles=count(bot.get('cycles'))
    if cycles is not None:add(f'Latest status export: cycle {cycles:,}.','cycles')
    # Blockers stay ahead of progress. Preserve order among facts of equal priority.
    return sorted(rows,key=lambda r:0 if r['tone']=='warning' else 1 if r['tone']=='waiting' else 2)[:8] or [dict(text='No project progress counters in this export.',evidence='status.json',tone='progress',stamp=stamp(bot.get('heartbeat')),export='status')]
