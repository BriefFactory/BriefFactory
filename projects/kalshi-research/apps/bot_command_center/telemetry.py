"""Independent native visual observer. Never imports or controls bots."""

import json
import math
import os
import threading
import time
from datetime import datetime, timezone

from pathlib import Path
from project_updates import build_updates
from perp_exports import normalize_perp, normalize_evaluation, age_at


ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("KALSHI_EXPORTS_ROOT", str(ROOT / "sample-exports")))
FLEET = [
    ("main", "Main", "Command bridge", "main_20261004", "#69e6fd"),
    ("cheap", "Cheap entry", "Crypto bay", "crypto_cheap_entry_20261009", "#ffd26e"),
    ("challengers", "Challengers", "Signal lab", "crypto_challengers_20261009", "#c69bff"),
    ("us500", "US500", "Index deck", "us500_20261008", "#7df1bd"),
    ("extended", "US500 extended", "Long horizon", "us500_extended_20261008", "#ff9bc8"),
    ("pairs", "Conditional pairs", "Pair reactor", "conditional_pairs_20261010", "#ffad75"),
    ("research", "Edge research", "Observatory", "edge_research_20261008", "#9aabff"),
    ("timing", "Timing + execution", "Chronolab", "research_checks_20261010", "#76dcf4"),
    ("cross", "Cross-strike v2.1", "Strike forge", "cross_strike_feasibility_v2_1_20261010", "#ffbb80"),
    ("calibrators", "Calibration comparisons", "Comparison vault", "main_20261004_comparisons", "#bc9aff"),
    ("flow", "Order-flow studies", "Tape room", "main_20261004_flow", "#79e3b9"),
    ("exits", "Exit + sizing", "Risk workshop", "main_20261004_exit_sizing", "#ffa0c7"),
    ("learning", "Learning observer", "Calibration library", "main_20261004_learning", "#99baff"),
    ("supervisor", "Fleet supervisor", "Watchtower", "audit_supervision_20261010", "#f5d27e"),
    ("perps", "Multi-perp original", "Orbit exchange", "perp_comparisons_20261010", "#74dcfa"),
    ("coverage", "Perp coverage test", "Coverage garden", "perp_coverage_20261011", "#b1efa0"),
]
DECKS=('Paper fleet','Research + oversight','Perp comparisons')
KINDS = {'research':'observer','timing':'diagnostic','cross':'observer','flow':'diagnostic','exits':'diagnostic','learning':'diagnostic','supervisor':'supervisor'}
PURPOSES = {
    'main':'Main directional reference; current bounded policy and lifetime results are separate.',
    'cheap':'Cheap-entry hold / 95c / 99c comparisons with retained opening and exit witnesses.',
    'challengers':'Independent flow-anchor and momentum alternatives with random-side controls.',
    'us500':'US500 regular-session books; funding and liquidation estimates remain distinct.',
    'extended':'US500 late / overnight comparison windows with separate independent books.',
    'pairs':'Final-minute conditional forecasts and complementary pairs, including first-leg controls.',
    'research':'Source-backed loss diagnosis, flow and volatility research. No money authority.',
    'timing':'30s / 20s / 10s forecasts, delayed execution probes and pairing diagnostics. Unfunded.',
    'cross':'Current v2.1 nearby-strike feasibility scanner. No bank, paper entries or trades; old runs stay separate.',
    'calibrators':'Four independent calibration comparison books; no automatic promotion.',
    'flow':'60s / 300s confirmation and veto studies. Filtered cohorts, no extra bankroll.',
    'exits':'Seven exit and sizing comparison cohorts. Shadow results, not portfolio balances.',
    'learning':'Frozen prospective candidates and held-out evaluations. No automatic adoption or money authority.',
    'supervisor':'Read-only view of the supervisor export: identity, stalls, closure waits and intentional stops.',
    'perps':'Original BTC / ETH / gold / SOL paper rules. Five independent alternative banks; never add them as a portfolio.',
    'coverage':'Separate seven-day sparse-coverage and cost-veto experiment. Five independent alternative banks; no promotion implied.',
}
METRIC_KEYS = set(('cash total_cash free_cash open_basis realized realized_net_pnl current_round_realized completed_net net fees funding current_round round open_positions completed_events completed_event_clusters trades decisions equity net_pnl net_after_funding realized_net filtered_net matched_main_net difference matched_delta matched_final_net matched_hold_net entry_fees exit_fees matched_final_events completed_debit return_per_dollar_debit filled_events no_fill_attempts forecast_scored_events model_brier market_brier constant_half_brier eligible_signals train_events test_events test_days review_ready evidence_hold active_policy evaluation_ends_at evaluation_frozen_days after_cost_net completed_filled_events debit observations observed_no_fills missing_probes expired_probes pending_filled_events qualified_selections forecasts binary_labels priced_events paired_market_brier paired_model_brier unpriced_binary_events common_three_slot_events common_three_slot_priced_events pending_labels pending_events kept skipped unknown_excluded event_clusters open_lots open_quantity funding_pnl unrealized collateral free closed notional max_drawdown slot delay_seconds depth_fraction').split())
METRIC_KEYS.update(('reserved_cash halt sticky_halt loss_warning total_simulated_funding additional_simulated_funding').split())
METRIC_KEYS.update(('halted entry_notional wins losses').split())
DIAGNOSTIC_KEYS = METRIC_KEYS | set(('status classification continuation event_cost_cap net_loss_cap max_clusters ends_at started_at no_replenishment pending_observations funding_is_not_profit economic_progress_stalled identity_matches intentional_stop exchange_closed loop_cycles heartbeat_age_seconds checked_at live_enabled money_authority auto_promotion auto_adoption orders_sent reconnects opening_receipts count last_received observations observation_count labelled_event_count pending_event_count prediction_events decision_events attempted_events matched_completed_events aligned_matched_events post_repair_matched_events matched_dates opening_floor_disagreements engineering_repair_active review_sample_reached funding_unresolved missed_targets pending_targets basket family_hold strike_selection selected probed excluded complete_three_slot_binary_clusters complete_three_slot_priced_clusters recorded_misses completed_events maximum_source_read_seconds maximum_source_read_seconds_last preflight entry events matched_quantity unmatched_quantity pair_net control_net unmatched_net matched_net source_snapshot_seconds verification_seconds capture_complete complete_captures incomplete_or_invalid_captures missed_source_entries available promotion_authority as_of created_at').split())
DIAGNOSTIC_KEYS.update(('version id event_cost_cap entry_cap entry_budget aggregate_cap max_contracts max_quantity quote_age_seconds quote_max_age_seconds max_spread spread_max entry_price_min entry_price_max minimum_net_ev_per_debit depth_haircut max_probe_strikes max_strikes max_events_per_family max_discovery_rows max_quote_span_seconds duration_days paper_entries_authorized updated_at hypothesis comparison review cash_net_including_received_funding closed_entry_notional closed_exit_count closed_net_before_funding closed_return_per_dollar_entry_notional mark_to_executable_equity_net official_funding_all_recorded_holdings pending_targets missed_targets current_state pending entry_eligible status_stale evidence_hold reason').split())
DIAGNOSTIC_KEYS.update(('observed_clusters event_count row_count paired_event_count missing_baselines missing_baseline_events candidate base constant_0_5 market').split())
DIAGNOSTIC_KEYS.update(('scored pending no_trade matched_outcomes direction_correct diagnostic_is_not_executed_pnl').split())
DIAGNOSTIC_KEYS.update(('complete_events excluded_events minimum_complete_events minimum_test_days ready promotion_authorized delta_brier delta_logloss brier logloss rows whole_bank_is_separate pending_or_missing_is_not_loss verification_scope archive_receipts referenced_receipts verified_raw_hashes verification_cache_hits').split())

def scalar(v):
    return v if isinstance(v, (str, int, float, bool)) or v is None else None

def metrics(v):
    if not isinstance(v, dict):
        return {}
    return {k: scalar(v[k]) for k in v if k in METRIC_KEYS}

def diagnostic_rows(value, prefix='', depth=0):
    """Bounded scalar facts under caller-selected containers; never arbitrary text."""
    rows=[]
    if depth>4 or not isinstance(value,dict):return rows
    for key,v in list(value.items())[:150]:
        name=f'{prefix} / {key}' if prefix else str(key)
        if key in DIAGNOSTIC_KEYS and isinstance(v,(str,int,float,bool)):
            rows.append((name,str(v)[:220]))
        elif isinstance(v,dict) and key not in ('feed','credentials','secrets','config','receipt','raw','evidence'):
            rows.extend(diagnostic_rows(v,name,depth+1))
        if len(rows)>=100:break
    return rows[:100]

MAX_EXPORT_BYTES = 64 * 1024 * 1024
MAX_EXPORT_DEPTH = 64


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def _reject_constant(_text):
    raise ValueError("nonfinite JSON constant")


def _check_json_depth(raw):
    # Ignore delimiters inside strings; the decoder still validates JSON grammar.
    depth = 0
    quoted = False
    escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            depth += 1
            if depth > MAX_EXPORT_DEPTH:
                raise ValueError("export nesting exceeds depth limit")
        elif byte in (93, 125):
            depth -= 1


def read_export(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_EXPORT_BYTES + 1)
    if len(raw) > MAX_EXPORT_BYTES:
        raise ValueError("oversized export")
    _check_json_depth(raw)
    try:
        value = json.loads(raw.decode("utf-8"), parse_float=_finite_float,
                           parse_constant=_reject_constant)
    except RecursionError:
        raise ValueError("export nesting exceeds JSON parser limit") from None
    if not isinstance(value, dict):
        raise ValueError("export must be an object")
    return value

def events(s):
    rows = []
    for key in ("decisions", "recent_decisions", "recent_closed", "recent_trades", "recent_attempts", "recent_entries", "recent_witnesses", "recent_pairs", "latest_selections", "latest_holds"):
        values = s.get(key)
        if isinstance(values, dict):
            values = [dict(row, arm=arm) for arm, items in values.items() if isinstance(items, list) for row in items[-8:] if isinstance(row, dict)]
        if not isinstance(values, list):
            continue
        for v in values[-18:]:
            if not isinstance(v, dict):
                continue
            result = v.get("result") if isinstance(v.get("result"), dict) else {}
            rows.append({"at": scalar(v.get("at") or v.get("time") or v.get("exit_time") or v.get('closed_at') or v.get('anchor_end')), "kind": scalar(v.get("kind") or v.get("method") or v.get("reason") or key.replace('recent_','').replace('latest_','')), "ticker": scalar(v.get("ticker") or v.get("event")), "arm": scalar(v.get("arm") or v.get('strategy')), "net": scalar(v.get("net", v.get("net_before_funding", result.get("realized_change"))))})
    return sorted(rows, key=lambda x: str(x["at"] or ""), reverse=True)[:20]

def read_bot(spec, now):
    ident, name, room, directory, color = spec
    path = RUNS / directory / "status.json"
    kind=KINDS.get(ident,'paper')
    bot = dict(id=ident, name=name, room=room, color=color, source=f"paper_runs/{directory}/status.json", state="unavailable", phase="No status", age=None, heartbeat=None, cycles=None, books={}, events=[], positions=[], paper=None, error=False, kind=kind, purpose=PURPOSES.get(ident,''), diagnostics=[], reference={}, view_kind='paper' if kind=='paper' else 'diagnostic',report_age=None)
    try:
        # Read only a status export; no SQLite, credentials, runtime import, or API.
        s=read_export(path)
    except (OSError, ValueError, UnicodeError):
        bot['updates']=build_updates(bot,{})
        return bot
    health = s.get("health") if isinstance(s.get("health"), dict) else {}
    hb = s.get("heartbeat") or health.get("last_heartbeat")
    age = None
    try:
        dt = datetime.fromisoformat(hb.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            age = (now - dt).total_seconds()
    except (AttributeError, TypeError, ValueError):
        pass
    waiting = s.get("waiting")
    wait_reason = waiting.get("reason") if isinstance(waiting, dict) else waiting
    phase = s.get("phase") or health.get("status") or ("paused" if s.get("paused") else "stopping" if s.get("stopping") else "running")
    error = bool(s.get("error")) or phase in ("failed", "error")
    state = "error" if error else "unknown" if age is None or age < -5 else "stale" if age > 120 else "stopped" if s.get('paused') is True or s.get('stopping') is True or phase in ("stopped", "stopping", "paused", "finished", "complete") else "waiting" if wait_reason else "fresh"
    policy=s.get('policy') if isinstance(s.get('policy'),dict) else {}
    books = {}
    if isinstance(s.get("bank"), dict):
        books["main"] = metrics(s["bank"])
    for key in ("books", "arms"):
        if isinstance(s.get(key), dict):
            books.update({str(k): metrics(v.get('bank',v) if isinstance(v.get('bank',v),dict) else {}) for k, v in s[key].items() if isinstance(v, dict)})
    diagnostics=[]
    diagnostics+=diagnostic_rows(policy,'Exported strategy policy')
    top_keys=('research_state','pending_labels','pending_event_count','labelled_event_count','observation_count','prediction_events','attempted_events','filled_events','no_fill_attempts','matched_completed_events','aligned_matched_events','post_repair_matched_events','matched_dates','opening_floor_disagreements','engineering_repair_active','funding_unresolved','pending_targets','missed_targets','complete_captures','incomplete_or_invalid_captures','missed_source_entries','source_snapshot_seconds','verification_seconds','money_authority','auto_promotion','auto_adoption','verification_scope','archive_receipts','referenced_receipts','verified_raw_hashes','verification_cache_hits')
    for k in top_keys:
        if k in s and scalar(s[k]) is not None:diagnostics.append((k,str(s[k])[:220]))
    reference=s.get('reference') if isinstance(s.get('reference'),dict) else {}
    rp=s.get('reference_policy') if isinstance(s.get('reference_policy'),dict) else reference.get('policy')
    normalized_reference={}
    if isinstance(rp,dict):
        normalized_reference={k:scalar(rp.get(k)) for k in ('event_cost_cap','net_loss_cap','max_clusters','started_at','ends_at','no_replenishment','id','version') if k in rp}
        if isinstance(s.get('research_state'),str):normalized_reference['classification']=s['research_state'][:180]
        if isinstance(rp.get('clusters'),list):normalized_reference['observed_clusters']=len(rp['clusters'])
        for k in ('classification','continuation','pending_observations','funding_is_not_profit'):
            if k in reference:normalized_reference[k]=scalar(reference[k])
        reserved=reference.get('reserved_by_arm')
        if isinstance(reserved,dict):
            normalized_reference['reserved_by_arm']={k:scalar(reserved[k]) for k in books if k in reserved}
        diagnostics+=diagnostic_rows(normalized_reference,'Bounded reference')
    for key in ('main_reference','counts','settlement_progress','processing_spans','window_evaluation'):
        diagnostics+=diagnostic_rows(s.get(key),key.replace('_',' '))
    if ident=='main':
        diagnostics+=diagnostic_rows(s.get('experiments'),'Main family status')
        bank=s.get('bank') if isinstance(s.get('bank'),dict) else {}
        diagnostics+=diagnostic_rows(bank.get('by_experiment'),'Main family accounting')
    if ident in ('us500','extended'):
        diagnostics+=diagnostic_rows(s.get('evaluations'),'Quoted direction diagnostics; not executed P&L')
    feed=s.get('feed')
    if isinstance(feed,dict):
        diagnostics+=diagnostic_rows({k:feed[k] for k in ('status','orders_sent','reconnects','opening_receipts','ticks') if k in feed},'Official index feed')
    if isinstance(s.get('current_holds'),dict):
        diagnostics += [(f'Current hold / {k}',str(v)[:180]) for k,v in list(s['current_holds'].items())[:12] if isinstance(v,(str,int,float,bool))]
    if ident=='timing':
        report=s.get('report') if isinstance(s.get('report'),dict) else {}
        for group in ('slots','scenarios'):
            if isinstance(report.get(group),dict):
                books.update({f'{group} / {k}':metrics(v) for k,v in report[group].items() if isinstance(v,dict)})
        diagnostics+=diagnostic_rows({k:v for k,v in report.items() if k not in ('slots','scenarios')},'Timing report')
        diagnostics+=diagnostic_rows(s.get('pairing'),'Pairing review')
        diagnostics+=diagnostic_rows({'updated_at':s.get('pairing_updated_at'),'status':'error; last verified review retained' if s.get('pairing_error') else 'exported review'},'Pairing review freshness')
    if ident=='learning' and isinstance(s.get('comparisons'),list):
        bot['result_as_of']=scalar(s.get('as_of'))
        bot['result_age']=age_at(s.get('as_of'),now)
        for i,v in enumerate(s['comparisons'][:150]):
            if isinstance(v,dict):
                key=f"{i+1:02} / {str(v.get('model_id','candidate'))[:65]} / {str(v.get('family',''))[:25]}"
                books[key]=metrics(v)
                books[key]['details']=diagnostic_rows(v.get('metrics'),'Held-out candidate evaluation')+diagnostic_rows(v.get('after_cost_selection'),'Same-fill filtered study')
        diagnostics.append(('Frozen candidate views',str(len(s['comparisons']))))
    if ident=='calibrators' and isinstance(s.get('report'),dict):
        report=s['report']
        for key in ('paired_cohort','readiness','cohort_seal'):
            diagnostics+=diagnostic_rows(report.get(key),'Matched calibration / '+key)
        for key,v in books.items():
            pairs=report.get('pairwise_vs_reference',{})
            if isinstance(pairs,dict):v['details']=diagnostic_rows(pairs.get(key),'Matched scores, not bank P&L')
    perp_positions=None
    if ident in ('perps','coverage'):
        bot['fee_age']=age_at(s.get('fee_valid_until'),now)
        bot['assets'],perp_positions,perp_diagnostics=normalize_perp(s,books)
        diagnostics+=perp_diagnostics
        for key in ('policy','fee_valid_until','missing_horizon','decisions'):
            if scalar(s.get(key)) is not None:diagnostics.append((key,str(s[key])[:180]))
        report_path=RUNS/'investigations'/'perp_matched_evaluation_20261011'/'EVALUATION.json'
        bot['retained_reports']=[]
        try:bot['retained_reports'].append(normalize_evaluation(read_export(report_path),now,'paper_runs/investigations/perp_matched_evaluation_20261011/EVALUATION.json'))
        except (OSError,ValueError,TypeError,UnicodeError):diagnostics.append(('Matched perp evaluation','Unavailable; no result invented'))
    if ident=='supervisor' and isinstance(s.get('lanes'),list):
        for i,v in enumerate(s['lanes'][:50]):
            if isinstance(v,dict):
                key=Path(str(v.get('run',f'lane {i+1}'))).name
                books[key]={'details':diagnostic_rows(v)}
        diagnostics.append(('Supervised lanes',str(len(s['lanes']))))
    if ident=='cross':
        diagnostics+=diagnostic_rows(policy,'Scanner policy')
        selections = s.get('latest_selections')
        for v in selections[:8] if isinstance(selections, list) else []:
            if isinstance(v,dict):diagnostics+=diagnostic_rows(v,f"Strike coverage / {str(v.get('family',''))[:25]}")
    if ident=='research':
        # This explicitly whitelisted report is a separate, timestamped export.
        try:
            report=read_export(RUNS/directory/'REPORT.json')
            diagnostics+=diagnostic_rows(report,'Research report')
            stamp=datetime.fromisoformat(str(report.get('created_at','')).replace('Z','+00:00'))
            bot['report_age']=(now-stamp).total_seconds() if stamp.tzinfo else None
            bot['report_created_at']=report.get('created_at') if stamp.tzinfo else None
        except (OSError,ValueError,TypeError,UnicodeError):diagnostics.append(('Research report','Unavailable; no values invented'))
    pos = s.get("positions")
    if not isinstance(pos, list):
        bank_positions = s.get("bank", {}).get("positions") if isinstance(s.get("bank"), dict) else None
        pos = bank_positions if isinstance(bank_positions, list) else []
    if not pos:
        for arm,value in s.get('arms',{}).items() if isinstance(s.get('arms'),dict) else []:
            if isinstance(value,dict) and isinstance(value.get('positions'),list):pos.extend(dict(v,arm=arm) for v in value['positions'][:20] if isinstance(v,dict))
        for arm,value in s.get('books',{}).items() if isinstance(s.get('books'),dict) else []:
            if isinstance(value,dict) and isinstance(value.get('position'),dict):pos.append(dict(value['position'],arm=arm))
    positions = [{k: scalar(v.get(k,v.get('qty') if k=='quantity' else v.get('entry_basis') if k=='basis' else None)) for k in ("ticker", "side", "quantity", "basis", "arm")} for v in pos[:20] if isinstance(v, dict)]
    if perp_positions is not None:positions=perp_positions[:20]
    bot.update(state=state, phase=str(wait_reason or phase)[:100], age=round(age, 1) if age is not None else None, heartbeat=scalar(hb), cycles=scalar(s.get("cycles")), books=books, events=events(s), positions=positions, paper=(s.get("live_enabled",policy.get('live_enabled')) is False), error=error, diagnostics=diagnostics[:160], reference=normalized_reference)
    bot['updates']=build_updates(bot,s)
    return bot

_cache = None
_cache_at = 0
_lock = threading.Lock()

def snapshot():
    global _cache, _cache_at
    with _lock:
        if _cache is None or time.monotonic() - _cache_at >= 5:
            now = datetime.now(timezone.utc)
            _cache = {"observed_at": now.isoformat(), "bots": [read_bot(s, now) for s in FLEET]}
            _cache_at = time.monotonic()
        return _cache
