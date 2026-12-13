"""Linux future-lineage forecast status only; no scores, grades, books or execution APIs."""
from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo

MODEL = '6fedb80d8eac405f0425a660d25727898e0fd46bae0f84a47a7c589dcb441389'
LINEAGE = '37ecd4efcf4b6cbcb51fed1de1007240477d1030c6d232c7de2fef09b750fd08'
HEX = re.compile(r'[0-9a-f]{64}')


def stamp(value):
    result = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    if result.tzinfo is None: raise ValueError('Aware shadow observation clock required')
    return result.astimezone(timezone.utc)


def validate(value):
    expected = dict(kind='LINUX_FUTURE_SHADOW_FORECAST_STATUS_V1', platform='linux', eligibility='FUTURE_ONLY',
        status='ACCEPTED_FORECAST_ROWS_ONLY', model_identity=MODEL, lineage_id=LINEAGE,
        grade_enabled=False, grade_status='PENDING_GENUINE_FUTURE_OUTCOMES', profit_status='UNPROVEN',
        promoted=False, promotion_eligible=False, live_orders_armed=False, source_requests=0, model_refit=False)
    if not isinstance(value, dict) or any(type(value.get(k)) is not type(v) or value[k] != v for k, v in expected.items()):
        raise ValueError('Linux shadow lineage or authority invalid')
    if type(value.get('row_count')) is not int or value['row_count'] <= 0:
        raise ValueError('Actual accepted forecast row count required')
    for key in ('output_manifest_sha256', 'official_forecast_manifest_sha256', 'context_manifest_sha256', 'acceptance_receipt_sha256'):
        if not isinstance(value.get(key), str) or not HEX.fullmatch(value[key]): raise ValueError('Shadow evidence hash missing: ' + key)
    issue, kickoff, complete = [stamp(value[k]) for k in ('minimum_as_of_utc', 'minimum_kickoff_utc', 'completed_at_utc')]
    if not issue <= complete or not issue + timedelta(minutes=15) < kickoff:
        raise ValueError('Accepted future shadow chronology invalid')
    if any(key in value for key in ('scores', 'mae', 'brier', 'pnl', 'profit', 'settled_rows', 'actual')):
        raise ValueError('Ungraded forecast status cannot contain invented scores/outcomes')
    return value


def notice(value, windows_status):
    validate(value)
    eastern = ZoneInfo('America/New_York')
    issued = stamp(value['minimum_as_of_utc']).astimezone(eastern).strftime('%b %d, %Y %I:%M:%S %p %Z')
    kickoff = stamp(value['minimum_kickoff_utc']).astimezone(eastern).strftime('%b %d %I:%M %p %Z')
    result = (f"Linux future lineage: {value['row_count']:,} accepted forecast rows. Issued {issued}; first kickoff {kickoff}. "
              f"Model {MODEL[:12]} · lineage {LINEAGE[:12]}. Grading pending genuine future outcomes; profitability unproven. "
              f"Original Windows research status: {windows_status.replace('_', ' ').lower()}.")
    continuation = value.get('continuation', {})
    if continuation.get('status') in {'FAILED_LAST_COMPLETE_RETAINED', 'INTERRUPTED_PARENT_NOT_RETRIED'}:
        result += ' Latest continuation did not complete; the last accepted forecast status is retained.'
    return result


def details(value):
    validate(value)
    return (f"Linux future-only lineage: {LINEAGE}\nModel: {MODEL}\nIssue UTC: {value['minimum_as_of_utc']}\n"
            f"Forecast manifest: {value['output_manifest_sha256']}\nAccepted rows only; no grade, profit or promotion claim.")
