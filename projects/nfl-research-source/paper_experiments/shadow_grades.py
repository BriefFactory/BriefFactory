"""Separate Linux future-lineage grade payload; no order, book or forecasting APIs."""
from datetime import datetime
import math
import re

MODEL='6fedb80d8eac405f0425a660d25727898e0fd46bae0f84a47a7c589dcb441389'
LINEAGE='37ecd4efcf4b6cbcb51fed1de1007240477d1030c6d232c7de2fef09b750fd08'
HEX=re.compile('[0-9a-f]{64}')


def validate(value,require_receipt=True):
    fixed=dict(kind='LINUX_FUTURE_SHADOW_GRADES_V1',model_identity=MODEL,lineage_id=LINEAGE,
        profit_status='UNPROVEN',live_orders_armed=False,promotion_eligible=False,promoted=False,source_requests=0,model_refit=False)
    if not isinstance(value,dict) or any(type(value.get(k)) is not type(v) or value[k]!=v for k,v in fixed.items()):raise ValueError('Linux grade identity/authority drift')
    if value['status'] not in {'PENDING_GENUINE_FUTURE_OUTCOMES','ACCEPTED_CURRENT_OUTCOME_GRADES'}:raise ValueError('Unknown Linux grade status')
    for key in ('row_count','settled_rows','pending_rows'):
        if type(value.get(key)) is not int or value[key]<0:raise ValueError('Actual grade counts required')
    if value['row_count']<=0 or value['settled_rows']+value['pending_rows']!=value['row_count']:raise ValueError('Grade count accounting drift')
    for key in ('forecast_set_sha256','context_manifest_sha256'):
        if not isinstance(value.get(key),str) or not HEX.fullmatch(value[key]):raise ValueError('Grade input manifest pin missing')
    stamp=datetime.fromisoformat(value['graded_at_utc'].replace('Z','+00:00'))
    if stamp.tzinfo is None:raise ValueError('Aware grade publication clock required')
    context=datetime.fromisoformat(value['context_created_at_utc'].replace('Z','+00:00'))
    if context.tzinfo is None or context>stamp:raise ValueError('Qualified context clock missing/future to grade')
    if value['status']=='PENDING_GENUINE_FUTURE_OUTCOMES':
        if value['scores'] or value['settled_rows'] or value.get('grade_manifest_sha256') is not None:raise ValueError('Pending cannot contain invented grades')
    else:
        if value['settled_rows']<=0 or not HEX.fullmatch(str(value.get('grade_manifest_sha256'))):raise ValueError('Actual accepted grade manifest required')
        if require_receipt and not HEX.fullmatch(str(value.get('acceptance_receipt_sha256'))):raise ValueError('Actual grade acceptance receipt required')
    if not isinstance(value['scores'],list):raise ValueError('Original score list required')
    for score in value['scores']:
        if score.get('model_identity')!=MODEL or score.get('fold')!='prospective' or score.get('population') not in {'all_observed_roster','established_usage'}:
            raise ValueError('Original prospective score identity drift')
        if type(score.get('n')) is not int or not 0<score['n']<=value['settled_rows'] or type(score.get('games')) is not int or not 0<score['games']<=score['n']:
            raise ValueError('Score sample counts drift')
        for key in ('mae','bias','coverage80'):
            if not isinstance(score.get(key),(float,int)) or not math.isfinite(score[key]):raise ValueError('Nonfinite score')
        if not 0<=score['coverage80']<=1 or score['mae']<0:raise ValueError('Invalid score range')
    return value


def notice(value):
    validate(value)
    if value['status']=='PENDING_GENUINE_FUTURE_OUTCOMES':
        return 'Linux future-lineage grades: pending genuine final outcomes and confirmed participation. No grading run; profitability unproven.'
    return (f"Linux future-lineage grades: {value['settled_rows']:,} settled rows; {value['pending_rows']:,} pending. "
            f"Last accepted grade {value['graded_at_utc']}. Original accepted pregame forecast clocks determine eligibility. Profitability unproven.")
