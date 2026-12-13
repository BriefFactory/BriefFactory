from __future__ import annotations

import enum

from datetime import UTC, datetime, timedelta

class DailyStatusEnum(str, enum.Enum):
    pending = 'pending'
    checked_in = 'checked_in'
    excused = 'excused'

class AlertStateEnum(str, enum.Enum):
    idle = 'idle'
    tier_1 = 'tier_1'
    tier_2 = 'tier_2'
    tier_3 = 'tier_3'
    tier_4 = 'tier_4'
    resolved = 'resolved'

TIER_THRESHOLDS_MINUTES = {AlertStateEnum.tier_1: 0, AlertStateEnum.tier_2: 3, AlertStateEnum.tier_3: 6, AlertStateEnum.tier_4: 10}

TIER_RANK = {AlertStateEnum.idle: 0, AlertStateEnum.tier_1: 1, AlertStateEnum.tier_2: 2, AlertStateEnum.tier_3: 3, AlertStateEnum.tier_4: 4, AlertStateEnum.resolved: 5}

def _coerce_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)

def highest_due_state(log, now: datetime) -> AlertStateEnum | None:
    now = _coerce_utc(now)
    if log.alert_state == AlertStateEnum.resolved or log.status != DailyStatusEnum.pending:
        return None
    trigger_time = _coerce_utc(log.trigger_time)
    due_state = None
    for state, minute_offset in TIER_THRESHOLDS_MINUTES.items():
        if now >= trigger_time + timedelta(minutes=minute_offset):
            due_state = state
    if due_state and TIER_RANK[due_state] > TIER_RANK[log.alert_state]:
        return due_state
    return None

def target_phone(log, target_state: AlertStateEnum) -> str | None:
    child = log.child
    if target_state in {AlertStateEnum.tier_1, AlertStateEnum.tier_2}:
        return child.guardian.phone_number
    if target_state == AlertStateEnum.tier_3:
        secondary = next((c for c in child.escalation_contacts if c.tier_level == 2 and getattr(c, 'liability_acknowledged', False) is True), None)
        return secondary.phone_number if secondary else None
    if target_state == AlertStateEnum.tier_4 and child.facility:
        return child.facility.contact_phone
    return None
