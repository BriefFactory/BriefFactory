"""Synthetic event trace only; no child monitoring or message delivery."""
from datetime import UTC, datetime, timedelta
import json
from types import SimpleNamespace
from policy import AlertStateEnum, DailyStatusEnum, highest_due_state

clock = datetime(2026, 1, 1, tzinfo=UTC)
log = SimpleNamespace(trigger_time=clock, status=DailyStatusEnum.pending, alert_state=AlertStateEnum.idle)
trace = []
for minutes in [0, 1, 3, 6, 10]:
    state = highest_due_state(log, clock + timedelta(minutes=minutes))
    if state:
        log.alert_state = state
    trace.append({'minutes':minutes, 'newState':state.value if state else None})
print(json.dumps({'synthetic':True,'trace':trace,'monitoredChildren':0,'messagesSent':0},indent=2))
