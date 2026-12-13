"""Finite synthetic checks; no service, provider, database or real contact."""
import base64
from datetime import UTC, datetime, timedelta
import re
from types import SimpleNamespace as NS

from auth_utils import hash_password, verify_password
from policy import AlertStateEnum as A, DailyStatusEnum as D, highest_due_state, target_phone
from report import build_simple_pdf


def check():
    password_hash = hash_password('synthetic-password')
    assert verify_password('synthetic-password', password_hash)
    assert not verify_password('wrong', password_hash)
    for invalid in [None, '', 'x', 'pbkdf2_sha256$!$!', 'pbkdf2_sha256$YQ==$Yg==',
                    'pbkdf2_sha256$' + base64.b64encode(b'x' * 16).decode() + '$%%%%']:
        assert verify_password('synthetic-password', invalid) is False
    now = datetime(2026, 1, 1, tzinfo=UTC)
    contact = NS(tier_level=2, phone_number='synthetic-secondary', liability_acknowledged=False)
    child = NS(guardian=NS(phone_number='synthetic-guardian'), facility=NS(contact_phone='synthetic-facility'), escalation_contacts=[contact])
    log = NS(alert_state=A.idle, status=D.pending, trigger_time=now, child=child)
    for minutes, expected in [(-1,None),(0,A.tier_1),(2,A.tier_1),(3,A.tier_2),(6,A.tier_3),(10,A.tier_4)]:
        assert highest_due_state(log, now + timedelta(minutes=minutes)) == expected
    assert highest_due_state(log, now.replace(tzinfo=None)) == A.tier_1
    assert target_phone(log, A.tier_3) is None
    contact.liability_acknowledged = True
    assert target_phone(log, A.tier_3) == 'synthetic-secondary'
    del contact.liability_acknowledged
    assert target_phone(log, A.tier_3) is None
    log.alert_state = A.tier_2
    assert highest_due_state(log, now + timedelta(minutes=3)) is None
    log.alert_state = A.resolved
    assert highest_due_state(log, now + timedelta(days=1)) is None
    log.alert_state = A.idle
    log.status = D.checked_in
    assert highest_due_state(log, now + timedelta(days=1)) is None
    pdf = build_simple_pdf('Synthetic report', ['First line', 'Second (escaped) line'])
    stream = pdf.split(b'stream\n',1)[1].split(b'\nendstream',1)[0].decode('latin-1')
    # Interpret PDF positioning operators, including relative Td, independently of the writer.
    x = y = 0
    positions = []
    for line in stream.splitlines():
        match = re.match(r'1 0 0 1 (-?\d+) (-?\d+) Tm', line)
        relative = re.match(r'(-?\d+) (-?\d+) Td', line)
        if match: x, y = map(int, match.groups())
        elif relative:
            dx, dy = map(int, relative.groups()); x += dx; y += dy
        if ' Tj' in line: positions.append((x,y))
    assert len(positions) == 4 and len({y for _,y in positions}) == 4
    assert all(0 < x < 612 and 60 <= y < 792 for x,y in positions)
    assert b'Second \\(escaped\\) line' in pdf
    xref = int(pdf.split(b'startxref\n')[1].splitlines()[0])
    assert pdf[xref:].startswith(b'xref\n')
    try: build_simple_pdf('Too long', ['synthetic'] * 43)
    except ValueError: pass
    else: raise AssertionError('Silent report truncation')
    print('PASS password format, escalation timing/terminal/consent and visible bounded PDF checks')


if __name__ == '__main__':
    check()
