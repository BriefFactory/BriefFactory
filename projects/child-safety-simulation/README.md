# Child-safety escalation simulation

A dependency-free offline extraction from a private child-safety prototype. It contains the original tier-selection policy, password-format helpers and one-page report writer, with focused repairs. It is a software simulation, not child detection, a monitoring service or emergency response.

## Run

Use Python 3.11 or newer. No package installation, environment file, database, broker, provider account or network is needed:

```sh
python -B check.py
python -B demo.py
```

The synthetic trace advances at 0, 3, 6 and 10 minutes; a repeated scan before the next boundary produces no new state. Resolved, checked-in and excused records do not escalate. A delayed scan chooses the highest currently due tier, reproducing the original policy; it does not prove that earlier messages were sent. Zero children are monitored and zero messages are sent.

Secondary contacts are selected only when their acknowledgement flag is explicitly true. The function returns a supplied destination string; it performs no communication and does not verify that a contact or consent is real. Naive datetimes are explicitly treated as UTC, matching the source convention.

The password helper retains the original PBKDF2 format and parameters. Invalid algorithm/base64/salt/digest data returns false. This compatibility fix is not a complete authentication or security assessment.

The PDF writer now uses absolute text placement so later lines stay on the page. It is a Latin-1, one-page summary with at most 42 body lines. Longer reports are rejected instead of silently truncated; long individual lines show an ellipsis. Complete data exports need a separate full report/CSV path. The check validates text positions and the cross-reference offset, not a full PDF reader/browser rendering.

The original FastAPI app, SQLAlchemy/Celery workers, Twilio/Telegram transports, family data, environment files, host automation and deployment records are outside this public package. Full-service concurrency, webhook/authentication, message delivery, production safety and UI behavior are not certified. The original live-capable source and private runtime were not changed or run. Reusable fixes are recorded separately for optional canonical adoption.

Original project code remains proprietary. Existing third-party interfaces are not bundled or relicensed. Public source visibility grants no new license.
