"""Run the observer against disposable synthetic exports."""
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "bot_command_center"))
import telemetry


def main():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    spec = ("example", "Synthetic example", "Example", "example", "#ffffff")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        directory = root / "example"
        directory.mkdir()
        source = directory / "status.json"
        source.write_text(json.dumps({
            "heartbeat": now.isoformat(), "phase": "running", "live_enabled": False,
            "books": {"candidate": {"cash": "95", "net": "-5"},
                      "control": {"cash": "102", "net": "2"}},
        }), encoding="utf-8")
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        with patch.object(telemetry, "RUNS", root):
            observed = telemetry.read_bot(spec, now)
            missing = telemetry.read_bot((*spec[:3], "missing", spec[4]), now)
        assert observed["state"] == "fresh"
        assert observed["books"] == {
            "candidate": {"cash": "95", "net": "-5"},
            "control": {"cash": "102", "net": "2"},
        }
        assert missing["state"] == "unavailable"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
        assert sorted(path.name for path in directory.iterdir()) == ["status.json"]
        print(json.dumps({"synthetic_only": True, "state": observed["state"],
                          "books": observed["books"], "missing": missing["state"],
                          "source_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
