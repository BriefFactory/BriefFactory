"""Synthetic parser and portability cases; no operational exports or network."""
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfoNotFoundError

import project_updates
import telemetry


class ExportBoundaries(unittest.TestCase):
    def test_read_is_bounded_even_without_a_stat(self):
        class Export:
            def open(self, mode):
                self.mode = mode
                self.stream = io.BytesIO(b'{"unexpected": 12345}')
                self.stream.read = unittest.mock.Mock(wraps=self.stream.read)
                return self.stream

        export = Export()
        with patch.object(telemetry, 'MAX_EXPORT_BYTES', 8):
            with self.assertRaises(ValueError):
                telemetry.read_export(export)
        self.assertEqual(export.mode, 'rb')
        export.stream.read.assert_called_once_with(9)

    def test_nonfinite_numbers_and_nonobjects_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'status.json'
            for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}', '[]'):
                with self.subTest(raw=raw):
                    path.write_text(raw, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        telemetry.read_export(path)

    def test_invalid_collections_do_not_crash_the_observer(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'fixture').mkdir()
            for selections in (None, {}, 'bad'):
                payload = dict(heartbeat=now.isoformat(), live_enabled=False,
                               latest_selections=selections, bank={'positions': {}})
                (root / 'fixture' / 'status.json').write_text(json.dumps(payload), encoding='utf-8')
                with patch.object(telemetry, 'RUNS', root):
                    result = telemetry.read_bot(('cross', 'Fixture', 'Room', 'fixture', '#fff'), now)
                self.assertEqual(result['positions'], [])
                self.assertEqual(result['state'], 'fresh')

    def test_deep_json_is_an_unavailable_export(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'fixture').mkdir()
            raw = '{"x":' + '[' * 2000 + '0' + ']' * 2000 + '}'
            (root / 'fixture' / 'status.json').write_text(raw, encoding='utf-8')
            with patch.object(telemetry, 'RUNS', root):
                result = telemetry.read_bot(('main', 'Fixture', 'Room', 'fixture', '#fff'),
                                            datetime(2026, 1, 1, tzinfo=timezone.utc))
            self.assertEqual(result['state'], 'unavailable')

    def test_missing_timezone_database_has_an_explicit_utc_label(self):
        with patch.object(project_updates, 'ZoneInfo', side_effect=ZoneInfoNotFoundError):
            self.assertEqual(project_updates.stamp('2026-01-01T12:00:00Z'), '12:00:00 UTC')

    def test_explicit_depth_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'status.json'
            for nesting, accepted in ((telemetry.MAX_EXPORT_DEPTH - 1, True),
                                      (telemetry.MAX_EXPORT_DEPTH, False)):
                path.write_bytes(b'{"x":' + b'[' * nesting + b'0' + b']' * nesting + b'}')
                with self.subTest(nesting=nesting):
                    if accepted:
                        self.assertIn('x', telemetry.read_export(path))
                    else:
                        with self.assertRaises(ValueError):
                            telemetry.read_export(path)

    def test_quoted_delimiters_and_escapes_do_not_hide_real_depth(self):
        text = '[{}]"\\' * 200
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'status.json'
            path.write_text(json.dumps({'text': text}), encoding='utf-8')
            self.assertEqual(telemetry.read_export(path), {'text': text})
            prefix = b'{"text":' + json.dumps(text).encode('utf-8') + b',"x":'
            nesting = telemetry.MAX_EXPORT_DEPTH
            path.write_bytes(prefix + b'[' * nesting + b'0' + b']' * nesting + b'}')
            with self.assertRaises(ValueError):
                telemetry.read_export(path)


if __name__ == '__main__':
    unittest.main()
