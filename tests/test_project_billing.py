"""Static billing fixtures only. No Modal credentials or network required."""

import json
import subprocess
from datetime import date, datetime, timezone
from decimal import Decimal
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from infra import spend


REPORT = """[
  {"description":"microvla-train","object_id":"ap-1","cost":"1.25","interval_start":"2026-12-08T00:00:00"},
  {"description":"microvla-train","object_id":"ap-1","cost":0.3,"interval_start":"2026-12-08T01:00:00Z"},
  {"description":"microvla-eval","object_id":"ap-2","cost":"0.45","interval_start":"2026-12-08T01:00:00Z"},
  {"description":"sob-train","object_id":"ap-3","cost":100},
  {"description":"modular-microvla-eval","object_id":"ap-4","cost":200},
  {"description":"advaitic-train","object_id":"ap-5","cost":300},
  {"description":"microvla","object_id":"ap-6","cost":400},
  {"description":"microvla-data","object_id":"vo-7","cost":500}
]"""


class ProjectBillingTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name) / "microvla-rl"
        self.ledger = self.state / "modal-spend-project.json"
        env = patch.dict(os.environ, XDG_STATE_HOME=directory.name,
                         MICROVLA_STAGE1_FAILURE=str(Path(directory.name) / "failure.json"))
        env.start()
        self.addCleanup(env.stop)
        clock = patch.object(spend.time, "time")
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.now.return_value = datetime(2026, 12, 8, 10, 15, tzinfo=timezone.utc).timestamp()
        cli = patch.object(spend, "modal_output")
        self.report = cli.start()
        self.addCleanup(cli.stop)

    def test_only_project_apps_across_hours(self):
        self.report.return_value = REPORT
        self.assertEqual(spend.metered_cost(), Decimal("2"))
        self.assertEqual(self.report.call_count, 1)

    def test_start_and_approved_ceiling(self):
        self.assertEqual(spend.PROJECT_START, date(2026, 12, 8))
        self.report.return_value = REPORT
        self.assertEqual(spend.check(999, 208), 210)
        with self.assertRaises(spend.SpendRefused):
            spend.check(999, "208.01")
        self.report.return_value = REPORT.replace("2026-12-08T00", "2026-12-07T23")
        with self.assertRaises(spend.SpendRefused):
            spend.check(210)

    def test_contiguous_hourly_pages_through_today(self):
        self.now.return_value = datetime(2027, 1, 12, 12, tzinfo=timezone.utc).timestamp()
        self.report.side_effect = [REPORT, "[]", "[]", "[]", "[]",
                                   REPORT.replace("2026-12-08", "2027-01-12")]
        self.assertEqual(spend.metered_cost(), Decimal("4"))
        ranges = []
        for call in self.report.call_args_list:
            cmd = call.args
            self.assertEqual(cmd[:2], ("billing", "report"))
            self.assertIn("--json", cmd)
            self.assertEqual(cmd[cmd.index("--resolution") + 1], "h")
            ranges.append((cmd[cmd.index("--start") + 1],
                           cmd[cmd.index("--end") + 1] if "--end" in cmd else None))
        self.assertEqual(ranges, [
            ("2026-12-08", "2026-12-15"), ("2026-12-15", "2026-12-22"),
            ("2026-12-22", "2026-12-29"), ("2026-12-29", "2027-01-05"),
            ("2027-01-05", "2027-01-12"), ("2027-01-12", None),
        ])

    def test_unreadable_second_page_never_returns_first_page_total(self):
        self.now.return_value = datetime(2026, 12, 16, 12, tzinfo=timezone.utc).timestamp()
        for bad in (subprocess.CalledProcessError(1, "modal"), FileNotFoundError(),
                    subprocess.TimeoutExpired("modal", 120), "", "{}", "[{}]",
                    REPORT, REPORT.replace("2026-12-08", "2026-12-15").replace("1.25", "NaN"),
                    '[{"description":"microvla-test"}]'):
            with self.subTest(bad=bad):
                self.report.side_effect = [REPORT, bad]
                with self.assertRaises(spend.SpendRefused):
                    with spend.reserve(10, 1):
                        self.fail("entered paid context with incomplete billing")
                self.assertFalse(self.ledger.exists())

    def test_delayed_report_never_offsets_current_receipt(self):
        rows = [dict(description="microvla-previous", object_id="ap-1", cost="200",
                     interval_start="2026-12-08T08:00:00Z")]
        self.report.return_value = json.dumps(rows)
        with spend.reserve(210, 4, app_name="microvla-current") as receipt:
            receipt(3)
        rows.append(dict(rows[0], cost=5, interval_start="2026-12-08T09:00:00Z"))
        self.report.return_value = json.dumps(rows)
        self.assertEqual(spend.check(210), 209)
        with self.assertRaisesRegex(spend.SpendRefused, "211.0000"):
            spend.check(210, 2)

    def test_partial_hour_excluded_and_two_full_hours_required(self):
        self.report.return_value = REPORT.replace("T01:", "T10:")
        with spend.reserve(10, 2) as receipt:
            receipt(3)
        self.assertEqual(spend.check(10), Decimal("4.25"))
        self.now.return_value = datetime(2026, 12, 8, 12, 59, 59, tzinfo=timezone.utc).timestamp()
        self.assertEqual(spend.check(10), 5)
        self.now.return_value += 1
        self.assertEqual(spend.check(10), 2)

    def test_workspace_ledger_and_override_untouched(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        custom = self.state / "custom.json"
        old.write_bytes(b'{"compute":"999","pending":{},"receipt_audit":[{"action":"credited"}]}')
        custom.write_bytes(b"unreadable")
        original = [(path, path.read_bytes(), path.stat()) for path in (old, custom)]
        os.environ["MICROVLA_SPEND_LEDGER"] = str(custom)
        self.report.return_value = REPORT
        with spend.reserve(10, 2) as receipt:
            receipt(1)
        self.assertEqual(spend.check(10), 4)
        self.assertEqual(spend.ledger_path(), self.ledger)
        self.assertTrue(self.ledger.is_file())
        for path, data, stat in original:
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_ino, stat.st_ino)
            self.assertEqual(path.stat().st_mtime_ns, stat.st_mtime_ns)
            self.assertFalse(path.with_suffix(".json.lock").exists())
