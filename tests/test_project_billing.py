"""Static billing fixtures only. No Modal credentials or network required."""

import json
import subprocess
from datetime import date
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
        self.ledger = Path(directory.name) / "ledger.json"
        env = patch.dict(os.environ, MICROVLA_SPEND_LEDGER=str(self.ledger),
                         MICROVLA_STAGE1_FAILURE=str(Path(directory.name) / "failure.json"))
        env.start()
        self.addCleanup(env.stop)
        clock = patch.object(spend, "utc_today")
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.now.return_value = date(2026, 12, 8)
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
        self.now.return_value = date(2027, 1, 12)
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
        self.now.return_value = date(2026, 12, 16)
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

    def test_partial_hour_and_workspace_baseline_migration(self):
        self.ledger.write_text('{"compute":"999","pending":{}}')
        self.report.return_value = REPORT
        with spend.reserve(5, 2, app_name="microvla-train") as receipt:
            self.assertEqual(spend.check(5), 4)
            receipt("1.25")
        self.assertEqual(spend.check(5), Decimal("3.25"))
        with self.assertRaises(spend.SpendRefused):
            spend.check(5, 2)
        self.report.return_value = json.dumps(json.loads(REPORT) + [
            dict(description="microvla-train", object_id="ap-1", cost="1.25",
                 interval_start="2026-12-08T02:00:00Z")])
        self.assertEqual(spend.check(5), Decimal("3.25"))

    def test_existing_measurements_survive_change_of_scope(self):
        self.report.return_value = REPORT
        now = spend.time.time()
        self.ledger.write_text(json.dumps({
            "compute": "999", "metered": "1000",
            "pending": {"job": dict(complete=False, created_at=now, dollars="2",
                                    app_name="microvla-train", pid=os.getpid())},
            "inflight": dict(measured="1.25", billed="20", released={},
                             completed_at=now, receipt_id="done"),
        }))
        # Old workspace credit must not pay for still-running project work.
        self.assertEqual(spend.check(6), Decimal("5.25"))
        self.assertEqual(spend.check(6), Decimal("5.25"))
        self.assertEqual(json.loads(self.ledger.read_text())["metered"], "1000")
