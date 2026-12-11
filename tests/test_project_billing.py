"""Static billing fixtures only. No Modal credentials or network required."""

import json
import subprocess
import sys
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
        os.environ.pop("MICROVLA_SPEND_LEDGER", None)
        os.environ.pop("MICROVLA_STAGE1_STEP", None)
        os.environ.pop("MICROVLA_STAGE2_STEP", None)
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

    def restarted_check(self, report, estimate=0):
        # Fresh interpreter with the same on-disk ledger and a static CLI response.
        command = """
import sys
from unittest.mock import patch
from infra import spend
with patch.object(spend.time, "time", return_value=float(sys.argv[1])), \\
     patch.object(spend, "modal_output", return_value=sys.stdin.read()):
    try:
        print(spend.check(10, sys.argv[2]))
    except spend.SpendRefused as exc:
        print(str(exc))
"""
        return subprocess.run([sys.executable, "-c", command, str(self.now.return_value), str(estimate)],
                              input=report, text=True, capture_output=True, check=True).stdout.strip()

    def test_billing_high_water_survives_refusal_and_restart(self):
        self.report.return_value = REPORT
        with spend.reserve(10, 3):
            pass
        self.assertIn("exceeds cap", self.restarted_check(REPORT.replace("1.25", "5.25"), 2))
        self.assertEqual(Decimal(self.restarted_check(REPORT)), 9)
        self.assertIn("exceeds cap", self.restarted_check(REPORT, 2))
        self.assertEqual(Decimal(json.loads(self.ledger.read_bytes())["billed_high_water"]), 6)

    def test_empty_history_refused_before_and_after_restart(self):
        self.assertIn("Cannot verify", self.restarted_check("[]"))
        self.assertFalse(self.ledger.exists())
        self.assertEqual(Decimal(self.restarted_check(REPORT)), 2)
        original = self.ledger.read_bytes()
        self.assertIn("Cannot verify", self.restarted_check("[]"))
        self.assertIn("Cannot verify", self.restarted_check(REPORT.replace("microvla-", "other-")))
        self.assertEqual(self.ledger.read_bytes(), original)
        self.now.return_value = datetime(2026, 12, 16, 12, tzinfo=timezone.utc).timestamp()
        self.report.side_effect = ["[]", REPORT.replace("2026-12-08", "2026-12-15")]
        with self.assertRaises(spend.SpendRefused):
            spend.check(10)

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
        old.write_bytes(b'{"compute":"999","pending":{}}')
        custom.write_bytes(b'{"compute":"200","pending":{}}')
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

    def test_read_only_handoff_keeps_delayed_receipts_and_active_estimates(self):
        self.state.mkdir()
        now = self.now.return_value
        old, custom = self.state / "modal-spend.json", self.state / "custom.json"
        os.environ["MICROVLA_SPEND_LEDGER"] = str(custom)
        old.write_text(json.dumps(dict(compute="999", pending=dict(
            running=dict(complete=False, dollars="1", billed_while_running="1", created_at=now,
                         pid=os.getpid(), app_name="microvla-old"),
            unrelated=dict(complete=False, dollars="100", created_at=now, app_name="sob-old"),
            recent=dict(complete=True, dollars=".25", completed_at=now),
            stale=dict(complete=True, dollars="300", completed_at=now - 4 * spend.HOUR)),
            receipt_audit=[dict(id="recent", action="credited", before="2", after=".25", at=now),
                           dict(id="removed", action="billed", before="1", after="0", at=now)])))
        custom.write_text(json.dumps(dict(pending={}, inflight=dict(
            measured="2", billed="50", receipt_id="group", completed_at=now, released={}))))
        original = [(path, path.read_bytes(), path.stat().st_mtime_ns) for path in (old, custom)]
        self.report.return_value = REPORT
        self.assertEqual(spend.check(10), 9)
        self.assertIn("exceeds cap", self.restarted_check(REPORT, 2))
        self.now.return_value += 2 * spend.HOUR
        self.report.return_value = REPORT.replace("1.25", "6.25")
        self.assertEqual(spend.check(20), 14)
        self.now.return_value += 45 * 60
        self.assertEqual(spend.check(20), 9)
        for path, data, timestamp in original:
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), (data, timestamp))
            self.assertFalse(path.with_suffix(".json.lock").exists())
        old.write_bytes(b'{"pending":{}}')
        with self.assertRaisesRegex(spend.SpendRefused, "handoff"):
            spend.check(20)

    def test_unverifiable_legacy_reservations_refuse_handoff(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        self.report.return_value = REPORT
        for data in (b"unreadable", b'{"pending":[]}', b'{"pending":{"x":{"complete":false}}}',
                     b'{"pending":{},"inflight":{"released":{"client":{}}}}'):
            old.write_bytes(data)
            with self.assertRaises(spend.SpendRefused):
                spend.check(10)
            self.assertEqual(old.read_bytes(), data)
            self.assertFalse(self.ledger.exists())

    def test_legacy_writer_blocks_handoff_without_changing_its_lock(self):
        import fcntl

        self.state.mkdir()
        old = self.state / "modal-spend.json"
        old.write_bytes(b'{"pending":{}}')
        lock = old.with_suffix(".json.lock")
        lock.write_bytes(b"legacy lock")
        self.report.return_value = REPORT
        with lock.open("rb") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            with self.assertRaises(spend.SpendRefused):
                spend.check(10)
            self.assertFalse(self.ledger.exists())
        self.assertEqual(spend.check(10), 2)
        self.assertEqual(lock.read_bytes(), b"legacy lock")
        self.assertEqual(old.read_bytes(), b'{"pending":{}}')
