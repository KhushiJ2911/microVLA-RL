"""Static billing fixtures only. No Modal credentials or network required."""

import json
import subprocess
import sys
from contextlib import nullcontext, suppress
from datetime import date, datetime, timezone
from decimal import Decimal
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from infra import spend


TRAIN_ID = "ap-" + "T" * 22
EVAL_ID = "ap-" + "E" * 22
WAVE_1 = "ap-" + "1" * 22
WAVE_2 = "ap-" + "2" * 22
REPORT = """[
  {"description":"microvla-train","object_id":"ap-1","cost":"1.25","interval_start":"2026-12-08T00:00:00"},
  {"description":"microvla-train","object_id":"ap-1","cost":0.3,"interval_start":"2026-12-08T01:00:00Z"},
  {"description":"microvla-eval","object_id":"ap-2","cost":"0.45","interval_start":"2026-12-08T01:00:00Z"},
  {"description":"sob-train","object_id":"ap-3","cost":100},
  {"description":"modular-microvla-eval","object_id":"ap-4","cost":200},
  {"description":"advaitic-train","object_id":"ap-5","cost":300},
  {"description":"microvla","object_id":"ap-6","cost":400},
  {"description":"microvla-data","object_id":"vo-7","cost":500}
]""".replace("ap-1", TRAIN_ID).replace("ap-2", EVAL_ID)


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
        os.environ.pop("MICROVLA_STAGE2_FAILURE", None)
        os.environ.pop("MICROVLA_STAGE2_STATE", None)
        self.addCleanup(env.stop)
        clock = patch.object(spend.time, "time")
        self.now = clock.start()
        self.addCleanup(clock.stop)
        self.now.return_value = datetime(2026, 12, 8, 10, 15, tzinfo=timezone.utc).timestamp()
        cli = patch.object(spend, "modal_output")
        self.report = cli.start()
        self.addCleanup(cli.stop)

    def assert_empty_ledger(self):
        self.assertEqual(json.loads(self.ledger.read_bytes()), {"pending": {}, "billed_high_water": "0"})

    def submit(self, name, app_id, measured, *, estimate=4):
        app = SimpleNamespace(name=name, app_id=app_id, run=nullcontext)
        with spend.reserve(10, estimate, app_name=name) as receipt:
            with receipt.run(app):
                receipt(measured)
            receipt.succeeded(measured)

    def test_normal_app_exit_without_success_never_calibrates_partial_work(self):
        self.report.return_value = REPORT
        app = SimpleNamespace(app_id=TRAIN_ID, run=nullcontext)
        with spend.reserve(10, 4, app_name="microvla-train") as receipt:
            with receipt.run(app):
                receipt("0.01")
        # TRAIN_ID's bill would trip calibration if this partial cost survived.
        self.assertEqual(spend.check(10), 6)
        entry, = json.loads(self.ledger.read_bytes())["pending"].values()
        self.assertTrue(entry["complete"])
        self.assertNotIn("measured", entry)
        self.now.return_value += 3 * spend.HOUR
        self.assertEqual(spend.check(10), 2)
        self.assertNotIn(TRAIN_ID, json.loads(self.ledger.read_bytes()).get("expired_measurements", {}))

    def test_only_project_apps_across_hours(self):
        self.report.return_value = REPORT
        self.assertEqual(spend.metered_cost(), Decimal("2"))
        self.assertEqual(self.report.call_count, 1)

    def test_calibration_uses_completed_waves_and_complete_hours_without_credit(self):
        marker = self.state / "failure.json"
        os.environ["MICROVLA_STAGE2_FAILURE"] = str(marker)
        os.environ["MICROVLA_STAGE2_STEP"] = "microvla-s2-next"
        name = "microvla-s2-collection"
        self.report.return_value = REPORT
        self.submit(name, WAVE_1, "0.04")
        self.submit(name, WAVE_2, "0.06")
        rows = json.loads(REPORT) + [
            dict(description=name, object_id=WAVE_1, cost="0.12", interval_start="2026-12-08T08:00:00"),
            dict(description=name, object_id=WAVE_2, cost="0.31", interval_start="2026-12-08T09:00:00"),
            dict(description=name, object_id=WAVE_2, cost="0.01", interval_start="2026-12-08T10:00:00"),
        ]
        self.report.return_value = json.dumps(rows)
        self.report.reset_mock()
        # Wave 2 is exactly at its hold until the next hour adds one cent.
        self.assertEqual(spend.check(10), Decimal("3.03"))
        self.report.assert_called_once()
        self.assertFalse(marker.exists())
        self.now.return_value += spend.HOUR
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated") as refusal:
            with spend.reserve(10, 2, app_name="microvla-unrelated"):
                self.fail("a factor violation admitted a new submission")
        self.assertIs(type(refusal.exception), spend.SpendRefused)
        failure = json.loads(marker.read_bytes())
        self.assertEqual(failure["error"], str(refusal.exception))
        self.assertIn(WAVE_2, failure["error"])
        state = json.loads(self.ledger.read_bytes())
        self.assertEqual(len(state["pending"]), 2)
        self.assertEqual(Decimal(state["billed_high_water"]), Decimal("2.44"))

    def test_tiny_job_billed_four_times_measured_stays_within_floor(self):
        name = "microvla-s2-power"
        self.report.return_value = REPORT
        self.submit(name, WAVE_1, "0.000034", estimate="0.002394")
        row = dict(description=name, object_id=WAVE_1, cost="0.000136", interval_start="2026-12-08T09:00:00")
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        self.assertEqual(spend.check(10), Decimal("2.002530"))
        self.assertFalse(spend.stage_failure_path().exists())

    def test_same_id_gets_one_floor_across_receipts(self):
        name = "microvla-tests"
        self.report.return_value = REPORT
        self.submit(name, WAVE_1, "0.01")
        self.submit(name, WAVE_1, "0.01")
        row = dict(description=name, object_id=WAVE_1, cost="0.27", interval_start="2026-12-08T09:00:00")
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        self.assertEqual(spend.check(10), Decimal("2.79"))
        row["cost"] = "0.28"
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + WAVE_1):
            spend.check(10)

    def test_same_id_keeps_each_reservation_ceiling_after_expiry(self):
        name = "microvla-tests"
        self.report.return_value = REPORT
        self.submit(name, WAVE_1, "0.05", estimate="0.10")
        self.now.return_value += 3 * spend.HOUR
        self.submit(name, WAVE_1, "0.20")
        # The first receipt held only $0.10. The second held $0.60.
        row = dict(description=name, object_id=WAVE_1, cost="0.70", interval_start="2026-12-08T09:00:00")
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        self.assertEqual(spend.check(10), Decimal("3.30"))
        self.now.return_value += 3 * spend.HOUR
        self.assertEqual(spend.check(10), Decimal("2.70"))
        self.assertEqual(spend.check(10), Decimal("2.70"))  # Reload both expired holds.
        row["cost"] = "0.71"
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + WAVE_1):
            spend.check(10)

    def test_legacy_expired_measurement_cannot_assume_extra_hold(self):
        self.state.mkdir()
        self.ledger.write_text(json.dumps(dict(pending={}, expired_measurements={EVAL_ID: "0.44"})))
        self.report.return_value = REPORT
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + EVAL_ID):
            spend.check(10)

    def test_reused_name_keeps_historical_billing_but_calibrates_only_the_new_id(self):
        name = "microvla-tests"
        # The historical ID has charges but no measurements.
        self.report.return_value = REPORT.replace("microvla-train", name)
        self.submit(name, WAVE_1, "0.10")
        row = dict(description=name, object_id=WAVE_1, cost="0.30", interval_start="2026-12-08T09:00:00")
        self.report.return_value = json.dumps([*json.loads(self.report.return_value), row])
        self.assertEqual(spend.check(10), Decimal("2.65"))
        self.now.return_value += 3 * spend.HOUR
        self.assertEqual(spend.check(10), Decimal("2.30"))
        self.assertEqual(json.loads(self.ledger.read_bytes())["expired_measurements"], {WAVE_1: "0.10"})
        self.assertEqual(spend.check(10), Decimal("2.30"))

    def test_name_only_measurements_keep_their_hold_and_never_calibrate(self):
        name = "microvla-train"
        self.report.return_value = REPORT
        self.state.mkdir()
        legacy = dict(app_name=name, dollars="4", measured="0.01", complete=True, completed_at=self.now.return_value)
        self.ledger.write_text(json.dumps(dict(pending={"legacy": legacy}, expired_measurements={name: "0.02"})))
        self.assertEqual(spend.check(10), Decimal("2.26"))
        self.now.return_value += 3 * spend.HOUR
        self.assertEqual(spend.check(10), 2)
        self.assertEqual(json.loads(self.ledger.read_bytes())["expired_measurements"], {name: "0.02"})

    def test_same_name_cannot_mask_one_id_overrunning_its_measurement(self):
        name = "microvla-tests"
        self.report.return_value = REPORT
        self.submit(name, WAVE_1, "0.10")
        self.submit(name, WAVE_2, "0.10")
        # Combined billing is below 3x, but the first ID exceeds its $0.35 hold.
        self.report.return_value = json.dumps([
            *json.loads(REPORT),
            dict(description=name, object_id=WAVE_1, cost="0.36", interval_start="2026-12-08T08:00:00"),
            dict(description=name, object_id=WAVE_2, cost="0.01", interval_start="2026-12-08T09:00:00"),
        ])
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + WAVE_1):
            spend.check(10)
        self.assertIn(WAVE_1, json.loads(spend.stage_failure_path().read_bytes())["error"])

    def test_late_billing_checked_after_independent_wave_expiry(self):
        self.report.return_value = REPORT
        name = "microvla-s2-waves"
        self.submit(name, WAVE_1, 1)
        self.now.return_value += spend.HOUR
        self.submit(name, WAVE_2, "0.1")
        self.now.return_value += 2 * spend.HOUR
        row = dict(description=name, object_id=WAVE_1, cost="2", interval_start="2026-12-08T10:00:00")
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        self.assertEqual(spend.check(10), Decimal("4.35"))
        self.assertEqual(spend.check(10), Decimal("4.35"))
        self.now.return_value += spend.HOUR
        self.assertEqual(spend.check(10), 4)
        self.assertFalse(json.loads(self.ledger.read_bytes())["pending"])
        row["cost"] = "3.01"
        self.report.return_value = json.dumps([*json.loads(REPORT), row])
        with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + WAVE_1):
            spend.check(10)

    def test_calibration_prefers_recorded_id_and_excludes_running_measurements(self):
        self.state.mkdir()
        entry = dict(app_id=EVAL_ID, app_name="microvla-train", dollars="4", measured="0.2",
                     complete=True, completed_at=self.now.return_value)
        self.ledger.write_text(json.dumps(dict(pending={"finished": entry})))
        self.report.return_value = REPORT
        # The ID matches the renamed eval app, not the larger training bill.
        self.assertEqual(spend.check(10), Decimal("2.6"))
        app = SimpleNamespace(app_id=TRAIN_ID, run=nullcontext)
        with spend.reserve(10, 4, app_name="microvla-train") as receipt, receipt.run(app):
            receipt("0.01")
            self.assertEqual(spend.check(10), Decimal("6.6"))
            self.report.return_value = self.report.return_value.replace("0.45", "0.61")
            with self.assertRaisesRegex(spend.SpendRefused, "measured-cost factor violated.*" + EVAL_ID):
                spend.check(10)

    def test_suppressed_interrupt_keeps_full_hold_and_never_calibrates_partial_wave(self):
        self.report.return_value = REPORT
        app = SimpleNamespace(app_id=TRAIN_ID, run=lambda: suppress(KeyboardInterrupt))
        interrupt = KeyboardInterrupt("partial wave")
        with self.assertRaises(KeyboardInterrupt) as raised:
            with spend.reserve(10, 4, app_name="microvla-train") as receipt, receipt.run(app):
                receipt("0.01")
                raise interrupt
        self.assertIs(raised.exception, interrupt)
        entry, = json.loads(self.ledger.read_bytes())["pending"].values()
        self.assertFalse(entry["complete"])
        self.assertNotIn("completed_at", entry)
        self.assertEqual(entry["app_id"], TRAIN_ID)
        # TRAIN_ID's bill would violate the factor if the partial cost were used.
        self.assertEqual(spend.check(10), 6)

        self.now.return_value += spend.RESERVATION_GRACE + 1
        with patch.object(spend, "pid_exited", return_value=True), patch.object(spend, "active_apps", return_value=[]):
            self.assertEqual(spend.check(10), 6)
        entry, = json.loads(self.ledger.read_bytes())["pending"].values()
        self.assertTrue(entry["complete"])
        self.assertNotIn("measured", entry)
        self.now.return_value += 3 * spend.HOUR
        self.assertEqual(spend.check(10), 2)
        self.assertNotIn(TRAIN_ID, json.loads(self.ledger.read_bytes()).get("expired_measurements", {}))

    def test_interrupt_caught_inside_reserve_cannot_finalize_partial_wave(self):
        self.report.return_value = REPORT
        app = SimpleNamespace(app_id=TRAIN_ID, run=lambda: suppress(KeyboardInterrupt))
        with spend.reserve(10, 4, app_name="microvla-train") as receipt:
            with self.assertRaises(KeyboardInterrupt), receipt.run(app):
                receipt("0.01")
                raise KeyboardInterrupt
            with self.assertRaises(spend.SpendRefused):
                receipt.succeeded("0.01")
        entry, = json.loads(self.ledger.read_bytes())["pending"].values()
        self.assertFalse(entry["complete"])
        self.assertEqual(spend.check(10), 6)

    def test_legacy_completion_without_measurement_keeps_full_hold(self):
        self.state.mkdir()
        entry = dict(app_name="microvla-train", dollars="4", complete=True, completed_at=self.now.return_value)
        self.ledger.write_text(json.dumps(dict(pending={"legacy": entry})))
        self.report.return_value = REPORT
        self.assertEqual(spend.check(10), 6)
        self.assertEqual(json.loads(self.ledger.read_bytes())["pending"]["legacy"], entry)

    def test_start_and_approved_ceiling(self):
        self.assertEqual(spend.PROJECT_START, date(2026, 12, 8))
        self.report.return_value = REPORT
        self.assertEqual(spend.check(999, 238), 240)
        with self.assertRaises(spend.SpendRefused):
            spend.check(999, "238.01")
        self.report.return_value = REPORT.replace("2026-12-08T00", "2026-12-07T23")
        with self.assertRaises(spend.SpendRefused):
            spend.check(240)

    def test_contiguous_hourly_pages_through_today(self):
        self.now.return_value = datetime(2027, 1, 12, 12, tzinfo=timezone.utc).timestamp()
        self.report.side_effect = [REPORT, "[]", "[]", "[]", "[]",
                                   REPORT.replace("2026-12-08", "2027-01-12")]
        total, by_app = spend.metered_cost(per_app=True)
        self.assertEqual(total, Decimal("4"))
        self.assertEqual(by_app, {TRAIN_ID: Decimal("3.10"), EVAL_ID: Decimal("0.90")})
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
                self.assert_empty_ledger()

    def test_delayed_report_never_offsets_current_receipt(self):
        rows = [dict(description="microvla-previous", object_id=TRAIN_ID, cost="200",
                     interval_start="2026-12-08T08:00:00Z")]
        self.report.return_value = json.dumps(rows)
        with spend.reserve(210, 4, app_name="microvla-current") as receipt:
            receipt.succeeded(3)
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
        self.assert_empty_ledger()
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
            receipt.succeeded(3)
        self.assertEqual(spend.check(10), Decimal("4.25"))
        self.now.return_value = datetime(2026, 12, 8, 12, 59, 59, tzinfo=timezone.utc).timestamp()
        self.assertEqual(spend.check(10), 5)
        self.now.return_value += 1
        self.assertEqual(spend.check(10), 2)

    def test_existing_project_high_water_never_decreases(self):
        self.state.mkdir()
        self.ledger.write_text(json.dumps(dict(pending={}, billed_high_water="7")))
        self.report.side_effect = [REPORT, REPORT.replace("1.25", "7.25"), REPORT]
        for expected in (7, 8, 8):
            self.assertEqual(spend.check(10), expected)
            self.assertEqual(Decimal(json.loads(self.ledger.read_bytes())["billed_high_water"]), expected)

    def test_decreasing_report_does_not_reopen_capacity(self):
        self.report.side_effect = [REPORT.replace("1.25", "6.25"), REPORT]
        self.assertEqual(spend.check(10, 3), 10)
        with self.assertRaisesRegex(spend.SpendRefused, "exceeds cap"):
            with spend.reserve(10, "3.01"):
                self.fail("lower billing report admitted an over-cap job")
        self.assertEqual(json.loads(self.ledger.read_bytes())["pending"], {})

    def test_legacy_project_ledger_admits_with_meter_and_full_reservation(self):
        self.state.mkdir()
        original = ('{"pending": {"d966cea2…": {"dollars": "0.35447999999999996", "complete": false, '
                    '"created_at": 1797020325.86, "pid": 131040, "app_name": "microvla-tests"}}}')
        self.ledger.write_text(original)
        self.now.return_value = datetime(2026, 12, 11, 22, 6, tzinfo=timezone.utc).timestamp()
        apps = '[{"State":"stopped","Description":"microvla-tests","Tasks":"0"}]'
        self.report.side_effect = [REPORT, apps]
        with patch.object(os, "kill", side_effect=ProcessLookupError) as probe:
            projected = spend.check(4, 1, reservation_id="next", app_name="microvla-next")
        probe.assert_called_once_with(131040, 0)
        self.assertEqual(projected, Decimal("3.35447999999999996"))
        state = json.loads(self.ledger.read_bytes())
        self.assertEqual(Decimal(state["billed_high_water"]), 2)
        interrupted = json.loads(original)["pending"]["d966cea2…"]
        self.assertEqual(state["pending"]["d966cea2…"],
                         dict(interrupted, complete=True, completed_at=self.now.return_value))
        self.assertEqual(state["pending"]["next"]["dollars"], "1")

    def test_legacy_project_ledger_still_requires_verified_billing(self):
        self.state.mkdir()
        original = b'{"pending":{}}'
        self.ledger.write_bytes(original)
        self.report.return_value = "[]"
        with self.assertRaisesRegex(spend.SpendRefused, "project billing"):
            spend.check(10)
        self.assertEqual(self.ledger.read_bytes(), original)
        self.report.return_value = REPORT
        self.assertEqual(spend.check(10), 2)

    def test_corrupt_project_ledger_refuses_without_rewriting(self):
        self.state.mkdir()
        entry = dict(dollars="1", complete=False, created_at=1, pid=12345)
        invalid = ["unreadable", "[]", "{}", '{"pending":[]}', '{"pending":{"x":{}},"pending":{}}',
                   '{"pending":{},"receipt_audit":{}}', '{"pending":{},"receipt_audit":[{}]}']
        invalid.extend(json.dumps(dict(pending={}, billed_high_water=value))
                       for value in (None, True, [], {"amount": "5"}, "-1", "NaN", "Infinity", "bad"))
        invalid.extend(json.dumps(dict(pending={}, expired_measurements=value))
                       for value in (None, [], {"microvla-test": "-1"}, {"": "1"}))
        invalid.extend(json.dumps(dict(pending={}, expired_measurements={TRAIN_ID: "1"}, expired_holds=value))
                       for value in (None, [], {TRAIN_ID: "NaN"}, {TRAIN_ID: "0.99"}, {EVAL_ID: "1"}))
        invalid.extend(json.dumps(dict(pending={"x": dict(entry, **bad)})) for bad in (
            dict(complete="false"), dict(complete=1), dict(complete=True),
            dict(complete=True, completed_at=False), dict(complete=True, completed_at=0),
            dict(dollars="-1"), dict(dollars=None), dict(dollars="NaN"), dict(dollars={"usd": "1"}),
            dict(measured=None), dict(measured="-1"), dict(measured="NaN"), dict(measured=1),
            dict(measured="1.01"), dict(measured="Infinity"),
            dict(created_at=True), dict(created_at=float("nan")), dict(pid=False), dict(pid=-1),
            dict(app_name=[]), dict(app_id=123), dict(app_id=None),
            dict(app_name="microvla-fit", app_id="invalid"),
            dict(app_id="fu-" + "a" * 22), dict(app_id="ap-" + "a" * 21),
            dict(app_id="ap-" + "a" * 23), dict(app_id="ap-" + "a" * 21 + "_"),
            dict(app_id="ap-" + "a" * 22 + "\n"),
        ))
        for data in invalid:
            with self.subTest(data=data):
                self.ledger.write_text(data)
                with self.assertRaisesRegex(spend.SpendRefused, "modal-spend-project.json"):
                    spend.check(10, 1, reservation_id="next")
                self.assertEqual(self.ledger.read_text(), data)
        self.report.assert_not_called()

    def test_any_incomplete_or_recent_old_reservation_blocks_each_submission(self):
        self.report.return_value = REPORT
        self.assertEqual(spend.check(10), 2)
        project = self.ledger.read_bytes()
        old = self.state / "modal-spend.json"
        cutoff = self.now.return_value - 3 * spend.HOUR
        stale = dict(complete=True, dollars="999", completed_at=cutoff)
        for entry, reason in (
            (dict(complete=False, created_at=cutoff - 1, app_name="sob-old", dollars="1"), "incomplete"),
            (dict(complete=True, completed_at=cutoff + 1, dollars="0"), "less than 3 hours"),
        ):
            with self.subTest(entry=entry):
                data = json.dumps(dict(pending=dict(stale=stale, blocked=entry))).encode()
                old.write_bytes(data)
                with self.assertRaisesRegex(spend.SpendRefused, f"modal-spend.json.*{reason}"):
                    with spend.reserve(10, 1):
                        self.fail("entered paid context with outstanding old charges")
                self.assertEqual(self.ledger.read_bytes(), project)
                self.assertEqual(old.read_bytes(), data)
                self.assertFalse(old.with_suffix(".json.lock").exists())
        self.assertEqual(self.report.call_count, 1)

    def test_stale_workspace_ledger_ignored_and_untouched(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        custom = self.state / "custom.json"
        cutoff = self.now.return_value - 3 * spend.HOUR
        old.write_text(json.dumps(dict(
            compute="999", billed_high_water="999",
            pending=dict(stale=dict(complete=True, completed_at=cutoff, dollars="300")),
            receipt_audit=[dict(id="removed", action="billed", before="100", after="0", at=self.now.return_value)])))
        custom.write_bytes(b'{"pending":{"other":{"complete":false}}}')
        original = [(path, path.read_bytes(), path.stat()) for path in (old, custom)]
        os.environ["MICROVLA_SPEND_LEDGER"] = str(custom)
        self.report.return_value = REPORT
        with spend.reserve(10, 2) as receipt:
            receipt.succeeded(1)
        self.assertEqual(spend.check(10), 4)
        self.assertEqual(spend.ledger_path(), self.ledger)
        state = json.loads(self.ledger.read_bytes())
        self.assertEqual(set(state), {"pending", "billed_high_water"})
        self.assertEqual(len(state["pending"]), 1)
        self.assertEqual(Decimal(state["billed_high_water"]), 2)
        for path, data, stat in original:
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_ino, stat.st_ino)
            self.assertEqual(path.stat().st_mtime_ns, stat.st_mtime_ns)
            self.assertFalse(path.with_suffix(".json.lock").exists())

    def test_old_group_blocks_until_three_elapsed_hours(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        group = dict(measured="2", billed="50", receipt_id="group", released={},
                     completed_at=self.now.return_value - 3 * spend.HOUR + 1)
        data = json.dumps(dict(pending={}, inflight=group)).encode()
        old.write_bytes(data)
        self.report.return_value = REPORT
        with self.assertRaisesRegex(spend.SpendRefused, "less than 3 hours"):
            spend.check(10)
        self.assert_empty_ledger()
        self.now.return_value += 1
        self.assertEqual(spend.check(10), 2)
        self.assertEqual(old.read_bytes(), data)

    def test_unverifiable_old_reservations_refuse(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        self.report.return_value = REPORT
        for data in (b"unreadable", b'{"pending":[]}', b'{"pending":{"x":{"complete":true}}}',
                     b'{"pending":{"x":{"complete":true,"completed_at":NaN}}}',
                     b'{"pending":{},"inflight":{"released":{"client":{}}}}'):
            old.write_bytes(data)
            with self.assertRaisesRegex(spend.SpendRefused, "modal-spend.json"):
                spend.check(10)
            self.assertEqual(old.read_bytes(), data)
            self.assert_empty_ledger()
        self.report.assert_not_called()

    def test_old_writer_blocks_submission_without_changing_its_lock(self):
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
            self.assert_empty_ledger()
        self.assertEqual(spend.check(10), 2)
        self.assertEqual(lock.read_bytes(), b"legacy lock")
        self.assertEqual(old.read_bytes(), b'{"pending":{}}')

    def test_old_ledger_cannot_alias_project_ledger_at_creation(self):
        self.state.mkdir()
        old = self.state / "modal-spend.json"
        old.symlink_to(self.ledger)
        with self.assertRaisesRegex(spend.SpendRefused, "must be separate"):
            spend.check(10)
        self.assertTrue(old.is_symlink())
        self.assertFalse(self.ledger.exists())
        self.report.assert_not_called()
