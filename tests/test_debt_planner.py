import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.debt_planner import (  # noqa: E402
    compare_strategies,
    parse_lump_sums,
    plan_repayment,
    required_monthly_payment,
)

ROOT = Path(__file__).resolve().parents[1]


class RequiredPaymentTests(unittest.TestCase):
    def test_known_annuity_fixture(self):
        # Standard fixture: 10,000 at 5% over 10 years = 106.07/month.
        self.assertEqual(
            required_monthly_payment(10000, "5", 120), Decimal("106.07"))

    def test_zero_interest_is_principal_over_term(self):
        self.assertEqual(
            required_monthly_payment(1200, 0, 12), Decimal("100.00"))
        # Rounded up to the cent so the term is met: 1000/3 = 333.34.
        self.assertEqual(
            required_monthly_payment(1000, 0, 3), Decimal("333.34"))

    def test_rejects_bad_inputs(self):
        for args in [(0, "5", 12), (1000, "-1", 12), (1000, "5", 0)]:
            with self.assertRaises(ValueError):
                required_monthly_payment(*args)


class PlanRepaymentTests(unittest.TestCase):
    def test_hand_checked_schedule_to_the_cent(self):
        # 1,000 at 12%/yr (1%/month), 100/month. Month 1: interest 10.00,
        # balance 910.00. Clears in month 11 with a 58.98 final payment;
        # total interest 58.98.
        plan = plan_repayment(1000, 12, 100, include_schedule=True)
        self.assertTrue(plan.pays_off)
        self.assertEqual(plan.months, 11)
        self.assertEqual(plan.total_interest, Decimal("58.98"))
        self.assertEqual(plan.total_paid, Decimal("1058.98"))
        self.assertEqual(plan.final_payment, Decimal("58.98"))
        self.assertEqual(plan.schedule[0].interest, Decimal("10.00"))
        self.assertEqual(plan.schedule[0].balance, Decimal("910.00"))
        self.assertEqual(plan.schedule[-1].balance, Decimal("0.00"))
        # Schedule is internally consistent to the cent.
        self.assertEqual(
            sum(row.payment for row in plan.schedule), plan.total_paid)
        self.assertEqual(
            sum(row.principal_paid for row in plan.schedule),
            Decimal("1000.00"))

    def test_zero_interest(self):
        plan = plan_repayment(1200, 0, 100)
        self.assertEqual(plan.months, 12)
        self.assertEqual(plan.total_interest, Decimal("0.00"))

    def test_payment_below_interest_is_flagged_not_looped(self):
        # First month's interest on 5,000 at 10% is 41.67 > 40 payment.
        plan = plan_repayment(5000, 10, 40)
        self.assertFalse(plan.pays_off)
        self.assertIsNone(plan.months)
        self.assertIn("41.67", plan.explanation)
        self.assertIn("never fall", plan.explanation)

    def test_payment_equal_to_interest_never_clears(self):
        plan = plan_repayment(1200, 12, 12)  # interest is exactly 12.00
        self.assertFalse(plan.pays_off)

    def test_extra_monthly_saves_interest_and_time(self):
        base = plan_repayment(10000, "5", "106.07")
        faster = plan_repayment(10000, "5", "106.07", extra_monthly=50)
        self.assertLess(faster.months, base.months)
        self.assertLess(faster.total_interest, base.total_interest)

    def test_lump_sum_shortens_plan(self):
        base = plan_repayment(1000, 12, 100)
        lumped = plan_repayment(1000, 12, 100, lump_sums={1: 500})
        self.assertLess(lumped.months, base.months)
        self.assertLess(lumped.total_interest, base.total_interest)

    def test_rejects_bad_inputs(self):
        for kwargs in [
            dict(principal=0, annual_rate_percent=5, monthly_payment=100),
            dict(principal=1000, annual_rate_percent=-1, monthly_payment=100),
            dict(principal=1000, annual_rate_percent=5, monthly_payment=0),
            dict(principal=1000, annual_rate_percent=5, monthly_payment=100,
                 extra_monthly=-10),
            dict(principal=1000, annual_rate_percent=5, monthly_payment=100,
                 lump_sums={0: 100}),
        ]:
            with self.assertRaises(ValueError):
                plan_repayment(**kwargs)


class CompareStrategiesTests(unittest.TestCase):
    def test_ranking_is_deterministic_and_savings_exact(self):
        results = compare_strategies(20000, "6.5", 250, [0, 50, 100, 200])
        self.assertEqual(
            [r.extra_monthly for r in results],
            [Decimal("200.00"), Decimal("100.00"),
             Decimal("50.00"), Decimal("0.00")])
        best = results[0]
        self.assertEqual(best.months, 51)
        self.assertEqual(best.months_saved, 55)
        self.assertEqual(best.interest_saved, Decimal("3343.42"))
        # Same input, same order, every time; duplicates are dropped.
        again = compare_strategies(20000, "6.5", 250, [100, 0, 200, 50, 100])
        self.assertEqual(results, again)

    def test_never_paying_strategy_ranks_last(self):
        results = compare_strategies(5000, 10, 40, [0, 100])
        self.assertTrue(results[0].pays_off)
        self.assertFalse(results[-1].pays_off)
        self.assertIsNone(results[-1].interest_saved)


class ParseLumpSumsTests(unittest.TestCase):
    def test_parses_month_amount_pairs(self):
        self.assertEqual(
            parse_lump_sums("6:500,18:1000.50"),
            {6: Decimal("500.00"), 18: Decimal("1000.50")})
        self.assertEqual(parse_lump_sums(None), {})
        self.assertEqual(parse_lump_sums(""), {})

    def test_rejects_malformed(self):
        with self.assertRaises(ValueError):
            parse_lump_sums("500")
        with self.assertRaises(ValueError):
            parse_lump_sums("soon:500")


class DebtCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "pakistan_student_ai_toolkit", *args],
            cwd=ROOT, env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
            capture_output=True, text=True, timeout=30)

    def test_text_output_with_disclaimer(self):
        proc = self.run_cli(
            "debt", "--principal", "20000", "--annual-rate", "6.5",
            "--monthly-payment", "250", "--compare-extra", "0,50,100")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("106 payments", proc.stdout)
        self.assertIn("not financial advice", proc.stdout)

    def test_term_mode_and_json(self):
        proc = self.run_cli(
            "debt", "--principal", "10000", "--annual-rate", "5",
            "--term-months", "120", "--format", "json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["monthly_payment"], "106.07")
        self.assertEqual(data["months"], 120)
        self.assertTrue(data["pays_off"])

    def test_payment_below_interest_reports_not_paying_off(self):
        proc = self.run_cli(
            "debt", "--principal", "5000", "--annual-rate", "10",
            "--monthly-payment", "40")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("never fall", proc.stdout)

    def test_missing_payment_and_term_is_an_error(self):
        proc = self.run_cli(
            "debt", "--principal", "5000", "--annual-rate", "10")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
