import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.energy_forecast import (
    forecast_energy, load_energy_csv)


def make_rows(days, outage_by_hour, kwh_per_day=None):
    rows = []
    for d in range(days):
        day = date(2026, 12, 1) + timedelta(days=d)
        for hour in range(24):
            kwh = None
            if kwh_per_day is not None:
                kwh = kwh_per_day[d % len(kwh_per_day)] / 24
            rows.append({"date": day, "hour": hour,
                         "outage_minutes": outage_by_hour.get(hour, 0),
                         "kwh": kwh})
    return rows


class EnergyForecastTests(unittest.TestCase):
    def test_day_type_pattern_starts_at_fourteen_days(self):
        # Starting Tuesday, Dec 1, the next day is Tuesday at 14 days
        # and Saturday at 18 days.
        for days, expected in [(14, 5), (18, 50)]:
            rows = make_rows(days, {})
            for row in rows:
                if row["hour"] == 8:
                    row["outage_minutes"] = 50 if row["date"].weekday() >= 5 else 5
            result = forecast_energy(rows)
            self.assertEqual(result.hours[8].outage_minutes, expected)
            self.assertEqual(result.hours[8].observations, 10 if days == 14 else 4)

    def test_missing_weekend_hour_uses_available_history(self):
        rows = [r for r in make_rows(18, {8: 20})
                if r["hour"] != 8 or r["date"].weekday() < 5]
        result = forecast_energy(rows)
        self.assertEqual(result.hours[8].outage_minutes, 20)
        self.assertIn("without matching observations", result.explanation)

    def test_short_log_explains_pooled_observations(self):
        result = forecast_energy(make_rows(13, {8: 20}))
        self.assertIn("fewer than 14 days", result.explanation)
        self.assertEqual(result.hours[8].observations, 13)
        self.assertEqual(result.confidence, "medium")

    def test_repeating_pattern_recovered(self):
        result = forecast_energy(make_rows(10, {14: 60, 20: 30}))
        by_hour = {h.hour: h for h in result.hours}
        self.assertAlmostEqual(by_hour[14].outage_minutes, 60.0)
        self.assertAlmostEqual(by_hour[20].outage_minutes, 30.0)
        self.assertEqual(by_hour[3].outage_minutes, 0.0)
        self.assertEqual(result.riskiest_hours[0], 14)

    def test_uncertainty_range_present_and_ordered(self):
        rows = make_rows(10, {14: 60})
        for i, r in enumerate(rows):
            if r["hour"] == 14 and i % 48 == 14:
                r["outage_minutes"] = 20
        result = forecast_energy(rows)
        for h in result.hours:
            self.assertLessEqual(h.low_minutes, h.outage_minutes)
            self.assertLessEqual(h.outage_minutes, h.high_minutes)
            self.assertGreaterEqual(h.low_minutes, 0)
            self.assertLessEqual(h.high_minutes, 60)
        self.assertLess(result.total_low_minutes, result.total_high_minutes)

    def test_three_day_log_is_low_confidence(self):
        result = forecast_energy(make_rows(3, {14: 60}))
        self.assertEqual(result.confidence, "low")
        self.assertIn("rough pattern", result.explanation)

    def test_confidence_scales_with_days(self):
        self.assertEqual(forecast_energy(make_rows(7, {})).confidence,
                         "medium")
        self.assertEqual(forecast_energy(make_rows(14, {})).confidence,
                         "higher")

    def test_recent_days_weighted_more(self):
        rows = make_rows(5, {14: 0})
        for r in rows:
            if r["hour"] == 14 and r["date"] == date(2026, 12, 5):
                r["outage_minutes"] = 60
        result = forecast_energy(rows)
        hour14 = next(h for h in result.hours if h.hour == 14)
        # Exponential smoothing: above the plain mean (12), below 60.
        self.assertGreater(hour14.outage_minutes, 12)
        self.assertLess(hour14.outage_minutes, 60)

    def test_energy_and_cost_forecast(self):
        result = forecast_energy(
            make_rows(10, {}, kwh_per_day=[6.0, 8.0]), tariff_per_kwh=35)
        self.assertIsNotNone(result.forecast_kwh)
        self.assertLessEqual(result.kwh_low, result.forecast_kwh)
        self.assertLessEqual(result.forecast_kwh, result.kwh_high)
        self.assertAlmostEqual(result.forecast_cost,
                               result.forecast_kwh * 35, delta=0.5)

    def test_no_kwh_no_cost_claim(self):
        result = forecast_energy(make_rows(10, {14: 30}), tariff_per_kwh=35)
        self.assertIsNone(result.forecast_kwh)
        self.assertIsNone(result.forecast_cost)

    def test_forecast_date_is_day_after_log(self):
        result = forecast_energy(make_rows(3, {}))
        self.assertEqual(result.forecast_date, "2026-12-04")

    def test_no_official_schedule_claim(self):
        result = forecast_energy(make_rows(10, {14: 30}))
        self.assertIn("not an official utility schedule", result.disclaimer)

    def test_empty_rows_rejected(self):
        with self.assertRaises(ValueError):
            forecast_energy([])

    def test_negative_tariff_rejected(self):
        with self.assertRaises(ValueError):
            forecast_energy(make_rows(3, {}), tariff_per_kwh=-1)


class LoadEnergyCsvTests(unittest.TestCase):
    def _write(self, text):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False)
        handle.write(text)
        handle.close()
        return handle.name

    def test_loads_with_optional_kwh(self):
        path = self._write(
            "date,hour,outage_minutes,kwh\n2026-12-01,14,55,0.4\n"
            "2026-12-01,15,0,\n")
        rows = load_energy_csv(path)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[1]["kwh"])

    def test_bad_header_rejected(self):
        with self.assertRaises(ValueError):
            load_energy_csv(self._write("day,hour\n2026-12-01,14\n"))

    def test_out_of_range_values_rejected(self):
        with self.assertRaises(ValueError):
            load_energy_csv(self._write(
                "date,hour,outage_minutes\n2026-12-01,25,10\n"))
        with self.assertRaises(ValueError):
            load_energy_csv(self._write(
                "date,hour,outage_minutes\n2026-12-01,14,90\n"))


if __name__ == "__main__":
    unittest.main()
