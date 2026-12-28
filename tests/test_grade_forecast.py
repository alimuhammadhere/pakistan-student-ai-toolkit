import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.grade_forecast import (  # noqa: E402
    Assessment,
    forecast_grade,
    linear_regression,
    load_scores_csv,
    parse_scores,
    required_average,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make(scores, weights):
    return [Assessment(score=s, weight=w) for s, w in zip(scores, weights)]


class LinearRegressionTests(unittest.TestCase):
    def test_known_linear_fixture_recovers_trend(self):
        # y = 90 - 5x exactly.
        slope, intercept, r_squared = linear_regression(
            [0, 1, 2, 3], [90, 85, 80, 75])
        self.assertAlmostEqual(slope, -5.0)
        self.assertAlmostEqual(intercept, 90.0)
        self.assertAlmostEqual(r_squared, 1.0)

    def test_flat_scores_have_zero_slope_and_perfect_fit(self):
        slope, intercept, r_squared = linear_regression([0, 1, 2], [70, 70, 70])
        self.assertAlmostEqual(slope, 0.0)
        self.assertAlmostEqual(intercept, 70.0)
        self.assertAlmostEqual(r_squared, 1.0)

    def test_regression_rejects_too_few_points(self):
        with self.assertRaises(ValueError):
            linear_regression([0], [80])


class RequiredAverageTests(unittest.TestCase):
    def test_hand_checked_case(self):
        # Banked 32 points, 60% of the course left, target 80:
        # need (80 - 32) / 60 * 100 = 80% on the rest.
        self.assertAlmostEqual(required_average(32, 60, 80), 80.0)

    def test_no_remaining_work_returns_none(self):
        self.assertIsNone(required_average(75, 0, 80))


class ForecastTests(unittest.TestCase):
    def test_falling_trend_forecast_and_warning(self):
        result = forecast_grade(
            make([82, 76, 71, 64], [10, 10, 15, 25]), target=75)
        self.assertEqual(result.status, "ok")
        self.assertLess(result.slope_per_assessment, 0)
        self.assertLess(result.next_score_forecast, 64)
        # Earned: 8.2 + 7.6 + 10.65 + 16 = 42.45; remaining 40%.
        self.assertAlmostEqual(result.earned_points, 42.45)
        self.assertAlmostEqual(result.required_average, (75 - 42.45) / 40 * 100)
        self.assertEqual(result.target_state, "reachable")
        self.assertIn(result.warning, {"watch", "at-risk"})
        self.assertLessEqual(result.forecast_low, result.next_score_forecast)
        self.assertGreaterEqual(result.forecast_high, result.next_score_forecast)

    def test_rising_trend_is_on_track(self):
        result = forecast_grade(
            make([60, 70, 80, 90], [10, 10, 10, 10]), target=70)
        self.assertGreater(result.slope_per_assessment, 0)
        self.assertEqual(result.warning, "on-track")
        self.assertGreaterEqual(result.projected_final, 70)

    def test_fewer_than_three_scores_refuses_forecast(self):
        result = forecast_grade(make([55, 50], [20, 20]), target=70)
        self.assertEqual(result.status, "not-enough-data")
        self.assertIsNone(result.slope_per_assessment)
        self.assertIsNone(result.next_score_forecast)
        self.assertIsNone(result.projected_final)
        # Exact arithmetic is still reported and labelled as such.
        self.assertIsNotNone(result.required_average)
        self.assertIn("no trend forecast", result.explanation)

    def test_impossible_target_reports_max_possible(self):
        # Banked 30 points with only 20% left: max final is 50.
        result = forecast_grade(
            make([40, 35, 38], [30, 25, 25]), target=80)
        self.assertEqual(result.target_state, "impossible")
        self.assertGreater(result.required_average, 100)
        self.assertAlmostEqual(
            result.max_possible_final, result.earned_points + 20)
        self.assertEqual(result.warning, "at-risk")
        self.assertIn("no longer reachable", result.explanation)

    def test_secured_target(self):
        # 90% on 80% of the course banks 72 points; target 70 is safe.
        result = forecast_grade(
            make([90, 90, 90], [30, 25, 25]), target=70)
        self.assertEqual(result.target_state, "secured")
        self.assertLessEqual(result.required_average, 0)
        self.assertEqual(result.warning, "on-track")

    def test_course_over_is_decided(self):
        result = forecast_grade(
            make([80, 85, 90], [30, 30, 40]), target=70)
        self.assertEqual(result.target_state, "decided")
        self.assertIsNone(result.required_average)
        self.assertAlmostEqual(result.projected_final, result.earned_points)

    def test_forecast_is_clipped_to_0_100(self):
        result = forecast_grade(
            make([95, 98, 100], [10, 10, 10]), target=90)
        self.assertLessEqual(result.next_score_forecast, 100)
        self.assertLessEqual(result.forecast_high, 100)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            forecast_grade([], target=70)
        with self.assertRaises(ValueError):
            forecast_grade(make([101], [10]), target=70)
        with self.assertRaises(ValueError):
            forecast_grade(make([80, 80], [60, 60]), target=70)
        with self.assertRaises(ValueError):
            forecast_grade(make([80], [10]), target=0)
        with self.assertRaises(ValueError):
            forecast_grade(make([80], [0]), target=70)


class InputParsingTests(unittest.TestCase):
    def test_parse_scores_with_weights(self):
        items = parse_scores("82,76,71", "10,10,15")
        self.assertEqual([i.score for i in items], [82, 76, 71])
        self.assertEqual([i.weight for i in items], [10, 10, 15])

    def test_parse_scores_rejects_mismatched_weights(self):
        with self.assertRaises(ValueError):
            parse_scores("82,76", "10")

    def test_example_csv_loads(self):
        items = load_scores_csv(EXAMPLES / "grade-scores-example.csv")
        self.assertEqual(len(items), 4)
        self.assertEqual(items[0].score, 82)


if __name__ == "__main__":
    unittest.main()
