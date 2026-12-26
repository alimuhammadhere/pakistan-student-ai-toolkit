import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.cli import main  # noqa: E402
from pakistan_student_ai_toolkit.deadline_risk import (  # noqa: E402
    FEATURE_NAMES,
    DeadlineExample,
    LogisticRegression,
    load_history_csv,
    predict_deadline_risk,
)

# Clearly-labelled synthetic fixtures: on-time work starts early and is
# mostly done; late work starts at the last minute with little done.
HISTORY = [
    DeadlineExample(7, 4, 20, 0, False),
    DeadlineExample(6, 3, 50, 0, False),
    DeadlineExample(5, 6, 30, 1, False),
    DeadlineExample(4, 4, 60, 0, False),
    DeadlineExample(3, 5, 40, 1, False),
    DeadlineExample(2, 3, 80, 0, False),
    DeadlineExample(1, 2, 90, 1, False),
    DeadlineExample(7, 2, 10, 0, False),
    DeadlineExample(1, 8, 10, 3, True),
    DeadlineExample(0, 6, 20, 2, True),
    DeadlineExample(1, 10, 0, 4, True),
    DeadlineExample(2, 12, 10, 3, True),
    DeadlineExample(0, 4, 30, 2, True),
    DeadlineExample(1, 6, 10, 5, True),
    DeadlineExample(2, 8, 0, 2, True),
    DeadlineExample(0, 8, 50, 3, True),
]


class DeadlineRiskTests(unittest.TestCase):
    def test_model_separates_synthetic_high_and_low_risk(self):
        low = predict_deadline_risk(7, 3, 60, 0, history=HISTORY)
        high = predict_deadline_risk(0, 10, 5, 4, history=HISTORY)
        self.assertEqual(low.model_used, "logistic-regression")
        self.assertLess(low.probability_late, 0.35)
        self.assertEqual(low.band, "low")
        self.assertGreater(high.probability_late, 0.65)
        self.assertEqual(high.band, "high")

    def test_probability_always_in_unit_interval(self):
        for args in [(0, 40, 0, 20), (30, 1, 100, 0), (1, 5, 50, 2)]:
            for history in (None, HISTORY):
                result = predict_deadline_risk(*args, history=history)
                self.assertGreaterEqual(result.probability_late, 0.0)
                self.assertLessEqual(result.probability_late, 1.0)

    def test_empty_history_falls_back_to_stated_rule(self):
        result = predict_deadline_risk(1, 8, 10, 2)
        self.assertEqual(result.model_used, "rule-fallback")
        self.assertIn("transparent rule", result.explanation)
        self.assertEqual(result.band, "high")

    def test_single_class_history_falls_back(self):
        only_on_time = [row for row in HISTORY if not row.late]
        result = predict_deadline_risk(1, 8, 10, 2, history=only_on_time)
        self.assertEqual(result.model_used, "rule-fallback")

    def test_explanation_names_top_feature(self):
        result = predict_deadline_risk(0, 10, 5, 4, history=HISTORY)
        self.assertIn(result.top_feature, FEATURE_NAMES)
        self.assertTrue(result.explanation)

    def test_finished_work_is_low_risk_under_rule(self):
        result = predict_deadline_risk(0, 5, 100, 3)
        self.assertLess(result.probability_late, 0.35)
        self.assertEqual(result.top_feature, "percent_done")

    def test_invalid_inputs_raise(self):
        for args in [(-1, 5, 50, 0), (2, 0, 50, 0), (2, 5, 101, 0), (2, 5, 50, -1)]:
            with self.assertRaises(ValueError):
                predict_deadline_risk(*args)

    def test_training_is_deterministic(self):
        rows = [row.features() for row in HISTORY]
        labels = [1 if row.late else 0 for row in HISTORY]
        first = LogisticRegression().fit(rows, labels)
        second = LogisticRegression().fit(rows, labels)
        self.assertEqual(first.weights, second.weights)
        self.assertEqual(first.bias, second.bias)

    def test_example_history_csv_loads(self):
        path = (Path(__file__).resolve().parents[1]
                / "examples" / "deadline-history-example.csv")
        rows = load_history_csv(path)
        self.assertEqual(len(rows), 16)
        self.assertTrue(any(row.late for row in rows))
        self.assertTrue(any(not row.late for row in rows))


class DeadlineCliTests(unittest.TestCase):
    def test_deadline_cli_text_and_json(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["deadline", "--days-left", "1", "--estimated-hours", "8",
                         "--percent-done", "10", "--past-late", "2"])
        self.assertEqual(code, 0)
        self.assertIn("Late risk:", stdout.getvalue())
        self.assertIn("rule-fallback", stdout.getvalue())

        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["deadline", "--days-left", "7", "--estimated-hours", "3",
                         "--percent-done", "60", "--format", "json"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertIn(payload["band"], {"low", "medium", "high"})
        self.assertIn(payload["top_feature"], FEATURE_NAMES)

    def test_deadline_cli_bad_input_is_friendly_error(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            code = main(["deadline", "--days-left", "-1",
                         "--estimated-hours", "5", "--percent-done", "50"])
        self.assertEqual(code, 2)
        self.assertIn("Error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
