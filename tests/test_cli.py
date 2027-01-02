import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.cli import main  # noqa: E402

NOTES = (
    "Glaciers store fresh water for rivers in Gilgit-Baltistan. "
    "Melt water from glaciers feeds the Hunza river in summer. "
    "Warmer summers increase glacier melt and river flow. "
    "Students study glaciers to understand water supply."
)


class CliTests(unittest.TestCase):
    def test_stdin_text_output(self):
        stdout = io.StringIO()
        with patch("sys.stdin", io.StringIO(NOTES)), redirect_stdout(stdout):
            exit_code = main(["--sentences", "2"])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Summary:", output)
        self.assertIn("Keywords:", output)
        self.assertIn("glaciers", output.lower())

    def test_stdin_json_output(self):
        stdout = io.StringIO()
        with patch("sys.stdin", io.StringIO(NOTES)), redirect_stdout(stdout):
            exit_code = main(["--sentences", "2", "--format", "json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(payload["summary"]), 2)
        self.assertIn("keywords", payload)
        self.assertGreater(payload["word_count"], 0)

    def test_empty_stdin_is_friendly_error(self):
        stderr = io.StringIO()
        with patch("sys.stdin", io.StringIO("   ")), redirect_stderr(stderr):
            exit_code = main([])
        self.assertEqual(exit_code, 2)
        self.assertIn("Error:", stderr.getvalue())

    def test_missing_file_is_friendly_error(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = main(["does-not-exist-notes.txt"])
        self.assertEqual(exit_code, 2)
        self.assertIn("Error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()


class GradeCliTests(unittest.TestCase):
    def test_grade_text_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([
                "grade", "--scores", "82,76,71,64",
                "--weights", "10,10,15,25", "--target", "75",
            ])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Warning level:", output)
        self.assertIn("Trend:", output)
        self.assertIn("To reach 75%:", output)

    def test_grade_json_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([
                "grade", "--scores", "60,70,80",
                "--weights", "10,10,10", "--format", "json",
            ])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["status"], "ok")
        self.assertGreater(payload["slope_per_assessment"], 0)

    def test_grade_not_enough_data_is_explicit(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([
                "grade", "--scores", "55,50", "--weights", "20,20",
            ])
        self.assertEqual(exit_code, 0)
        self.assertIn("not enough data", stdout.getvalue())

    def test_grade_bad_input_is_friendly_error(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = main(["grade", "--scores", "82,76", "--weights", "10"])
        self.assertEqual(exit_code, 2)
        self.assertIn("Error:", stderr.getvalue())


class ClaimCliTests(unittest.TestCase):
    def test_claim_text_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([
                "claim", "--text",
                "SHOCKING secret!! Share before they delete this, "
                "100% guaranteed, forward to everyone!!!",
            ])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Style risk:", output)
        self.assertIn("(high)", output)
        self.assertIn("sensational_wording", output)
        self.assertIn("does not decide", output)

    def test_claim_json_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main([
                "claim", "--text",
                "According to the June 2026 statement, source: "
                "https://example.org",
                "--format", "json",
            ])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["band"], "low")
        self.assertIn("verification_prompts", payload)
        self.assertNotIn("verdict", payload)

    def test_claim_empty_is_friendly_error(self):
        stderr = io.StringIO()
        with patch("sys.stdin", io.StringIO("  ")), redirect_stderr(stderr):
            exit_code = main(["claim"])
        self.assertEqual(exit_code, 2)
        self.assertIn("Error:", stderr.getvalue())


class EnergyCliTests(unittest.TestCase):
    def _csv(self):
        import tempfile
        rows = ["date,hour,outage_minutes,kwh"]
        for d in range(1, 11):
            for h in range(24):
                rows.append(f"2026-12-{d:02d},{h},{55 if h == 14 else 0},0.3")
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False)
        handle.write("\n".join(rows))
        handle.close()
        return handle.name

    def test_energy_text_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(["energy", "--csv", self._csv(),
                              "--tariff", "35"])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("14:00", output)
        self.assertIn("not an official utility schedule", output)

    def test_energy_json_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(["energy", "--csv", self._csv(),
                              "--format", "json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["confidence"], "medium")
        self.assertEqual(payload["riskiest_hours"][0], 14)


class DisasterCliTests(unittest.TestCase):
    def test_disaster_text_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(["disaster", "--hazard", "flood",
                              "--people", "4", "--elderly", "1",
                              "--ground-floor", "--supplies", "torch"])
        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Clean drinking water", output)
        self.assertIn("Already covered", output)
        self.assertIn("not a live alert", output)

    def test_disaster_json_output(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = main(["disaster", "--hazard", "heat",
                              "--people", "3", "--elderly", "1",
                              "--format", "json"])
        payload = json.loads(stdout.getvalue())
        self.assertEqual(exit_code, 0)
        self.assertEqual(payload["hazard"], "heat")
        self.assertTrue(all(i["reason"]
                            for i in payload["priority_items"]))

    def test_disaster_unknown_supply_is_friendly_error(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            exit_code = main(["disaster", "--hazard", "flood",
                              "--supplies", "jetpack"])
        self.assertEqual(exit_code, 2)
        self.assertIn("unknown supply", stderr.getvalue())
