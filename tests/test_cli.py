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
