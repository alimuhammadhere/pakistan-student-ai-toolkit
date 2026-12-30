import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.claim_check import (  # noqa: E402
    DISCLAIMER,
    HIGHER,
    LOWER,
    NaiveBayesStyleClassifier,
    check_claim,
    extract_signals,
    load_training_csv,
)

SENSATIONAL = (
    "SHOCKING secret they don't want you to know!! Share before they "
    "delete this, 100% guaranteed, forward to everyone!!!"
)
SOURCED = (
    "According to the meteorological department statement of June 2026, "
    "rainfall was above the seasonal average. Source: https://example.org"
)


class ClaimCheckTests(unittest.TestCase):
    def test_sensational_scores_higher_than_sourced(self):
        self.assertGreater(check_claim(SENSATIONAL).risk_score,
                           check_claim(SOURCED).risk_score)

    def test_bands_for_fixtures(self):
        self.assertEqual(check_claim(SENSATIONAL).band, "high")
        self.assertEqual(check_claim(SOURCED).band, "low")

    def test_score_is_capped_away_from_certainty(self):
        for text in (SENSATIONAL, SOURCED):
            score = check_claim(text).risk_score
            self.assertGreaterEqual(score, 0.01)
            self.assertLessEqual(score, 0.99)

    def test_every_signal_has_evidence_and_prompt(self):
        result = check_claim(SENSATIONAL)
        self.assertTrue(result.signals)
        for signal in result.signals:
            self.assertTrue(signal.evidence)
            self.assertTrue(signal.prompt)

    def test_expected_signals_fire(self):
        names = {signal.name for signal in extract_signals(SENSATIONAL)}
        self.assertIn("sensational_wording", names)
        self.assertIn("urgency_pressure", names)
        self.assertIn("missing_source", names)
        self.assertIn("absolute_claims", names)

    def test_sourced_text_has_no_signals(self):
        self.assertEqual(extract_signals(SOURCED), ())

    def test_no_verdict_wording_anywhere(self):
        result = check_claim(SENSATIONAL)
        rendered = " ".join(
            [result.disclaimer, result.band]
            + [signal.prompt for signal in result.signals]
            + list(result.prompts)).lower()
        for verdict in ("is true", "is false", "verdict", "fake news",
                        "debunked", "confirmed true"):
            self.assertNotIn(verdict, rendered)

    def test_disclaimer_states_style_only(self):
        self.assertIn("does not decide", DISCLAIMER)

    def test_prompts_always_include_search_step(self):
        for text in (SENSATIONAL, SOURCED):
            self.assertTrue(any("exact wording" in prompt
                                for prompt in check_claim(text).prompts))

    def test_empty_text_is_an_error(self):
        with self.assertRaises(ValueError):
            check_claim("   ")

    def test_plain_local_notice_scores_low(self):
        result = check_claim("The hostel mess will serve dinner at 7pm.")
        self.assertEqual(result.band, "low")

    def test_roman_urdu_urgency_signal(self):
        names = {s.name for s in extract_signals(
            "Ye khabar viral karo, aagay bhejo sab ko!!")}
        self.assertIn("urgency_pressure", names)

    def test_caps_signal(self):
        names = {s.name for s in extract_signals(
            "THIS IS A VERY IMPORTANT MESSAGE FOR EVERY STUDENT HERE")}
        self.assertIn("excessive_caps", names)

    def test_training_needs_both_styles(self):
        classifier = NaiveBayesStyleClassifier()
        with self.assertRaises(ValueError):
            classifier.train([("Shocking secret!!", HIGHER)])

    def test_untrained_classifier_refuses(self):
        with self.assertRaises(ValueError):
            NaiveBayesStyleClassifier().risk_score(SENSATIONAL)

    def test_custom_training_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text(
                "text,label\n"
                f'"{SENSATIONAL}",{HIGHER}\n'
                f'"Miracle secret exposed, share now!!",{HIGHER}\n'
                f'"{SOURCED}",{LOWER}\n'
                f'"According to the 2026 timetable, source: notice",{LOWER}\n',
                encoding="utf-8")
            training = load_training_csv(path)
        result = check_claim(SENSATIONAL, training=training)
        self.assertEqual(result.training_examples, 4)
        self.assertEqual(result.band, "high")

    def test_training_csv_rejects_bad_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text("text,label\nhello,maybe\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_training_csv(path)

    def test_training_csv_needs_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.csv"
            path.write_text("hello,higher_risk_style\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_training_csv(path)


if __name__ == "__main__":
    unittest.main()
