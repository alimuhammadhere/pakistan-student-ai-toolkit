import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pakistan_student_ai_toolkit.summarizer import (  # noqa: E402
    content_tokens,
    estimate_reading_time_minutes,
    extract_keywords,
    split_sentences,
    summarize,
    tokenize,
)

ENGLISH_NOTES = (
    "Photosynthesis converts sunlight, water and carbon dioxide into glucose. "
    "Chlorophyll absorbs sunlight and drives photosynthesis inside the leaf. "
    "The oxygen released by photosynthesis comes from split water molecules. "
    "Glucose stores the chemical energy captured during photosynthesis. "
    "My bus was late on Monday morning. "
    "Crop yield depends on how efficiently leaves perform photosynthesis."
)

ROMAN_URDU_NOTES = (
    "Pani ki kami shehar mein aik bara masla hai. "
    "Garmi mein pani ki demand barh jati hai. "
    "Hostel ke students ko pani bachana chahiye. "
    "Barish ka pani store karne se kharcha kam hota hai."
)


class TokenizeTests(unittest.TestCase):
    def test_tokenize_lowercases_and_strips_punctuation(self):
        self.assertEqual(tokenize("Hello, World! 123"), ["hello", "world"])

    def test_content_tokens_remove_english_stopwords(self):
        self.assertEqual(content_tokens("The cat is on the mat"), ["cat", "mat"])

    def test_content_tokens_remove_roman_urdu_stopwords(self):
        tokens = content_tokens("Pani ki kami hai aur masla bara hai")
        self.assertIn("pani", tokens)
        self.assertIn("kami", tokens)
        self.assertNotIn("ki", tokens)
        self.assertNotIn("hai", tokens)
        self.assertNotIn("aur", tokens)


class SplitSentencesTests(unittest.TestCase):
    def test_splits_on_sentence_punctuation(self):
        self.assertEqual(
            split_sentences("One sentence. Another one! A third?"),
            ["One sentence.", "Another one!", "A third?"],
        )

    def test_markdown_syntax_is_stripped(self):
        text = "# Heading\n\n- **Bold** point about glaciers.\n- Second point here."
        sentences = split_sentences(text)
        self.assertTrue(all("*" not in s and "#" not in s for s in sentences))

    def test_duplicate_sentences_are_removed(self):
        self.assertEqual(
            split_sentences("Same line here. Same line here."),
            ["Same line here."],
        )


class SummarizeTests(unittest.TestCase):
    def test_summary_respects_max_sentences(self):
        result = summarize(ENGLISH_NOTES, max_sentences=2)
        self.assertEqual(len(result.sentences), 2)

    def test_summary_sentences_keep_original_order(self):
        result = summarize(ENGLISH_NOTES, max_sentences=3)
        original = split_sentences(ENGLISH_NOTES)
        indexes = [original.index(sentence) for sentence in result.sentences]
        self.assertEqual(indexes, sorted(indexes))

    def test_off_topic_sentence_is_not_preferred(self):
        result = summarize(ENGLISH_NOTES, max_sentences=3)
        self.assertNotIn("My bus was late on Monday morning.", result.sentences)

    def test_keywords_include_main_topic(self):
        result = summarize(ENGLISH_NOTES, max_sentences=2)
        self.assertIn("photosynthesis", result.keywords)

    def test_extract_keywords_limit(self):
        self.assertLessEqual(len(extract_keywords(ENGLISH_NOTES, keyword_count=3)), 3)

    def test_short_input_returns_all_sentences(self):
        result = summarize("Only one sentence about glaciers.", max_sentences=3)
        self.assertEqual(result.sentences, ("Only one sentence about glaciers.",))
        self.assertEqual(result.sentence_count, 1)

    def test_empty_input_raises(self):
        with self.assertRaises(ValueError):
            summarize("   \n  ")

    def test_invalid_max_sentences_raises(self):
        with self.assertRaises(ValueError):
            summarize(ENGLISH_NOTES, max_sentences=0)

    def test_word_count_and_reading_time(self):
        result = summarize(ENGLISH_NOTES, max_sentences=2)
        self.assertGreater(result.word_count, 0)
        self.assertGreater(result.reading_time_minutes, 0)
        self.assertAlmostEqual(estimate_reading_time_minutes(400), 2.0)

    def test_roman_urdu_notes_summarize_with_pani_keyword(self):
        result = summarize(ROMAN_URDU_NOTES, max_sentences=2)
        self.assertEqual(len(result.sentences), 2)
        self.assertIn("pani", result.keywords)
        for stopword in ("hai", "ki", "mein", "aur"):
            self.assertNotIn(stopword, result.keywords)


if __name__ == "__main__":
    unittest.main()
