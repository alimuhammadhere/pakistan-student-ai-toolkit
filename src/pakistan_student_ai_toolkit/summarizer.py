"""Extractive study-notes summarization with TF-IDF, implemented from scratch.

No external APIs, no downloads, no third-party packages. The summarizer picks
the most informative sentences from the student's own notes and returns them
in their original order. It never invents text.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

ENGLISH_STOPWORDS = frozenset(
    """
    a an the and or but if then else when while of at by for with about into
    through after over between out against during without before under around
    among is are was were be been being have has had having do does did doing
    would should could ought i you he she it we they them his her its our
    their this that these those am as so than too very can will just not no
    on in to from up down off again further once here there all any both each
    few more most other some such only own same s t don should now why how
    what where which who whom whose because therefore however thus hence
    """.split()
)

# Common Roman Urdu function words. Content words (kitab, pani, bijli, ...)
# are deliberately not listed, so they can still rank as keywords.
ROMAN_URDU_STOPWORDS = frozenset(
    """
    hai hain tha thi thay ho hota hoti hotay hoga hogi ka ki ke ko mein me
    aur ya se par bhi nahi na kar karke karna liye wala wali walay ye yeh
    wo woh is us inn unn aik ek hi jab tab agar magar lekin kyun kya kaise
    kaisa kaisi kab kahan kaun kis jiss jisse apna apni apne mera meri mere
    tumhara tumhari hamara hamari unka unki inka inki raha rahi rahe gaya
    gayi gaye aaya aayi aaye bohat boht zyada kam phir abhi tak sirf matlab
    yani jaise jaisay waisa waisi hua hui hue chahiye chahye sakta sakti
    saktay raha tha jata jati jatay karne hone dena lena dono har kuch koi
    tarah baad pehle upar neeche andar bahar saath bina baghair taraf
    darmiyan mutabiq wala wali walay
    """.split()
)

STOPWORDS = ENGLISH_STOPWORDS | ROMAN_URDU_STOPWORDS

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass(frozen=True)
class SummaryResult:
    """Result of summarizing a piece of text."""

    sentences: tuple[str, ...]
    keywords: tuple[str, ...]
    word_count: int
    sentence_count: int
    reading_time_minutes: float


def clean_markdown(text: str) -> str:
    """Strip light Markdown syntax so notes in .md files summarize cleanly."""
    cleaned_lines: list[str] = []
    in_code_fence = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence or not line:
            continue
        if re.match(r"^#{1,6}\s+", line):
            continue  # headings are titles, not summary content
        line = re.sub(r"^>\s?", "", line)  # blockquotes
        line = re.sub(r"^[-*+]\s+", "", line)  # bullet lists
        line = re.sub(r"^\d+[.)]\s+", "", line)  # numbered lists
        line = _MARKDOWN_LINK_RE.sub(r"\1", line)
        line = line.replace("**", "").replace("__", "").replace("`", "")
        cleaned_lines.append(line)
    return " ".join(cleaned_lines)


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences, dropping duplicates and fragments."""
    cleaned = clean_markdown(text)
    if not cleaned:
        return []
    parts = _SENTENCE_SPLIT_RE.split(cleaned)
    sentences: list[str] = []
    seen: set[str] = set()
    for part in parts:
        sentence = part.strip()
        if not sentence:
            continue
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        sentences.append(sentence)
    return sentences


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, punctuation and numbers removed."""
    return [token.lower() for token in _TOKEN_RE.findall(text)]


def content_tokens(text: str) -> list[str]:
    """Tokens with English and Roman Urdu stopwords removed."""
    return [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2]


def _inverse_document_frequencies(documents: list[list[str]]) -> dict[str, float]:
    total = len(documents)
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    return {
        term: math.log((1 + total) / (1 + frequency)) + 1.0
        for term, frequency in document_frequency.items()
    }


def _tfidf_scores(documents: list[list[str]]) -> list[dict[str, float]]:
    idf = _inverse_document_frequencies(documents)
    scored: list[dict[str, float]] = []
    for document in documents:
        if not document:
            scored.append({})
            continue
        counts = Counter(document)
        scored.append(
            {
                term: (count / len(document)) * idf[term]
                for term, count in counts.items()
            }
        )
    return scored


def extract_keywords(text: str, keyword_count: int = 8) -> tuple[str, ...]:
    """Top keywords by document frequency weighted with IDF.

    Counting how often a term appears across the whole notes, weighted by
    IDF, keeps repeated topic words ahead of one-off rare words.
    """
    if keyword_count <= 0:
        raise ValueError("keyword_count must be positive")
    sentences = split_sentences(text)
    documents = [content_tokens(sentence) for sentence in sentences]
    idf = _inverse_document_frequencies(documents)
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(document)
    totals = {term: count * idf[term] for term, count in counts.items()}
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    return tuple(term for term, _score in ranked[:keyword_count])


def _centroid_scores(documents: list[list[str]]) -> list[float]:
    """Cosine similarity of each sentence TF-IDF vector to the document centroid.

    Sentences closest to the overall topic of the notes score highest, so an
    off-topic sentence full of rare words does not win just because its words
    have high IDF.
    """
    vectors = _tfidf_scores(documents)
    # Build the centroid from topic terms that recur across sentences. Using
    # every term would let a lone off-topic sentence pull the centroid toward
    # itself and score highly for matching its own rare words.
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    topic_terms = {term for term, frequency in document_frequency.items() if frequency >= 2}
    centroid: Counter[str] = Counter()
    for vector in vectors:
        for term, value in vector.items():
            if not topic_terms or term in topic_terms:
                centroid[term] += value
    if vectors:
        for term in centroid:
            centroid[term] /= len(vectors)
    centroid_norm = math.sqrt(sum(value * value for value in centroid.values()))
    scores: list[float] = []
    for vector in vectors:
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm == 0 or centroid_norm == 0:
            scores.append(0.0)
            continue
        dot = sum(value * centroid.get(term, 0.0) for term, value in vector.items())
        scores.append(dot / (norm * centroid_norm))
    return scores


def estimate_reading_time_minutes(word_count: int, words_per_minute: int = 200) -> float:
    """Reading-time estimate for study notes at a conservative pace."""
    if word_count < 0:
        raise ValueError("word_count cannot be negative")
    if words_per_minute <= 0:
        raise ValueError("words_per_minute must be positive")
    return word_count / words_per_minute


def summarize(
    text: str,
    max_sentences: int = 3,
    keyword_count: int = 8,
) -> SummaryResult:
    """Summarize notes extractively.

    Each sentence becomes a TF-IDF vector over its content words and is
    scored by cosine similarity to the centroid (average vector) of all
    sentences, so sentences closest to the overall topic win. The winning
    sentences are returned in their original order.
    """
    if max_sentences <= 0:
        raise ValueError("max_sentences must be positive")
    if keyword_count <= 0:
        raise ValueError("keyword_count must be positive")

    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("No readable text found. Provide notes with at least one sentence.")

    documents = [content_tokens(sentence) for sentence in sentences]
    word_count = sum(len(tokenize(sentence)) for sentence in sentences)

    if len(sentences) <= max_sentences:
        chosen_indexes = list(range(len(sentences)))
    else:
        sentence_scores = _centroid_scores(documents)
        ranked_indexes = sorted(
            range(len(sentences)),
            key=lambda index: (-sentence_scores[index], index),
        )
        chosen_indexes = sorted(ranked_indexes[:max_sentences])

    return SummaryResult(
        sentences=tuple(sentences[index] for index in chosen_indexes),
        keywords=extract_keywords(text, keyword_count=keyword_count),
        word_count=word_count,
        sentence_count=len(sentences),
        reading_time_minutes=estimate_reading_time_minutes(word_count),
    )
