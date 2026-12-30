"""Misinformation claim-check helper: pause-and-verify, never a verdict.

Viral claims spread faster than corrections, and students often share a
post before checking its evidence. This module does **not** decide whether
a claim is correct. It scores the *style* of a piece of text for signals
that commonly travel with unverified posts (sensational wording, absolute
claims, emotional loading, urgency pressure, anonymous authority and a
missing source), explains which signals fired, and turns them into
concrete verification prompts.

The scorer is a Bernoulli Naive Bayes classifier implemented from scratch
(Laplace smoothing, log-space scoring) over those style signals. It is
trained on a small, clearly labelled synthetic example set bundled below,
or on a labelled CSV the user supplies locally. A high score means "this
reads like the higher-risk examples, so verify before sharing"; a sourced,
neutrally worded post can still be wrong, and a sensational post can still
turn out to be right. Only checking the evidence settles that.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

DISCLAIMER = (
    "Style check only: this score does not decide whether the claim is "
    "correct. It flags wording patterns that often travel with unverified "
    "posts so you can pause and check the evidence before sharing."
)

HIGHER = "higher_risk_style"
LOWER = "lower_risk_style"

_SENSATIONAL = (
    "shocking", "secret", "secrets", "banned", "miracle", "exposed",
    "unbelievable", "incredible", "mind-blowing", "sensational", "hidden",
    "cover-up", "coverup", "suppressed", "censored", "deleted soon",
    "you won't believe", "wake up", "dhamaka", "hairan kun",
)
_ABSOLUTE = (
    "always", "never", "everyone", "everybody", "nobody", "no one",
    "all of them", "100%", "guaranteed", "proven fact", "undeniable",
    "without exception", "every single", "completely safe", "zero risk",
    "hamesha", "kabhi nahi",
)
_EMOTIONAL = (
    "terrifying", "disgusting", "shameful", "outrageous", "furious",
    "panic", "fear", "angry", "hatred", "stupid", "idiots", "corrupt",
    "traitor", "traitors", "destroying", "dangerous", "deadly",
    "sharamnaak", "gussa",
)
_URGENCY = (
    "share before", "forward to everyone", "forward this", "share this now",
    "act now", "before it is too late", "before it's too late",
    "before they delete", "share urgently", "send to all", "viral karo",
    "aagay bhejo", "share karen", "share karein",
)
_ANONYMOUS_AUTHORITY = (
    "they don't want you to know", "they dont want you to know",
    "insiders say", "sources say", "experts say", "a doctor said",
    "scientists have proven", "research proves", "studies show",
    "it is said", "people are saying", "viral reports", "unconfirmed reports",
)
_SOURCE_MARKERS = (
    "according to", "source:", "sources:", "published in", "reported by",
    "press release", "official statement", "data from", "survey by",
)

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(20\d{2}|19\d{2})\b|\b(january|february|march|april|may|june|july|"
    r"august|september|october|november|december)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|percent|million|billion|crore|lakh)")


@dataclass(frozen=True)
class Signal:
    """One style signal that fired, with the evidence that triggered it."""

    name: str
    evidence: str
    prompt: str


@dataclass(frozen=True)
class ClaimCheckResult:
    risk_score: float          # posterior for the higher-risk style, in [0, 1]
    band: str                  # "low" | "moderate" | "high"
    signals: tuple[Signal, ...]
    prompts: tuple[str, ...]
    training_examples: int
    disclaimer: str = DISCLAIMER


def _matches(text_lower: str, phrases: tuple[str, ...]) -> list[str]:
    return [phrase for phrase in phrases if phrase in text_lower]


def extract_signals(text: str) -> tuple[Signal, ...]:
    """Return every style signal present in *text*, with its evidence."""
    if not text or not text.strip():
        raise ValueError("claim text is empty")
    lower = text.lower()
    signals: list[Signal] = []

    def add(name: str, found: list[str], prompt: str) -> None:
        if found:
            signals.append(Signal(name, ", ".join(found[:4]), prompt))

    add("sensational_wording", _matches(lower, _SENSATIONAL),
        "Sensational wording is doing persuasion work. Find the original "
        "report and read what it actually says, without the headline spin.")
    add("absolute_claims", _matches(lower, _ABSOLUTE),
        "Absolute claims (always/never/everyone) rarely survive checking. "
        "Look for exceptions and for how the claim was measured.")
    add("emotional_loading", _matches(lower, _EMOTIONAL),
        "Strong emotional wording pushes sharing before thinking. Pause, "
        "then check the claim with the emotion removed.")
    add("urgency_pressure", _matches(lower, _URGENCY),
        "Urgency to forward is a pressure tactic. Nothing needs sharing "
        "before it is checked; verify first, share later if it holds up.")
    add("anonymous_authority", _matches(lower, _ANONYMOUS_AUTHORITY),
        "Authority is claimed without a name. Ask: which person, study or "
        "institution, exactly, and where can it be read?")

    has_source = bool(_URL_RE.search(text)) or bool(_matches(lower, _SOURCE_MARKERS))
    if not has_source:
        signals.append(Signal(
            "missing_source", "no link or named source in the text",
            "No source is named. Search the exact claim wording and see "
            "whether any identifiable outlet or institution reports it."))
    numbers = _NUMBER_RE.findall(text)
    if numbers and not has_source:
        signals.append(Signal(
            "numbers_without_source", ", ".join(numbers[:3]),
            "Numbers are quoted with no source. Find where the figure came "
            "from, what it counted, and over what period."))
    if "!!" in text or "??" in text or text.count("!") >= 3:
        signals.append(Signal(
            "excessive_punctuation", "repeated ! or ? punctuation",
            "Heavy punctuation is a style marker of forwarded posts. "
            "Treat the post as unverified until a source is found."))
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 20:
        caps_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
        if caps_ratio > 0.35:
            signals.append(Signal(
                "excessive_caps", f"{caps_ratio:.0%} of letters are capitals",
                "Shouting in capitals substitutes for evidence. Check the "
                "claim in a calmly written source."))
    if not _DATE_RE.search(text):
        signals.append(Signal(
            "no_date_given", "no date or year in the text",
            "No date is given. Old photos and posts recirculate as new; "
            "check when this first appeared."))
    return tuple(signals)


# Every signal name the extractor can produce; the Naive Bayes feature
# vector is presence/absence over exactly this set.
FEATURES = (
    "sensational_wording", "absolute_claims", "emotional_loading",
    "urgency_pressure", "anonymous_authority", "missing_source",
    "numbers_without_source", "excessive_punctuation", "excessive_caps",
    "no_date_given",
)

# Small synthetic training set, hand-written for this project and labelled
# by writing style only. These are illustrative examples, not real posts
# and not evidence about any real claim.
SYNTHETIC_TRAINING: tuple[tuple[str, str], ...] = (
    ("SHOCKING secret they don't want you to know!! Share before they delete "
     "this, everyone must see it, 100% guaranteed!!", HIGHER),
    ("Miracle cure exposed! Doctors are furious, forward to everyone now "
     "before it is too late!!!", HIGHER),
    ("Unbelievable! This banned video proves they are destroying us, "
     "wake up people, share urgently!!", HIGHER),
    ("Insiders say a terrifying plan is hidden from you. Nobody is safe, "
     "send to all your contacts immediately!!", HIGHER),
    ("Experts say this secret trick always works and never fails. "
     "Guaranteed results, act now!!", HIGHER),
    ("Disgusting betrayal by corrupt traitors!! They don't want you to know "
     "the shocking truth, viral karo!!", HIGHER),
    ("A doctor said this miracle drink cures everything completely safe "
     "zero risk, forward this to everyone!!!", HIGHER),
    ("BREAKING hidden cover-up exposed, 90 percent of people are being "
     "fooled and nobody talks about it!! Share this now!", HIGHER),
    ("Shameful and outrageous!! Sources say the deadly secret is censored, "
     "share before it is deleted!!", HIGHER),
    ("You won't believe what they suppressed! Panic is spreading, "
     "every single person must forward this!!!", HIGHER),
    ("According to the Pakistan Bureau of Statistics report published in "
     "2025, wheat production rose by 4 percent. Source: https://example.org",
     LOWER),
    ("The university announced on 12 March 2026 that classes will move "
     "online during the heatwave, reported by the campus notice board.",
     LOWER),
    ("A study published in a peer-reviewed journal in 2024 measured "
     "classroom temperatures in 40 schools; data from the authors is "
     "linked in the paper.", LOWER),
    ("According to the meteorological department statement of June 2026, "
     "rainfall this month was above the seasonal average in northern "
     "districts.", LOWER),
    ("The city council minutes from January 2026 record a vote to repair "
     "the water pipeline, with the budget listed in the official statement.",
     LOWER),
    ("Researchers reported by the university press release surveyed 800 "
     "students in 2025 about study habits and published the questionnaire.",
     LOWER),
    ("According to the health department data from 2026, vaccination "
     "centres in the district will open on weekdays; the schedule is at "
     "https://example.org", LOWER),
    ("The exam board notice dated February 2026 lists the revised "
     "timetable and the subjects affected, source: board website.", LOWER),
    ("A 2023 survey by the statistics office estimated household internet "
     "access, and the report explains its sampling method and margin of "
     "error.", LOWER),
    ("According to the railway timetable published in December 2025, the "
     "evening train departs thirty minutes later on Fridays.", LOWER),
)


class NaiveBayesStyleClassifier:
    """Bernoulli Naive Bayes over style-signal presence, from scratch."""

    def __init__(self) -> None:
        self._class_counts: dict[str, int] = {HIGHER: 0, LOWER: 0}
        self._feature_counts: dict[str, dict[str, int]] = {
            HIGHER: dict.fromkeys(FEATURES, 0),
            LOWER: dict.fromkeys(FEATURES, 0),
        }
        self.training_examples = 0

    def train(self, examples: list[tuple[str, str]]) -> None:
        labels = {label for _, label in examples}
        if labels != {HIGHER, LOWER}:
            raise ValueError(
                "training data needs examples of both styles: "
                f"{HIGHER} and {LOWER}")
        for text, label in examples:
            present = {signal.name for signal in extract_signals(text)}
            self._class_counts[label] += 1
            for feature in present:
                self._feature_counts[label][feature] += 1
        self.training_examples = len(examples)

    def risk_score(self, text: str) -> float:
        """Posterior probability of the higher-risk style, in [0, 1]."""
        if self.training_examples == 0:
            raise ValueError("classifier has not been trained")
        present = {signal.name for signal in extract_signals(text)}
        log_scores: dict[str, float] = {}
        for label in (HIGHER, LOWER):
            total = self._class_counts[label]
            score = math.log(total / self.training_examples)
            for feature in FEATURES:
                # Laplace smoothing keeps unseen combinations finite.
                probability = (self._feature_counts[label][feature] + 1) / (total + 2)
                score += math.log(probability if feature in present
                                  else 1.0 - probability)
            log_scores[label] = score
        highest = max(log_scores.values())
        weights = {label: math.exp(value - highest)
                   for label, value in log_scores.items()}
        return weights[HIGHER] / (weights[HIGHER] + weights[LOWER])


def load_training_csv(path: str | Path) -> list[tuple[str, str]]:
    """Load user-labelled examples: CSV with header ``text,label``.

    Labels must be ``higher_risk_style`` or ``lower_risk_style``. The file
    stays on the user's machine; nothing is uploaded anywhere.
    """
    examples: list[tuple[str, str]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"text", "label"} <= set(reader.fieldnames):
            raise ValueError("training CSV needs a header row: text,label")
        for row_number, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            if not text and not label:
                continue
            if label not in (HIGHER, LOWER):
                raise ValueError(
                    f"row {row_number}: label must be {HIGHER} or {LOWER}")
            if not text:
                raise ValueError(f"row {row_number}: text is empty")
            examples.append((text, label))
    if len(examples) < 4:
        raise ValueError("training CSV needs at least 4 labelled examples")
    return examples


def check_claim(
    text: str,
    training: list[tuple[str, str]] | None = None,
) -> ClaimCheckResult:
    """Score *text* for higher-risk style signals and build verify prompts."""
    signals = extract_signals(text)
    classifier = NaiveBayesStyleClassifier()
    classifier.train(list(training) if training is not None
                     else list(SYNTHETIC_TRAINING))
    # Cap the reported score: with a small training set the raw posterior
    # saturates at 0/1, which would claim a certainty the data cannot
    # support. The band, not the third decimal, is the usable output.
    score = min(0.99, max(0.01, classifier.risk_score(text)))
    band = "high" if score >= 0.75 else "moderate" if score >= 0.4 else "low"
    prompts = [signal.prompt for signal in signals]
    prompts.append(
        "Search the claim's exact wording in quotes, check the date and "
        "the original author, and look for the same report from an "
        "identifiable source before sharing.")
    # Keep prompt order stable and duplicate-free.
    unique_prompts = tuple(dict.fromkeys(prompts))
    return ClaimCheckResult(
        risk_score=score,
        band=band,
        signals=signals,
        prompts=unique_prompts,
        training_examples=classifier.training_examples,
    )
