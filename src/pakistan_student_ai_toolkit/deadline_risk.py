"""Deadline Risk Predictor: will this assignment be late?

Logistic regression implemented from scratch (batch gradient descent with
L2 regularisation and feature standardisation), trained only on history
the student supplies locally. With too little history it falls back to a
stated, transparent rule instead of pretending to have learned anything.

Features (all entered by the student, nothing is uploaded anywhere):
- days_left: days until the deadline (0 = due today)
- estimated_hours: total hours the work is expected to take
- percent_done: 0-100, how much is already finished
- past_late_submissions: how many past submissions were late

The model is a planning aid, not a judgement: a high score means "start
now or shrink the scope", not that the student will fail.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

FEATURE_NAMES = (
    "days_left",
    "estimated_hours",
    "percent_done",
    "past_late_submissions",
)

# Plain-English labels used in explanations.
FEATURE_LABELS = {
    "days_left": "days left before the deadline",
    "estimated_hours": "estimated hours of work",
    "percent_done": "percent already done",
    "past_late_submissions": "past late submissions",
}

# A personal history smaller than this, or with only one outcome class,
# cannot support a trained model. The rule fallback is used instead and
# the result says so.
MIN_TRAINING_ROWS = 8


@dataclass(frozen=True)
class DeadlineExample:
    """One past assignment and whether it was submitted late."""

    days_left: float
    estimated_hours: float
    percent_done: float
    past_late_submissions: float
    late: bool

    def features(self) -> tuple[float, float, float, float]:
        return (
            self.days_left,
            self.estimated_hours,
            self.percent_done,
            self.past_late_submissions,
        )


@dataclass(frozen=True)
class RiskResult:
    probability_late: float  # in [0, 1]
    band: str  # "low", "medium" or "high"
    top_feature: str  # one of FEATURE_NAMES
    explanation: str
    model_used: str  # "logistic-regression" or "rule-fallback"
    training_rows: int


def _validate(days_left, estimated_hours, percent_done, past_late) -> None:
    if days_left < 0:
        raise ValueError("days_left cannot be negative")
    if estimated_hours <= 0:
        raise ValueError("estimated_hours must be greater than 0")
    if not 0 <= percent_done <= 100:
        raise ValueError("percent_done must be between 0 and 100")
    if past_late < 0:
        raise ValueError("past_late_submissions cannot be negative")


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _band(probability: float) -> str:
    if probability < 0.35:
        return "low"
    if probability < 0.65:
        return "medium"
    return "high"


class LogisticRegression:
    """Binary logistic regression from scratch.

    Features are standardised (mean 0, unit variance) using the training
    rows, then weights are learned by batch gradient descent on the
    log-loss with a small L2 penalty so tiny, imbalanced personal
    datasets do not produce runaway weights. Training is deterministic:
    zero initialisation, fixed learning rate and iteration count.
    """

    def __init__(self, learning_rate: float = 0.1, iterations: int = 1000,
                 l2: float = 0.01) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2 = l2
        self.weights: list[float] = []
        self.bias: float = 0.0
        self._means: list[float] = []
        self._stds: list[float] = []

    def fit(self, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> "LogisticRegression":
        if len(rows) != len(labels) or not rows:
            raise ValueError("rows and labels must be non-empty and the same length")
        n_features = len(rows[0])
        if any(len(row) != n_features for row in rows):
            raise ValueError("all rows must have the same number of features")
        if set(labels) - {0, 1}:
            raise ValueError("labels must be 0 or 1")

        self._means = [sum(row[j] for row in rows) / len(rows) for j in range(n_features)]
        self._stds = []
        for j in range(n_features):
            variance = sum((row[j] - self._means[j]) ** 2 for row in rows) / len(rows)
            std = math.sqrt(variance)
            self._stds.append(std if std > 0 else 1.0)

        scaled = [self._scale(row) for row in rows]
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n = len(rows)
        for _ in range(self.iterations):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for row, label in zip(scaled, labels):
                error = _sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, row))) - label
                for j in range(n_features):
                    grad_w[j] += error * row[j]
                grad_b += error
            for j in range(n_features):
                grad_w[j] = grad_w[j] / n + self.l2 * self.weights[j]
                self.weights[j] -= self.learning_rate * grad_w[j]
            self.bias -= self.learning_rate * (grad_b / n)
        return self

    def _scale(self, row: Sequence[float]) -> list[float]:
        return [(row[j] - self._means[j]) / self._stds[j] for j in range(len(row))]

    def contributions(self, row: Sequence[float]) -> list[float]:
        """Per-feature contribution (weight x standardised value)."""
        scaled = self._scale(row)
        return [w * x for w, x in zip(self.weights, scaled)]

    def predict_proba(self, row: Sequence[float]) -> float:
        if not self.weights:
            raise ValueError("model has not been fitted yet")
        z = self.bias + sum(self.contributions(row))
        return min(1.0, max(0.0, _sigmoid(z)))


def _rule_fallback_probability(days_left, estimated_hours, percent_done, past_late) -> tuple[float, str]:
    """Transparent rule used when there is not enough history to train.

    Workload pressure is the hours still needed per day available
    (counting today). The mapping to a probability is a stated heuristic,
    not a measured accuracy claim.
    """
    hours_remaining = estimated_hours * (1.0 - percent_done / 100.0)
    hours_per_day_needed = hours_remaining / (days_left + 1.0)
    # 0 h/day -> ~0.05, 2 h/day -> ~0.5, 6+ h/day -> ~0.92 before history.
    base = _sigmoid(1.1 * (hours_per_day_needed - 2.0))
    history_bump = min(0.15, 0.03 * past_late)
    probability = min(0.97, max(0.02, base + history_bump))
    if percent_done >= 100:
        return 0.01, "percent_done"
    if hours_per_day_needed >= 1.0:
        top = "days_left" if days_left <= 2 else "estimated_hours"
    elif past_late >= 3:
        top = "past_late_submissions"
    else:
        top = "percent_done"
    return probability, top


def predict_deadline_risk(
    days_left: float,
    estimated_hours: float,
    percent_done: float,
    past_late_submissions: float,
    history: Iterable[DeadlineExample] | None = None,
) -> RiskResult:
    """Estimate the probability that an assignment will be submitted late.

    If ``history`` has at least MIN_TRAINING_ROWS rows covering both late
    and on-time outcomes, a logistic regression is trained on it.
    Otherwise a stated rule fallback is used and named in the result.
    """
    _validate(days_left, estimated_hours, percent_done, past_late_submissions)
    rows = list(history or [])
    for row in rows:
        _validate(row.days_left, row.estimated_hours, row.percent_done,
                  row.past_late_submissions)

    features = (days_left, estimated_hours, percent_done, past_late_submissions)
    labels = [1 if row.late else 0 for row in rows]

    if len(rows) >= MIN_TRAINING_ROWS and 0 in labels and 1 in labels:
        model = LogisticRegression().fit([row.features() for row in rows], labels)
        probability = model.predict_proba(features)
        contributions = model.contributions(features)
        # The top driver of risk is the largest positive contribution; if
        # every feature pushes risk down, name the strongest protector.
        top_index = max(range(len(FEATURE_NAMES)), key=lambda j: contributions[j])
        top_feature = FEATURE_NAMES[top_index]
        direction = "pushes the risk up" if contributions[top_index] > 0 else "keeps the risk down"
        explanation = (
            f"Trained on your {len(rows)} past assignments. The biggest factor "
            f"here is {FEATURE_LABELS[top_feature]}, which {direction} most "
            f"for this assignment."
        )
        return RiskResult(probability, _band(probability), top_feature,
                          explanation, "logistic-regression", len(rows))

    probability, top_feature = _rule_fallback_probability(
        days_left, estimated_hours, percent_done, past_late_submissions)
    hours_remaining = estimated_hours * (1.0 - percent_done / 100.0)
    explanation = (
        f"Not enough history to train a model yet ({len(rows)} past "
        f"assignments, need at least {MIN_TRAINING_ROWS} with both late and "
        f"on-time outcomes), so a transparent rule was used: about "
        f"{hours_remaining:.1f} hours of work remain over {days_left:g} "
        f"days left. The biggest factor is {FEATURE_LABELS[top_feature]}."
    )
    return RiskResult(probability, _band(probability), top_feature,
                      explanation, "rule-fallback", len(rows))


def load_history_csv(path: str | Path) -> list[DeadlineExample]:
    """Load history from a CSV the student keeps locally.

    Expected header: days_left,estimated_hours,percent_done,
    past_late_submissions,late  where late is 1/0, true/false or yes/no.
    """
    examples: list[DeadlineExample] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = set(FEATURE_NAMES) | {"late"}
        if reader.fieldnames is None or not required.issubset(
                {name.strip() for name in reader.fieldnames}):
            raise ValueError(
                "history CSV must have header: " + ",".join(sorted(required)))
        for line_number, record in enumerate(reader, start=2):
            try:
                late_raw = str(record["late"]).strip().lower()
                if late_raw in {"1", "true", "yes", "y"}:
                    late = True
                elif late_raw in {"0", "false", "no", "n"}:
                    late = False
                else:
                    raise ValueError(f"unrecognised late value {late_raw!r}")
                example = DeadlineExample(
                    days_left=float(record["days_left"]),
                    estimated_hours=float(record["estimated_hours"]),
                    percent_done=float(record["percent_done"]),
                    past_late_submissions=float(record["past_late_submissions"]),
                    late=late,
                )
                _validate(example.days_left, example.estimated_hours,
                          example.percent_done, example.past_late_submissions)
            except (TypeError, ValueError) as error:
                raise ValueError(f"bad history row on line {line_number}: {error}") from error
            examples.append(example)
    return examples
