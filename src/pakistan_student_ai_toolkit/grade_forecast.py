"""Grade Early-Warning Forecaster: am I still on track in this course?

Students often find out they are failing a course when it is too late to
recover, which wastes tuition money and whole semesters. This tool takes
the scores a student already has (quizzes, assignments, midterms, in the
order they happened) and answers two plain questions locally:

1. Trend: are my scores rising, flat or falling, and where does that
   trend point for the next assessment? (Ordinary least-squares linear
   regression, implemented from scratch.)
2. Recovery math: what average do I need on the remaining work to reach
   my target final grade, and is that still possible at all?

Honesty rules built in:
- With fewer than 3 scores it refuses to forecast a trend. It still does
  the exact required-average arithmetic, because that is math, not a
  prediction, and it labels the forecast as not-enough-data.
- A required average above 100 is reported as impossible, together with
  the highest final grade still reachable. A required average at or
  below 0 is reported as already secured.
- The trend forecast carries a rough uncertainty band from the residuals
  of the fit. It is a planning aid, not a promise: one bad week, a harder
  final, or a teacher's curve can move the real result either way.
- Everything is entered by the student and stays on their machine.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# A trend fitted to 1 or 2 points is just a line through noise. Below
# this many scores the forecast is withheld and labelled as such.
MIN_SCORES_FOR_FORECAST = 3


@dataclass(frozen=True)
class Assessment:
    """One completed assessment: score in percent, weight in percent."""

    score: float  # 0-100
    weight: float  # percent of the final grade, > 0


@dataclass(frozen=True)
class GradeForecast:
    status: str  # "ok" or "not-enough-data"
    assessments: int
    completed_weight: float  # percent of final grade already done
    remaining_weight: float  # percent still to come (0 if course is over)
    current_average: float | None  # weighted average so far, 0-100
    earned_points: float  # final-grade points already banked
    target: float
    required_average: float | None  # needed on remaining work; None if none left
    target_state: str  # "secured", "reachable", "impossible" or "decided"
    max_possible_final: float
    slope_per_assessment: float | None  # trend, points per assessment
    intercept: float | None
    r_squared: float | None  # how well the line fits, 0-1
    next_score_forecast: float | None  # clipped to 0-100
    forecast_low: float | None  # rough uncertainty band, clipped
    forecast_high: float | None
    projected_final: float | None  # if remaining work follows the trend
    warning: str  # "on-track", "watch", "at-risk" or "unknown"
    explanation: str


def _validate(assessments: Sequence[Assessment], target: float) -> None:
    if not assessments:
        raise ValueError("at least one assessment score is required")
    if not 0 < target <= 100:
        raise ValueError("target must be between 0 (exclusive) and 100")
    total_weight = 0.0
    for item in assessments:
        if not 0 <= item.score <= 100:
            raise ValueError("every score must be between 0 and 100")
        if item.weight <= 0:
            raise ValueError("every weight must be greater than 0")
        total_weight += item.weight
    if total_weight > 100.0 + 1e-9:
        raise ValueError(
            f"weights add up to {total_weight:g}%, more than a whole course (100%)"
        )


def linear_regression(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    """Ordinary least squares from scratch: returns (slope, intercept, r^2).

    The slope is cov(x, y) / var(x); the intercept passes through the
    means. r^2 is 1 minus residual variance over total variance, and is
    defined as 1.0 when every y is identical (a flat line fits perfectly).
    """
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("linear_regression needs at least 2 paired points")
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    if var_x == 0:
        raise ValueError("x values must not all be identical")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / var_x
    intercept = mean_y - slope * mean_x
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    r_squared = 1.0 if ss_tot == 0 else max(0.0, 1.0 - ss_res / ss_tot)
    return slope, intercept, r_squared


def required_average(earned_points: float, remaining_weight: float,
                     target: float) -> float | None:
    """Average score needed on remaining work to hit ``target`` exactly.

    ``earned_points`` is final-grade points already banked (for example
    scoring 80 on work worth 40% banks 32 points). Returns None when no
    work remains. Values above 100 mean the target is unreachable; values
    at or below 0 mean it is already secured.
    """
    if remaining_weight <= 0:
        return None
    return (target - earned_points) / remaining_weight * 100.0


def _clip(value: float) -> float:
    return min(100.0, max(0.0, value))


def forecast_grade(
    assessments: Iterable[Assessment],
    target: float = 70.0,
) -> GradeForecast:
    """Forecast a course outcome from scores so far, in chronological order.

    Weights are each assessment's share of the final grade in percent;
    they may add up to less than 100, and the rest is the remaining work.
    """
    items = list(assessments)
    _validate(items, target)

    completed_weight = sum(item.weight for item in items)
    remaining_weight = max(0.0, 100.0 - completed_weight)
    earned_points = sum(item.score / 100.0 * item.weight for item in items)
    current_average = (
        sum(item.score * item.weight for item in items) / completed_weight
        if completed_weight > 0 else None
    )
    max_possible_final = earned_points + remaining_weight
    needed = required_average(earned_points, remaining_weight, target)

    if needed is None:
        target_state = "decided"
    elif needed <= 0:
        target_state = "secured"
    elif needed > 100:
        target_state = "impossible"
    else:
        target_state = "reachable"

    slope = intercept = r_squared = None
    next_forecast = forecast_low = forecast_high = projected_final = None

    if len(items) >= MIN_SCORES_FOR_FORECAST:
        status = "ok"
        xs = [float(i) for i in range(len(items))]
        ys = [item.score for item in items]
        slope, intercept, r_squared = linear_regression(xs, ys)
        residuals = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
        # Root-mean-square residual: a rough, stated uncertainty scale.
        rmse = math.sqrt(sum(r * r for r in residuals) / len(residuals))
        raw_next = slope * len(items) + intercept
        next_forecast = _clip(raw_next)
        forecast_low = _clip(raw_next - 1.96 * rmse)
        forecast_high = _clip(raw_next + 1.96 * rmse)
        # Projected final assumes the remaining work, as one block,
        # scores at the next-assessment trend level. That is a stated
        # simplification, not a simulation of every remaining assessment.
        projected_final = _clip(
            earned_points + next_forecast / 100.0 * remaining_weight
        ) if remaining_weight > 0 else earned_points
    else:
        status = "not-enough-data"

    # Early-warning band: the most honest signal available wins. Exact
    # arithmetic (impossible / secured) outranks the trend projection.
    if target_state == "impossible":
        warning = "at-risk"
    elif target_state in {"secured", "decided"}:
        warning = "on-track" if earned_points >= target or target_state == "secured" else "at-risk"
    elif projected_final is not None:
        if projected_final >= target:
            warning = "on-track"
        elif projected_final >= target - 10:
            warning = "watch"
        else:
            warning = "at-risk"
    elif needed is not None and needed > 90:
        warning = "watch"
    else:
        warning = "unknown"

    explanation = _explain(
        status=status, count=len(items), current_average=current_average,
        slope=slope, next_forecast=next_forecast, needed=needed,
        target=target, target_state=target_state,
        max_possible_final=max_possible_final,
        remaining_weight=remaining_weight,
    )

    return GradeForecast(
        status=status,
        assessments=len(items),
        completed_weight=completed_weight,
        remaining_weight=remaining_weight,
        current_average=current_average,
        earned_points=earned_points,
        target=target,
        required_average=needed,
        target_state=target_state,
        max_possible_final=max_possible_final,
        slope_per_assessment=slope,
        intercept=intercept,
        r_squared=r_squared,
        next_score_forecast=next_forecast,
        forecast_low=forecast_low,
        forecast_high=forecast_high,
        projected_final=projected_final,
        warning=warning,
        explanation=explanation,
    )


def _explain(*, status, count, current_average, slope, next_forecast,
             needed, target, target_state, max_possible_final,
             remaining_weight) -> str:
    parts: list[str] = []
    if current_average is not None:
        parts.append(f"Your weighted average so far is {current_average:.1f}%.")
    if status == "not-enough-data":
        parts.append(
            f"Only {count} score(s) so far, so no trend forecast is made "
            f"(need at least {MIN_SCORES_FOR_FORECAST}); the numbers below "
            "are exact arithmetic, not a prediction."
        )
    elif slope is not None and next_forecast is not None:
        if slope > 0.5:
            trend = f"rising by about {slope:.1f} points per assessment"
        elif slope < -0.5:
            trend = f"falling by about {abs(slope):.1f} points per assessment"
        else:
            trend = "roughly flat"
        parts.append(
            f"Your scores are {trend}; if that continues, the next "
            f"assessment lands near {next_forecast:.0f}%."
        )
    if target_state == "secured":
        parts.append(
            f"Your target of {target:g}% is already secured, even with "
            "zero on everything left."
        )
    elif target_state == "impossible":
        parts.append(
            f"A {target:g}% final is no longer reachable: you would need "
            f"over 100% on the remaining {remaining_weight:g}% of the "
            f"course. The highest final still possible is "
            f"{max_possible_final:.1f}%, so aim for that and talk to your "
            "teacher about what can still be recovered."
        )
    elif target_state == "decided":
        parts.append("No work remains, so the final grade is already decided.")
    elif needed is not None:
        parts.append(
            f"To reach {target:g}%, you need to average {needed:.1f}% on "
            f"the remaining {remaining_weight:g}% of the course."
        )
    return " ".join(parts)


def load_scores_csv(path: str | Path) -> list[Assessment]:
    """Load scores from a CSV the student keeps locally.

    Expected header: assessment,score,weight  (the assessment name column
    is optional; rows must be in chronological order). Weights are percent
    of the final grade.
    """
    items: list[Assessment] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = {name.strip() for name in (reader.fieldnames or [])}
        if not {"score", "weight"}.issubset(fields):
            raise ValueError("scores CSV must have header: assessment,score,weight")
        for line_number, record in enumerate(reader, start=2):
            try:
                items.append(Assessment(
                    score=float(record["score"]),
                    weight=float(record["weight"]),
                ))
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"bad scores row on line {line_number}: {error}") from error
    if not items:
        raise ValueError("scores CSV has no data rows")
    return items


def parse_scores(text: str, weights_text: str | None = None) -> list[Assessment]:
    """Parse CLI input like ``--scores 82,74,68`` and optional weights.

    Without weights, completed work is assumed to be split equally across
    the scores and to cover the whole course only if the student says so
    via weights; the default assumption is stated here: each score gets
    an equal share of 100%, so there is no remaining work. Students with
    work still to come should pass real weights.
    """
    try:
        scores = [float(part) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise ValueError(f"could not parse scores {text!r}: {error}") from error
    if not scores:
        raise ValueError("at least one score is required")
    if weights_text:
        try:
            weights = [float(part) for part in weights_text.split(",") if part.strip()]
        except ValueError as error:
            raise ValueError(f"could not parse weights {weights_text!r}: {error}") from error
        if len(weights) != len(scores):
            raise ValueError(
                f"got {len(scores)} scores but {len(weights)} weights; "
                "they must match one to one"
            )
    else:
        weights = [100.0 / len(scores)] * len(scores)
    return [Assessment(score=s, weight=w) for s, w in zip(scores, weights)]
