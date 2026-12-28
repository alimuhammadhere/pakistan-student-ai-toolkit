"""Pakistan Student AI Toolkit: offline, zero-dependency AI tools for students."""

from .deadline_risk import DeadlineExample, RiskResult, predict_deadline_risk
from .grade_forecast import Assessment, GradeForecast, forecast_grade
from .summarizer import SummaryResult, extract_keywords, summarize

__all__ = [
    "Assessment",
    "DeadlineExample",
    "GradeForecast",
    "RiskResult",
    "SummaryResult",
    "extract_keywords",
    "forecast_grade",
    "predict_deadline_risk",
    "summarize",
]
__version__ = "0.3.0"
