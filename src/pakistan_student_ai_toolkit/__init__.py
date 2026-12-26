"""Pakistan Student AI Toolkit: offline, zero-dependency AI tools for students."""

from .deadline_risk import DeadlineExample, RiskResult, predict_deadline_risk
from .summarizer import SummaryResult, extract_keywords, summarize

__all__ = [
    "DeadlineExample",
    "RiskResult",
    "SummaryResult",
    "extract_keywords",
    "predict_deadline_risk",
    "summarize",
]
__version__ = "0.2.0"
