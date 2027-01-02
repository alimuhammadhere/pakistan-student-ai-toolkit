"""Pakistan Student AI Toolkit: offline, zero-dependency AI tools for students."""

from .air_quality import AirQualityResult, classify_air_quality
from .debt_planner import RepaymentPlan, compare_strategies, plan_repayment
from .claim_check import ClaimCheckResult, check_claim
from .disaster_preparedness import PreparednessResult, prioritize_preparedness
from .deadline_risk import DeadlineExample, RiskResult, predict_deadline_risk
from .energy_forecast import EnergyForecast, forecast_energy
from .grade_forecast import Assessment, GradeForecast, forecast_grade
from .summarizer import SummaryResult, extract_keywords, summarize

__all__ = [
    "AirQualityResult",
    "Assessment",
    "ClaimCheckResult",
    "DeadlineExample",
    "EnergyForecast",
    "GradeForecast",
    "PreparednessResult",
    "RepaymentPlan",
    "RiskResult",
    "SummaryResult",
    "extract_keywords",
    "check_claim",
    "classify_air_quality",
    "forecast_energy",
    "forecast_grade",
    "predict_deadline_risk",
    "compare_strategies",
    "plan_repayment",
    "prioritize_preparedness",
    "summarize",
]
__version__ = "0.8.1"
