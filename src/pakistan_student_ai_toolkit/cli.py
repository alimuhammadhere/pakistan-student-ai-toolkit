"""Command-line interface for the Pakistan Student AI Toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .air_quality import classify_air_quality, load_readings_csv
from .claim_check import check_claim, load_training_csv
from .deadline_risk import load_history_csv, predict_deadline_risk
from .energy_forecast import forecast_energy, load_energy_csv
from .debt_planner import (
    DISCLAIMER,
    compare_strategies,
    parse_lump_sums,
    plan_repayment,
    required_monthly_payment,
)
from .disaster_preparedness import HAZARDS, prioritize_preparedness
from .grade_forecast import forecast_grade, load_scores_csv, parse_scores
from .summarizer import summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai",
        description=(
            "Offline AI tools for students: extractive TF-IDF summarization "
            "of study notes (.txt/.md file or stdin), or the deadline-risk "
            "predictor via the 'deadline' subcommand, or the grade "
            "early-warning forecaster via the 'grade' subcommand, or the "
            "student debt planner via the 'debt' subcommand, or the "
            "claim-check helper via the 'claim' subcommand, or the air-quality "
            "alert classifier via the 'air' subcommand, the load-shedding "
            "and energy-cost forecaster via the 'energy' subcommand, or "
            "the disaster preparedness prioritizer via the 'disaster' "
            "subcommand."
        ),
    )
    parser.add_argument(
        "file",
        nargs="?",
        help="Notes file (.txt or .md). Omit or use - to read from stdin.",
    )
    parser.add_argument(
        "--sentences",
        type=int,
        default=3,
        help="Maximum summary sentences (default: 3).",
    )
    parser.add_argument(
        "--keywords",
        type=int,
        default=8,
        help="Number of keywords to show (default: 8).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    return parser


def _read_input(file_argument: str | None) -> str:
    if file_argument is None or file_argument == "-":
        return sys.stdin.read()
    return Path(file_argument).read_text(encoding="utf-8")


def build_deadline_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai deadline",
        description="Estimate the risk that an assignment will be late.",
    )
    parser.add_argument("--days-left", type=float, required=True)
    parser.add_argument("--estimated-hours", type=float, required=True)
    parser.add_argument("--percent-done", type=float, required=True)
    parser.add_argument("--past-late", type=float, default=0)
    parser.add_argument("--history", help="Optional CSV of past assignments.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _deadline_main(argv: list[str]) -> int:
    args = build_deadline_parser().parse_args(argv)
    try:
        history = load_history_csv(args.history) if args.history else None
        result = predict_deadline_risk(
            days_left=args.days_left,
            estimated_hours=args.estimated_hours,
            percent_done=args.percent_done,
            past_late_submissions=args.past_late,
            history=history,
        )
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps({
            "probability_late": round(result.probability_late, 4),
            "band": result.band,
            "top_feature": result.top_feature,
            "explanation": result.explanation,
            "model_used": result.model_used,
            "training_rows": result.training_rows,
        }, ensure_ascii=False, indent=2))
        return 0
    print(f"Late risk: {result.probability_late:.0%} ({result.band})")
    print(f"Model: {result.model_used} ({result.training_rows} past assignments)")
    print(result.explanation)
    return 0


def build_grade_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai grade",
        description=(
            "Forecast a course outcome from scores so far and work out "
            "the average needed on remaining work to reach a target."
        ),
    )
    parser.add_argument(
        "--scores",
        help="Scores in order, comma-separated, e.g. 82,76,71,64.",
    )
    parser.add_argument(
        "--weights",
        help=(
            "Each score's weight as percent of the final grade, "
            "comma-separated, e.g. 10,10,15,25. Without weights the "
            "scores are assumed to split the whole course equally."
        ),
    )
    parser.add_argument(
        "--csv",
        help="CSV file with header assessment,score,weight instead.",
    )
    parser.add_argument("--target", type=float, default=70.0,
                        help="Target final grade in percent (default: 70).")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _grade_main(argv: list[str]) -> int:
    args = build_grade_parser().parse_args(argv)
    try:
        if args.csv:
            assessments = load_scores_csv(args.csv)
        elif args.scores:
            assessments = parse_scores(args.scores, args.weights)
        else:
            raise ValueError("give --scores (with --weights) or --csv")
        result = forecast_grade(assessments, target=args.target)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        def rounded(value):
            return None if value is None else round(value, 2)
        print(json.dumps({
            "status": result.status,
            "assessments": result.assessments,
            "completed_weight": rounded(result.completed_weight),
            "remaining_weight": rounded(result.remaining_weight),
            "current_average": rounded(result.current_average),
            "earned_points": rounded(result.earned_points),
            "target": result.target,
            "required_average": rounded(result.required_average),
            "target_state": result.target_state,
            "max_possible_final": rounded(result.max_possible_final),
            "slope_per_assessment": rounded(result.slope_per_assessment),
            "r_squared": rounded(result.r_squared),
            "next_score_forecast": rounded(result.next_score_forecast),
            "forecast_low": rounded(result.forecast_low),
            "forecast_high": rounded(result.forecast_high),
            "projected_final": rounded(result.projected_final),
            "warning": result.warning,
            "explanation": result.explanation,
        }, ensure_ascii=False, indent=2))
        return 0
    print(f"Warning level: {result.warning}")
    if result.current_average is not None:
        print(
            f"So far: {result.current_average:.1f}% average over "
            f"{result.completed_weight:g}% of the course "
            f"({result.earned_points:.1f} points banked)."
        )
    if result.status == "ok":
        print(
            f"Trend: {result.slope_per_assessment:+.1f} points per "
            f"assessment (R\u00b2 {result.r_squared:.2f}); next assessment "
            f"forecast {result.next_score_forecast:.0f}% "
            f"(rough range {result.forecast_low:.0f}-{result.forecast_high:.0f}%)."
        )
        print(f"Projected final if the trend continues: {result.projected_final:.1f}%")
    else:
        print("Trend: not enough data to forecast yet (need at least 3 scores).")
    if result.required_average is not None:
        print(
            f"To reach {result.target:g}%: average "
            f"{result.required_average:.1f}% on the remaining "
            f"{result.remaining_weight:g}% ({result.target_state})."
        )
    print(result.explanation)
    return 0


def build_debt_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai debt",
        description=(
            "See the true total cost of a student loan or study-cost "
            "instalment plan, and compare repayment strategies. "
            "Educational estimate, not financial advice."
        ),
    )
    parser.add_argument("--principal", required=True,
                        help="Amount borrowed, e.g. 20000.")
    parser.add_argument("--annual-rate", required=True,
                        help="Fixed annual interest rate in percent, e.g. 6.5.")
    parser.add_argument("--monthly-payment",
                        help="Regular monthly payment, e.g. 250.")
    parser.add_argument("--term-months", type=int,
                        help="Instead of a payment, the term in months; "
                             "the required payment is worked out.")
    parser.add_argument("--extra-monthly", default="0",
                        help="Extra amount paid every month (default: 0).")
    parser.add_argument("--lump-sums",
                        help="One-off extra payments as month:amount pairs, "
                             "e.g. 6:500,18:1000.")
    parser.add_argument("--compare-extra",
                        help="Comma-separated extra-monthly amounts to rank, "
                             "e.g. 0,50,100,200.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _debt_main(argv: list[str]) -> int:
    args = build_debt_parser().parse_args(argv)
    try:
        if args.monthly_payment:
            payment = args.monthly_payment
        elif args.term_months:
            payment = str(required_monthly_payment(
                args.principal, args.annual_rate, args.term_months))
        else:
            raise ValueError("give --monthly-payment or --term-months")
        plan = plan_repayment(
            args.principal, args.annual_rate, payment,
            extra_monthly=args.extra_monthly,
            lump_sums=parse_lump_sums(args.lump_sums))
        strategies = []
        if args.compare_extra:
            options = [o.strip() for o in args.compare_extra.split(",") if o.strip()]
            strategies = compare_strategies(
                args.principal, args.annual_rate, payment, options)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        def money(value):
            return None if value is None else str(value)
        print(json.dumps({
            "principal": str(plan.principal),
            "annual_rate_percent": str(plan.annual_rate_percent),
            "monthly_payment": str(plan.monthly_payment),
            "extra_monthly": str(plan.extra_monthly),
            "pays_off": plan.pays_off,
            "months": plan.months,
            "total_paid": money(plan.total_paid),
            "total_interest": money(plan.total_interest),
            "final_payment": money(plan.final_payment),
            "explanation": plan.explanation,
            "strategies": [{
                "name": s.name,
                "extra_monthly": str(s.extra_monthly),
                "pays_off": s.pays_off,
                "months": s.months,
                "total_interest": money(s.total_interest),
                "interest_saved": money(s.interest_saved),
                "months_saved": s.months_saved,
            } for s in strategies],
            "disclaimer": DISCLAIMER,
        }, ensure_ascii=False, indent=2))
        return 0
    print(plan.explanation)
    if strategies:
        print("Strategies, ranked by total interest (lowest first):")
        for s in strategies:
            if s.pays_off:
                print(f"- {s.name}: {s.months} months, interest "
                      f"{s.total_interest} (saves {s.interest_saved} and "
                      f"{s.months_saved} months vs base)")
            else:
                print(f"- {s.name}: never pays off at this payment")
    print(DISCLAIMER)
    return 0


def build_claim_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai claim",
        description=(
            "Pause-and-verify style check for a viral claim: flags "
            "sensational, absolute, emotional or unsourced wording and "
            "suggests what to verify. It does not decide whether a claim "
            "is correct."
        ),
    )
    parser.add_argument("--text", help="Claim text to check, in quotes.")
    parser.add_argument("--file", help="File containing the claim text.")
    parser.add_argument(
        "--train-csv",
        help="Optional CSV of your own labelled examples (text,label) "
             "with labels higher_risk_style / lower_risk_style.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _claim_main(argv: list[str]) -> int:
    args = build_claim_parser().parse_args(argv)
    try:
        if args.text:
            text = args.text
        elif args.file:
            text = Path(args.file).read_text(encoding="utf-8")
        else:
            text = sys.stdin.read()
        training = load_training_csv(args.train_csv) if args.train_csv else None
        result = check_claim(text, training=training)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps({
            "risk_score": round(result.risk_score, 4),
            "band": result.band,
            "signals": [{
                "name": signal.name,
                "evidence": signal.evidence,
                "prompt": signal.prompt,
            } for signal in result.signals],
            "verification_prompts": list(result.prompts),
            "training_examples": result.training_examples,
            "disclaimer": result.disclaimer,
        }, ensure_ascii=False, indent=2))
        return 0
    print(f"Style risk: {result.risk_score:.0%} ({result.band})")
    if result.signals:
        print("Signals found:")
        for signal in result.signals:
            print(f"- {signal.name}: {signal.evidence}")
    else:
        print("Signals found: none of the tracked style signals.")
    print("Before sharing, verify:")
    for prompt in result.prompts:
        print(f"- {prompt}")
    print(result.disclaimer)
    return 0


def build_air_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai air",
        description=(
            "Classify a PM2.5/PM10 reading into a public AQI-style band "
            "with plain guidance. General information, not medical advice."
        ),
    )
    parser.add_argument("--pm25", type=float,
                        help="PM2.5 24-hour average in ug/m3, e.g. 82.")
    parser.add_argument("--pm10", type=float,
                        help="PM10 24-hour average in ug/m3, e.g. 140.")
    parser.add_argument("--humidity", type=float,
                        help="Relative humidity in percent (context only).")
    parser.add_argument("--wind-kmh", type=float,
                        help="Wind speed in km/h (context only).")
    parser.add_argument("--csv",
                        help="CSV with header date,pm25,pm10,humidity,wind_kmh.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _air_main(argv: list[str]) -> int:
    args = build_air_parser().parse_args(argv)
    try:
        if args.csv:
            readings = load_readings_csv(args.csv)
        else:
            readings = [{"date": None, "pm25": args.pm25, "pm10": args.pm10,
                         "humidity": args.humidity, "wind_kmh": args.wind_kmh}]
        results = [(r["date"], classify_air_quality(
            pm25=r["pm25"], pm10=r["pm10"],
            humidity=r["humidity"], wind_kmh=r["wind_kmh"])) for r in readings]
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps([{
            "date": date,
            "band": r.band,
            "aqi_range": [r.aqi_low, r.aqi_high],
            "dominant_pollutant": r.dominant_pollutant,
            "pm25": r.pm25,
            "pm10": r.pm10,
            "guidance": r.guidance,
            "caveats": list(r.caveats),
            "disclaimer": r.disclaimer,
        } for date, r in results], ensure_ascii=False, indent=2))
        return 0
    for date, r in results:
        prefix = f"{date}: " if date else ""
        print(f"{prefix}{r.band} (AQI {r.aqi_low}-{r.aqi_high}, "
              f"dominant pollutant {r.dominant_pollutant})")
        print(r.guidance)
        for caveat in r.caveats:
            print(f"Note: {caveat}")
    print(results[0][1].disclaimer)
    return 0


def build_energy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai energy",
        description=(
            "Forecast tomorrow's load-shedding pattern and energy cost "
            "from a log you keep yourself. Not an official schedule."
        ),
    )
    parser.add_argument("--csv", required=True,
                        help="Log CSV with header date,hour,outage_minutes,kwh.")
    parser.add_argument("--tariff", type=float,
                        help="Flat price per kWh in your currency, e.g. 35.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _energy_main(argv: list[str]) -> int:
    args = build_energy_parser().parse_args(argv)
    try:
        result = forecast_energy(load_energy_csv(args.csv),
                                 tariff_per_kwh=args.tariff)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps({
            "days_logged": result.days_logged,
            "forecast_date": result.forecast_date,
            "confidence": result.confidence,
            "hours": [{
                "hour": h.hour,
                "outage_minutes": h.outage_minutes,
                "low_minutes": h.low_minutes,
                "high_minutes": h.high_minutes,
                "observations": h.observations,
            } for h in result.hours],
            "total_outage_minutes": result.total_outage_minutes,
            "total_low_minutes": result.total_low_minutes,
            "total_high_minutes": result.total_high_minutes,
            "riskiest_hours": list(result.riskiest_hours),
            "forecast_kwh": result.forecast_kwh,
            "kwh_low": result.kwh_low,
            "kwh_high": result.kwh_high,
            "tariff_per_kwh": result.tariff_per_kwh,
            "forecast_cost": result.forecast_cost,
            "cost_low": result.cost_low,
            "cost_high": result.cost_high,
            "explanation": result.explanation,
            "disclaimer": result.disclaimer,
        }, ensure_ascii=False, indent=2))
        return 0
    print(result.explanation)
    print("Hourly outage forecast (minutes, rough range):")
    for h in result.hours:
        if h.outage_minutes > 0 or h.high_minutes > 0:
            print(f"- {h.hour:02d}:00 about {h.outage_minutes:.0f} min "
                  f"({h.low_minutes:.0f}-{h.high_minutes:.0f})")
    if result.forecast_kwh is not None:
        line = (f"Energy use forecast: about {result.forecast_kwh:.1f} kWh "
                f"({result.kwh_low:.1f}-{result.kwh_high:.1f})")
        if result.forecast_cost is not None:
            line += (f", about {result.forecast_cost:.0f} at "
                     f"{result.tariff_per_kwh:g} per kWh "
                     f"({result.cost_low:.0f}-{result.cost_high:.0f})")
        print(line + ".")
    print(result.disclaimer)
    return 0


def build_disaster_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai disaster",
        description=(
            "Prioritized disaster-preparedness checklist for your "
            "household. Planning aid only, not a live alert system."
        ),
    )
    parser.add_argument("--hazard", required=True, choices=HAZARDS,
                        help="Hazard to prepare for.")
    parser.add_argument("--people", type=int, default=1,
                        help="Household size (default: 1).")
    parser.add_argument("--days", type=int, default=3,
                        help="Days to prepare for (default: 3).")
    parser.add_argument("--elderly", type=int, default=0)
    parser.add_argument("--children", type=int, default=0)
    parser.add_argument("--medical-needs", action="store_true",
                        help="Someone takes regular medication.")
    parser.add_argument("--mobility-limited", action="store_true")
    parser.add_argument("--ground-floor", action="store_true")
    parser.add_argument("--power-dependent", action="store_true",
                        help="A medical device depends on electricity.")
    parser.add_argument("--pets", action="store_true")
    parser.add_argument(
        "--supplies",
        help="Comma-separated ids you already have, e.g. water,torch. "
             "Run with an unknown id to see the full list.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def _disaster_main(argv: list[str]) -> int:
    args = build_disaster_parser().parse_args(argv)
    supplies = tuple(s for s in (args.supplies or "").split(",") if s.strip())
    try:
        result = prioritize_preparedness(
            args.hazard, people=args.people, days=args.days,
            elderly=args.elderly, children=args.children,
            medical_needs=args.medical_needs,
            mobility_limited=args.mobility_limited,
            ground_floor=args.ground_floor,
            power_dependent=args.power_dependent, pets=args.pets,
            supplies_on_hand=supplies)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.format == "json":
        def item_json(item):
            return {"id": item.item_id, "title": item.title,
                    "score": item.score, "reason": item.reason,
                    "quantity": item.quantity}
        print(json.dumps({
            "hazard": result.hazard,
            "people": result.people,
            "days": result.days,
            "preparedness_percent": result.preparedness_percent,
            "priority_items": [item_json(i) for i in result.priority_items],
            "covered_items": [item_json(i) for i in result.covered_items],
            "explanation": result.explanation,
            "disclaimer": result.disclaimer,
        }, ensure_ascii=False, indent=2))
        return 0
    print(result.explanation)
    if result.priority_items:
        print("Priorities still missing (highest first):")
        for item in result.priority_items:
            line = f"- [{item.score:g}] {item.title}: {item.reason}."
            if item.quantity:
                line += f" ({item.quantity})"
            print(line)
    if result.covered_items:
        print("Already covered: "
              + ", ".join(i.title for i in result.covered_items) + ".")
    print(result.disclaimer)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "deadline":
        return _deadline_main(argv[1:])
    if argv and argv[0] == "grade":
        return _grade_main(argv[1:])
    if argv and argv[0] == "debt":
        return _debt_main(argv[1:])
    if argv and argv[0] == "claim":
        return _claim_main(argv[1:])
    if argv and argv[0] == "air":
        return _air_main(argv[1:])
    if argv and argv[0] == "energy":
        return _energy_main(argv[1:])
    if argv and argv[0] == "disaster":
        return _disaster_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        text = _read_input(args.file)
    except OSError as error:
        print(f"Error: could not read input: {error}", file=sys.stderr)
        return 2

    try:
        result = summarize(
            text,
            max_sentences=args.sentences,
            keyword_count=args.keywords,
        )
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    if args.format == "json":
        print(
            json.dumps(
                {
                    "summary": list(result.sentences),
                    "keywords": list(result.keywords),
                    "word_count": result.word_count,
                    "sentence_count": result.sentence_count,
                    "reading_time_minutes": round(result.reading_time_minutes, 2),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print("Summary:")
    for sentence in result.sentences:
        print(f"- {sentence}")
    print()
    print(f"Keywords: {', '.join(result.keywords) if result.keywords else '(none found)'}")
    minutes = max(1, round(result.reading_time_minutes))
    print(
        f"Original notes: {result.word_count} words, "
        f"{result.sentence_count} sentences, about {minutes} min to read."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
