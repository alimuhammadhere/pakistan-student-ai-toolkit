"""Command-line interface for the Pakistan Student AI Toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .deadline_risk import load_history_csv, predict_deadline_risk
from .summarizer import summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai",
        description=(
            "Offline AI tools for students: extractive TF-IDF summarization "
            "of study notes (.txt/.md file or stdin), or the deadline-risk "
            "predictor via the 'deadline' subcommand."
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


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "deadline":
        return _deadline_main(argv[1:])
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
