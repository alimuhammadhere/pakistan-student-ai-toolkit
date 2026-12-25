"""Command-line interface for the Pakistan Student AI Toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .summarizer import summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pakistan-student-ai",
        description=(
            "Offline AI tools for students. Currently: extractive TF-IDF "
            "summarization of study notes (.txt/.md file or stdin)."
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


def main(argv: list[str] | None = None) -> int:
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
