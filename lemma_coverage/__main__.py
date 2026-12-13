"""Command-line interface for the portable lemma-coverage tool."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .jsonl import annotate_jsonl, filter_msmarco_positives, select_top_unique_query_pairs


def _path(value: str) -> Path:
    return Path(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Annotate JSONL query/passage pairs with Polish lemma coverage")
    subparsers = parser.add_subparsers(dest="command", required=True)

    annotate = subparsers.add_parser("annotate", help="add lemma coverage lists while preserving input fields")
    annotate.add_argument("input", type=_path)
    annotate.add_argument("output", type=_path)
    annotate.add_argument("--include-negatives", action="store_true")
    annotate.add_argument("--dynamic-stop-count", type=int, default=200)
    annotate.add_argument("--batch-size", type=int, default=128)
    annotate.add_argument("--progress-every", type=int, default=10_000)
    annotate.add_argument("--use-gpu", action="store_true")
    annotate.add_argument("--download-stanza-model", action="store_true")
    annotate.add_argument("--stanza-model-dir", type=_path)
    annotate.add_argument(
        "--state-dir",
        type=_path,
        help="persistent resume state (default: OUTPUT.lemma-coverage-state)",
    )
    annotate.add_argument("--report", type=_path)

    filter_parser = subparsers.add_parser("filter-msmarco", help="apply the task-specific positive filters")
    filter_parser.add_argument("input", type=_path)
    filter_parser.add_argument("output", type=_path)
    filter_parser.add_argument("--minimum-score", type=float, default=23.5)
    filter_parser.add_argument("--score-field", default="auto")
    filter_parser.add_argument("--report", type=_path)

    select = subparsers.add_parser("select", help="select top pairs without repeated normalized queries")
    select.add_argument("input", type=_path)
    select.add_argument("output", type=_path)
    select.add_argument("--limit", type=int, default=20_000)
    select.add_argument("--report", type=_path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "annotate":
        if args.dynamic_stop_count < 0 or args.batch_size < 1:
            raise SystemExit("--dynamic-stop-count must be >= 0 and --batch-size must be >= 1")
        from .stanza_backend import StanzaPolishLemmatizer

        lemmatizer = StanzaPolishLemmatizer(
            use_gpu=args.use_gpu,
            download_model=args.download_stanza_model,
            model_dir=args.stanza_model_dir,
        )
        report = annotate_jsonl(
            args.input,
            args.output,
            lemmatizer,
            include_negatives=args.include_negatives,
            dynamic_stop_count=args.dynamic_stop_count,
            batch_size=args.batch_size,
            progress_every=args.progress_every,
            report_path=args.report,
            state_dir=args.state_dir,
        )
    elif args.command == "filter-msmarco":
        report = filter_msmarco_positives(
            args.input,
            args.output,
            minimum_score=args.minimum_score,
            score_field=args.score_field,
            report_path=args.report,
        )
    else:
        if args.limit < 1:
            raise SystemExit("--limit must be >= 1")
        report = select_top_unique_query_pairs(args.input, args.output, limit=args.limit, report_path=args.report)
    print(json.dumps(asdict(report), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
