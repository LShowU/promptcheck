"""Command line entry point for promptcheck."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .baseline import compare_baseline, load_baseline, save_baseline
from .cache import ResponseCache
from .providers import ProviderError, build_provider
from .report import render_markdown, render_text, to_json
from .runner import SuiteError, load_suite, run_suite

DEFAULT_BASELINE = ".promptcheck/baseline.json"
DEFAULT_CACHE = ".promptcheck/cache.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptcheck",
        description="Golden-case regression tests for LLM prompts: render a prompt per case, call a provider, check assertions, compare with a baseline.",
        epilog="examples:\n"
        "  promptcheck run examples/cases.json                          offline mock run\n"
        "  promptcheck run cases.json --provider openai --model gpt-4o-mini\n"
        "  promptcheck run cases.json --compare-baseline --report markdown -o report.md\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a prompt test suite")
    run.add_argument("suite", help="path to the suite JSON file")
    run.add_argument("--provider", choices=("mock", "openai"), default=None, help="provider to use (default: the suite's 'provider', or mock)")
    run.add_argument("--model", metavar="NAME", help="model name (default: the suite's 'model')")
    run.add_argument("--temperature", type=float, default=None, help="override the suite temperature")
    run.add_argument("--baseline", default=DEFAULT_BASELINE, metavar="FILE", help=f"baseline file (default: {DEFAULT_BASELINE})")
    run.add_argument("--save-baseline", action="store_true", help="write the current results to the baseline file")
    run.add_argument("--compare-baseline", action="store_true", help="compare against the baseline file and flag regressions")
    run.add_argument("--jobs", type=int, default=1, metavar="N", help="run N cases concurrently (default: 1, sequential)")
    run.add_argument("--retries", type=int, default=3, metavar="N", help="retry transient provider failures N times (default: 3)")
    run.add_argument("--backoff", type=float, default=0.5, metavar="SEC", help="base retry backoff in seconds (default: 0.5)")
    run.add_argument("--cache", nargs="?", const=".promptcheck/cache.json", default=None, metavar="FILE",
                     help="cache provider responses to FILE (default: .promptcheck/cache.json)")
    run.add_argument("--no-cache", action="store_true", help="disable the response cache even when --cache was not given")
    run.add_argument("--report", choices=("text", "markdown", "json"), default="text", help="report format (default: text)")
    run.add_argument("-o", "--output", metavar="FILE", help="write the report to FILE instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "run":  # pragma: no cover - argparse enforces the choices
        return 2

    try:
        suite = load_suite(args.suite)
    except SuiteError as exc:
        print(f"promptcheck: {exc}", file=sys.stderr)
        return 2

    provider_name = args.provider or suite.provider or "mock"
    try:
        provider = build_provider(
            provider_name,
            model=args.model or suite.model,
            suite_default_response=suite.mock_response,
        )
    except ProviderError as exc:
        print(f"promptcheck: {exc}", file=sys.stderr)
        return 2

    cache = None
    if args.cache and not args.no_cache:
        cache = ResponseCache(args.cache)

    try:
        run = run_suite(
            suite,
            provider,
            model=args.model or suite.model,
            temperature=args.temperature,
            jobs=args.jobs,
            retries=args.retries,
            backoff=args.backoff,
            cache=cache,
        )
    except ValueError as exc:
        print(f"promptcheck: {exc}", file=sys.stderr)
        return 2

    baseline_path = Path(args.baseline)
    diff = None
    if args.compare_baseline:
        if not baseline_path.is_file():
            print(f"promptcheck: baseline not found: {baseline_path} (run with --save-baseline first)", file=sys.stderr)
            return 2
        try:
            diff = compare_baseline(load_baseline(baseline_path), run)
        except (OSError, ValueError) as exc:
            print(f"promptcheck: cannot read baseline {baseline_path}: {exc}", file=sys.stderr)
            return 2

    if args.save_baseline:
        save_baseline(baseline_path, run)
        print(f"promptcheck: baseline saved to {baseline_path}", file=sys.stderr)

    if args.report == "json":
        text = to_json(run, diff)
    elif args.report == "markdown":
        text = render_markdown(run, diff)
    else:
        text = render_text(run, diff)

    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"promptcheck: wrote report to {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)

    failed = run.failed_count > 0 or (diff is not None and diff.has_regressions)
    return 1 if failed else 0
