"""Command-line interface for reg-intel-grok.

Usage::

    reg-intel analyze examples/fda_rare_disease_excerpt.txt --agency FDA --demo
    reg-intel analyze guideline.txt --agency EMA --format json --out report.json
    cat guidance.txt | XAI_API_KEY=... reg-intel analyze - --agency MFDS

Exit codes: ``0`` success, ``1`` runtime failure, ``2`` usage problem.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .analyzer import Analyzer, render
from .client import XaiClient, XaiError

AGENCIES = ("FDA", "EMA", "MFDS", "ICH")
FORMATS = ("md", "json")
_PACKAGE_DATA = Path(__file__).resolve().parent / "data" / "fda_rare_disease_excerpt.txt"
_REPO_EXAMPLE = Path(__file__).resolve().parent.parent.parent / "examples" / "fda_rare_disease_excerpt.txt"
DEFAULT_EXAMPLE = _PACKAGE_DATA if _PACKAGE_DATA.is_file() else _REPO_EXAMPLE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reg-intel",
        description=(
            "Analyze a public regulatory guideline into requirements, a submission-readiness "
            "checklist, risk flags and draft agency questions. Powered by xAI Grok when "
            "XAI_API_KEY is set; fully offline with --demo."
        ),
        epilog="Example: reg-intel analyze examples/fda_rare_disease_excerpt.txt --demo",
    )
    parser.add_argument("--version", action="version", version=f"reg-intel-grok {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    analyze = subparsers.add_parser("analyze", help="analyze one guideline document")
    analyze.add_argument(
        "path",
        nargs="?",
        help="path to a .txt/.md file, or '-' for stdin. Omit with --demo to use the bundled example.",
    )
    analyze.add_argument(
        "--agency",
        choices=AGENCIES,
        default="FDA",
        help="regulatory context to frame the analysis (default: FDA)",
    )
    analyze.add_argument(
        "--format",
        choices=FORMATS,
        default="md",
        help="output format (default: md)",
    )
    analyze.add_argument("--out", metavar="PATH", help="write the report to PATH instead of stdout")
    analyze.add_argument(
        "--demo",
        action="store_true",
        help="offline mode: deterministic heuristic engine, no API call even if a key is set",
    )
    analyze.add_argument("--model", default="grok-3-mini", help="xAI model id (default: grok-3-mini)")
    analyze.add_argument("--base-url", default=None, help="override the xAI API base URL")
    analyze.add_argument("--max-chars", type=int, default=6000, help="chunk size in characters (default: 6000)")
    analyze.add_argument("--max-chunks", type=int, default=8, help="maximum chunks analyzed (default: 8)")
    analyze.add_argument("--temperature", type=float, default=0.2, help="sampling temperature (default: 0.2)")
    analyze.add_argument("--timeout", type=float, default=90.0, help="per-request timeout in seconds")
    analyze.add_argument(
        "--require-model",
        action="store_true",
        help="fail instead of falling back to the heuristic engine when Grok is unavailable",
    )
    analyze.add_argument("-q", "--quiet", action="store_true", help="suppress progress messages on stderr")

    return parser


def _read_input(path: Optional[str], demo: bool) -> tuple:
    """Return ``(text, source_label)``."""
    if path is None:
        if not demo:
            raise ValueError(
                "no input given. Pass a file path, or '-' for stdin, or use --demo "
                "to analyze the bundled example."
            )
        path = str(DEFAULT_EXAMPLE)

    if path == "-":
        text = sys.stdin.read()
        source = "<stdin>"
    else:
        candidate = Path(path)
        if not candidate.is_file():
            raise FileNotFoundError(f"input file not found: {path}")
        text = candidate.read_text(encoding="utf-8", errors="replace")
        source = path

    if not text.strip():
        raise ValueError(f"input is empty: {source}")
    return text, source


def _resolve_out(out: Optional[str], fmt: str) -> Optional[Path]:
    if not out:
        return None
    target = Path(out)
    if target.is_dir() or out.endswith(os.sep):
        target.mkdir(parents=True, exist_ok=True)
        target = target / f"reg-intel-report.{'md' if fmt == 'md' else 'json'}"
    return target


def _cmd_analyze(args: argparse.Namespace) -> int:
    def log(message: str) -> None:
        if not args.quiet:
            print(f"[reg-intel] {message}", file=sys.stderr)

    text, source = _read_input(args.path, args.demo)

    client: Optional[XaiClient] = None
    use_model = not args.demo
    if use_model:
        client = XaiClient(model=args.model, base_url=args.base_url or "https://api.x.ai/v1", timeout=args.timeout)
        if not client.available:
            if args.require_model:
                log("error: --require-model was set but no XAI_API_KEY is configured")
                return 2
            log("no XAI_API_KEY found — running the offline heuristic engine")
            client = None

    analyzer = Analyzer(
        agency=args.agency,
        client=client,
        max_chars=args.max_chars,
        max_chunks=args.max_chunks,
        temperature=args.temperature,
        use_model=use_model and client is not None,
        on_event=lambda message: log(message),
    )

    try:
        analysis = analyzer.analyze(text, source=source)
    except XaiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output = render(analysis, args.format)

    target = _resolve_out(args.out, args.format)
    if target is None:
        sys.stdout.write(output)
        if not output.endswith("\n"):
            sys.stdout.write("\n")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output + ("\n" if not output.endswith("\n") else ""), encoding="utf-8")
        log(f"wrote {target} ({len(output):,} chars, {analysis['meta']['engine']} engine)")

    meta = analysis["meta"]
    log(
        f"done — {len(analysis['requirements'])} requirements, {len(analysis['checklist'])} checklist items, "
        f"{len(analysis['risks'])} risks, {len(analysis['questions'])} questions "
        f"({meta['engine']}, {meta.get('chunks_analyzed', 0)} chunk(s))"
    )
    for warning in meta.get("warnings", []):
        log(f"warning: {warning}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "analyze":
        try:
            return _cmd_analyze(args)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("interrupted", file=sys.stderr)
            return 130

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
