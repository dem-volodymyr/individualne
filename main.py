#!/usr/bin/env python3
"""
finepdfs-downloader — streaming downloader for HuggingFaceFW/finepdfs
======================================================================

Download documents from the HuggingFace finepdfs dataset with filtering,
multiprocessing, automatic resume, and multiple output formats.

Quick start::

    python main.py --lang ukr_Cyrl --format txt --max-docs 1000
    python main.py --lang eng_Latn --format jsonl --max-docs 50000 --workers 4
    python main.py --lang fra_Latn --format csv  --ocr-only --resume
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from config import get_config
from downloader import DownloadConfig, Downloader
from utils import ShutdownHandler, build_run_id, setup_logging
from writer import AsyncBufferedWriter, create_writer

# ---------------------------------------------------------------------------
# Supported languages
# ---------------------------------------------------------------------------
KNOWN_LANGUAGES: list[str] = [
    "eng_Latn",
    "fra_Latn",
    "deu_Latn",
    "spa_Latn",
    "ita_Latn",
    "por_Latn",
    "nld_Latn",
    "pol_Latn",
    "ces_Latn",
    "ron_Latn",
    "hun_Latn",
    "swe_Latn",
    "dan_Latn",
    "fin_Latn",
    "nor_Latn",
    "rus_Cyrl",
    "ukr_Cyrl",
    "bel_Cyrl",
    "bul_Cyrl",
    "srp_Cyrl",
    "zho_Hans",
    "zho_Hant",
    "jpn_Jpan",
    "kor_Hang",
    "ara_Arab",
    "tur_Latn",
    "vie_Latn",
    "tha_Thai",
    "hin_Deva",
    "ben_Beng",
]

FORMATS: list[str] = ["txt", "jsonl", "csv"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="finepdfs-downloader",
        description=(
            "Stream and save documents from HuggingFaceFW/finepdfs.\n\n"
            "Examples:\n"
            "  python main.py --lang ukr_Cyrl --format txt --max-docs 1000\n"
            "  python main.py --lang eng_Latn --format jsonl --workers 4 --resume\n"
            "  python main.py --lang fra_Latn --format csv  --ocr-only --max-chars 50000"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    parser.add_argument(
        "--lang",
        required=True,
        metavar="LANG_CODE",
        help=(
            "Language code in BCP-47 + script format, e.g. ukr_Cyrl, eng_Latn.\n"
            f"Known codes: {', '.join(KNOWN_LANGUAGES[:10])}, … (see README)"
        ),
    )

    # Output
    out = parser.add_argument_group("Output")
    out.add_argument(
        "--output",
        default=None,
        metavar="PATH",
        help="Output file (single mode) or directory (--per-document). "
             "Defaults to outputs/<lang>.<format>",
    )
    out.add_argument(
        "--format",
        choices=FORMATS,
        default="jsonl",
        help="Output format (default: jsonl)",
    )
    out.add_argument(
        "--per-document",
        action="store_true",
        help="Save each document as a separate file inside --output directory.",
    )

    # Limits
    lim = parser.add_argument_group("Limits")
    lim.add_argument(
        "--max-docs",
        type=int,
        default=None,
        metavar="N",
        help="Stop after N documents have been written.",
    )
    lim.add_argument(
        "--max-chars",
        type=int,
        default=1_000_000,
        metavar="N",
        help="Truncate documents to at most N characters (default: 1 000 000).",
    )
    lim.add_argument(
        "--min-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Minimum approximate token count (default: from .env or 10).",
    )
    lim.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Maximum approximate token count (default: from .env or 100 000).",
    )

    # Filters
    flt = parser.add_argument_group("Filters")
    flt.add_argument(
        "--ocr-only",
        action="store_true",
        default=False,
        help="Include only OCR-sourced documents.",
    )
    flt.add_argument(
        "--no-ocr",
        action="store_true",
        default=False,
        help="Exclude OCR-sourced documents.",
    )
    flt.add_argument(
        "--verify-language",
        action="store_true",
        default=False,
        help="Drop documents whose stored language tag differs from --lang.",
    )
    flt.add_argument(
        "--no-dedup",
        action="store_true",
        default=False,
        help="Disable near-duplicate removal (faster, uses less RAM).",
    )

    # Performance
    perf = parser.add_argument_group("Performance")
    perf.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help="Number of parallel processing workers (default: 4).",
    )

    # Resume
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume a previously interrupted run from the last checkpoint.",
    )

    # Misc
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="finepdfs-downloader 1.0.0",
    )

    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def resolve_output_path(args: argparse.Namespace) -> Path:
    """Determine the output path from CLI args and config."""
    cfg = get_config()
    if args.output:
        p = Path(args.output)
    else:
        if args.per_document:
            p = cfg.output_dir / f"{args.lang}"
        else:
            p = cfg.output_dir / f"{args.lang}.{args.format}"
    return p


def resolve_ocr_flag(args: argparse.Namespace) -> Optional[bool]:
    if args.ocr_only and args.no_ocr:
        raise SystemExit("--ocr-only and --no-ocr are mutually exclusive.")
    if args.ocr_only:
        return True
    if args.no_ocr:
        return False
    return None


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    log = setup_logging(verbose=args.verbose)
    cfg = get_config()

    output_path = resolve_output_path(args)
    ocr_flag = resolve_ocr_flag(args)

    min_tokens = args.min_tokens if args.min_tokens is not None else cfg.default_min_tokens
    max_tokens = args.max_tokens if args.max_tokens is not None else cfg.default_max_tokens

    run_id = build_run_id(args.lang, args.format, str(output_path))

    # --- Checkpoint ---
    from utils import CheckpointManager  # local import to avoid top-level side effects
    checkpoint = CheckpointManager(run_id)

    if not args.resume and checkpoint.processed > 0:
        log.warning(
            "Found existing checkpoint (%d docs). "
            "Pass --resume to continue, or delete .checkpoints/%s.json to restart.",
            checkpoint.processed,
            run_id,
        )
        return 1

    if args.resume:
        log.info("Resuming run %s — skipping %d already-processed docs.", run_id, checkpoint.processed)

    # --- Writer ---
    base_writer = create_writer(args.format, output_path, per_document=args.per_document)
    async_writer = AsyncBufferedWriter(base_writer, maxsize=cfg.queue_maxsize)

    # --- Download config ---
    dl_cfg = DownloadConfig(
        lang=args.lang,
        max_docs=args.max_docs,
        max_chars=args.max_chars,
        workers=args.workers,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        ocr_only=ocr_flag,
        verify_language=args.verify_language,
        deduplicate=not args.no_dedup,
    )

    log.info(
        "Starting download | lang=%s format=%s max_docs=%s workers=%d output=%s",
        args.lang,
        args.format,
        args.max_docs or "unlimited",
        args.workers,
        output_path,
    )

    # --- Run ---
    exit_code = 0
    try:
        with ShutdownHandler() as shutdown:
            downloader = Downloader(dl_cfg, async_writer, checkpoint)
            written = downloader.run(shutdown_handler=shutdown)
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
        exit_code = 130
    except Exception as exc:
        log.exception("Fatal error: %s", exc)
        exit_code = 1
    finally:
        log.info("Flushing write buffer…")
        try:
            async_writer.flush_and_close()
        except Exception as exc:
            log.error("Error during writer flush: %s", exc)
        checkpoint.save()
        log.info("Checkpoint saved. Total written: %d", checkpoint.processed)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
