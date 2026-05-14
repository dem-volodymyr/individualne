"""
Document filtering pipeline.

Each filter is a pure function: (doc: dict) -> bool.
FilterPipeline composes them with short-circuit evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from utils import approximate_token_count, text_hash

logger = logging.getLogger("finepdfs.filters")

# A filter function accepts a raw record dict and returns True to keep it.
FilterFn = Callable[[dict], bool]


# ---------------------------------------------------------------------------
# Individual filters
# ---------------------------------------------------------------------------

def make_nonempty_filter() -> FilterFn:
    """Reject documents with no text or only whitespace."""

    def _filter(doc: dict) -> bool:
        text: str = doc.get("text", "") or ""
        return bool(text.strip())

    return _filter


def make_min_token_filter(min_tokens: int) -> FilterFn:
    """Reject documents shorter than *min_tokens* tokens."""

    def _filter(doc: dict) -> bool:
        text: str = doc.get("text", "") or ""
        return approximate_token_count(text) >= min_tokens

    return _filter


def make_max_token_filter(max_tokens: int) -> FilterFn:
    """Reject documents longer than *max_tokens* tokens."""

    def _filter(doc: dict) -> bool:
        text: str = doc.get("text", "") or ""
        return approximate_token_count(text) <= max_tokens

    return _filter


def make_ocr_filter(ocr_only: Optional[bool]) -> Optional[FilterFn]:
    """
    Filter by OCR status flag.

    Args:
        ocr_only: True  → keep only OCR docs.
                  False → keep only non-OCR docs.
                  None  → no filter.
    """
    if ocr_only is None:
        return None

    def _filter(doc: dict) -> bool:
        is_ocr: bool = bool(doc.get("is_ocr", False))
        return is_ocr if ocr_only else not is_ocr

    return _filter


def make_language_filter(expected_lang: str) -> FilterFn:
    """
    Verify the document's stored language tag matches *expected_lang*.
    Falls back to keeping the document if the field is absent.
    """

    def _filter(doc: dict) -> bool:
        lang: Optional[str] = doc.get("language") or doc.get("lang")
        if lang is None:
            return True  # field absent → pass through
        return lang.strip() == expected_lang

    return _filter


def make_dedup_filter(seen: set[str]) -> FilterFn:
    """
    Stateful near-duplicate filter using MD5 hashes.

    *seen* is mutated in place so callers can persist it across batches.
    """

    def _filter(doc: dict) -> bool:
        text: str = doc.get("text", "") or ""
        h = text_hash(text)
        if h in seen:
            return False
        seen.add(h)
        return True

    return _filter


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@dataclass
class FilterConfig:
    """All filter parameters in one place."""

    min_tokens: int = 10
    max_tokens: int = 100_000
    ocr_only: Optional[bool] = None
    verify_language: Optional[str] = None
    deduplicate: bool = True
    seen_hashes: set[str] = field(default_factory=set)


class FilterPipeline:
    """
    Applies a sequence of filters to document records.

    Filters short-circuit: as soon as one rejects a document the rest
    are skipped, so put cheap/high-rejection filters first.
    """

    def __init__(self, cfg: FilterConfig) -> None:
        self._filters: list[FilterFn] = []
        self._stats: dict[str, int] = {
            "total": 0,
            "passed": 0,
            "rejected_empty": 0,
            "rejected_min_tokens": 0,
            "rejected_max_tokens": 0,
            "rejected_ocr": 0,
            "rejected_language": 0,
            "rejected_duplicate": 0,
        }
        self._build(cfg)

    def _build(self, cfg: FilterConfig) -> None:
        # Order matters: cheapest / highest rejection first
        self._filters.append(("rejected_empty", make_nonempty_filter()))
        self._filters.append(("rejected_min_tokens", make_min_token_filter(cfg.min_tokens)))
        self._filters.append(("rejected_max_tokens", make_max_token_filter(cfg.max_tokens)))

        ocr_fn = make_ocr_filter(cfg.ocr_only)
        if ocr_fn is not None:
            self._filters.append(("rejected_ocr", ocr_fn))

        if cfg.verify_language:
            self._filters.append(
                ("rejected_language", make_language_filter(cfg.verify_language))
            )

        if cfg.deduplicate:
            self._filters.append(
                ("rejected_duplicate", make_dedup_filter(cfg.seen_hashes))
            )

    def __call__(self, doc: dict) -> bool:
        """Return True if *doc* passes all filters."""
        self._stats["total"] += 1
        for stat_key, fn in self._filters:
            if not fn(doc):
                self._stats[stat_key] += 1
                return False
        self._stats["passed"] += 1
        return True

    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)

    def log_stats(self) -> None:
        s = self._stats
        logger.info(
            "Filter stats | total=%d passed=%d | "
            "empty=%d min_tok=%d max_tok=%d ocr=%d lang=%d dup=%d",
            s["total"],
            s["passed"],
            s["rejected_empty"],
            s["rejected_min_tokens"],
            s["rejected_max_tokens"],
            s["rejected_ocr"],
            s["rejected_language"],
            s["rejected_duplicate"],
        )
