"""
Streaming downloader for HuggingFaceFW/finepdfs.

Architecture
------------
- A producer thread streams raw records from the HF datasets API.
- A multiprocessing Pool processes records in parallel (filter + normalise).
- Processed Document objects are handed off to AsyncBufferedWriter.
- The main thread drives the progress bar and shutdown logic.
"""

from __future__ import annotations

import re
import hashlib
import logging
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass
from typing import Iterator, Optional

from datasets import load_dataset
from tqdm import tqdm

from config import get_config
from filters import FilterConfig, FilterPipeline
from utils import (
    ShutdownHandler,
    approximate_token_count,
    batched,
    clean_text,
    retry,
    text_hash,
    truncate_text,
)
from writer import AsyncBufferedWriter, Document

logger = logging.getLogger("finepdfs.downloader")


# ---------------------------------------------------------------------------
# Worker function (runs in subprocess)
# ---------------------------------------------------------------------------

@dataclass
class WorkerConfig:
    """Serialisable config passed to each worker process."""

    min_tokens: int
    max_tokens: int
    max_chars: int
    ocr_only: Optional[bool]
    verify_language: Optional[str]
    seen_hashes: set[str]  # shallow copy from parent


def _process_batch(args: tuple[list[dict], WorkerConfig]) -> list[Document]:
    """
    Filter and normalise a batch of raw HuggingFace records.

    Runs inside a worker process — must be a top-level function.
    """
    raw_batch, wcfg = args

    filter_cfg = FilterConfig(
        min_tokens=wcfg.min_tokens,
        max_tokens=wcfg.max_tokens,
        ocr_only=wcfg.ocr_only,
        verify_language=wcfg.verify_language,
        deduplicate=True,
        seen_hashes=wcfg.seen_hashes,
    )
    pipeline = FilterPipeline(filter_cfg)

    results: list[Document] = []
    for record in raw_batch:
        if not pipeline(record):
            continue

        raw_text: str = record.get("text", "") or ""
        text = clean_text(raw_text)
        text = truncate_text(text, wcfg.max_chars)

        doc_id = _make_doc_id(record)
        doc = Document(
            doc_id=doc_id,
            text=text,
            language=str(record.get("language") or record.get("lang") or ""),
            source=str(record.get("url") or record.get("source") or ""),
            is_ocr=bool(record.get("is_ocr", False)),
            char_count=len(text),
            token_estimate=approximate_token_count(text),
        )
        results.append(doc)

    return results





def _make_doc_id(record: dict) -> str:
    """Derive a stable and Windows-safe document ID."""
    candidate = record.get("id") or record.get("doc_id")
    if candidate:
        # Видаляємо символи < > : " / \ | ? * які заборонені у Windows
        safe_id = re.sub(r'[<>:"/\\|?*]', '_', str(candidate))
        return safe_id

    text_prefix = (record.get("text", "") or "")[:200]
    return hashlib.md5(text_prefix.encode("utf-8", errors="replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Stream loader (producer)
# ---------------------------------------------------------------------------

@retry(exceptions=(Exception,))
def _open_dataset_stream(
    dataset_name: str,
    lang: str,
    hf_token: Optional[str],
    cache_dir: Optional[str],
    skip: int,
) -> Iterator[dict]:
    """
    Open a streaming HuggingFace dataset and optionally skip *skip* records.

    The dataset is loaded lazily — no data is downloaded up front.
    """
    logger.info("Opening streaming dataset '%s' (lang=%s, skip=%d)…", dataset_name, lang, skip)

    # finepdfs is structured as a dataset with language subsets
    try:
        ds = load_dataset(
            dataset_name,
            lang,
            split="train",
            streaming=True,
            token=hf_token,
            cache_dir=cache_dir,
            trust_remote_code=False,
        )
    except Exception:
        # Some HF datasets use name= instead of a config name
        logger.warning("Config-based load failed, trying without language config…")
        ds = load_dataset(
            dataset_name,
            split="train",
            streaming=True,
            token=hf_token,
            cache_dir=cache_dir,
            trust_remote_code=False,
        )

    iterator = iter(ds)

    if skip > 0:
        logger.info("Skipping %d already-processed records…", skip)
        skipped = 0
        for _ in iterator:
            skipped += 1
            if skipped >= skip:
                break

    return iterator


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------

@dataclass
class DownloadConfig:
    """All runtime parameters for a single download run."""

    lang: str
    max_docs: Optional[int]
    max_chars: int
    workers: int
    min_tokens: int
    max_tokens: int
    ocr_only: Optional[bool]
    verify_language: bool
    deduplicate: bool = True


class Downloader:
    """
    Orchestrates streaming, parallel filtering, and writing.

    Usage::

        writer = AsyncBufferedWriter(...)
        dl = Downloader(dl_cfg, writer, checkpoint_mgr)
        with ShutdownHandler() as sh:
            dl.run(shutdown_handler=sh)
    """

    def __init__(
        self,
        cfg: DownloadConfig,
        writer: AsyncBufferedWriter,
        checkpoint,  # CheckpointManager (avoid circular import with typing)
    ) -> None:
        self._cfg = cfg
        self._writer = writer
        self._checkpoint = checkpoint
        self._app_cfg = get_config()

    def run(self, shutdown_handler: Optional[ShutdownHandler] = None) -> int:
        """
        Download, filter, and write documents.

        Returns the total number of documents written in this session.
        """
        already_done = self._checkpoint.processed
        seen_hashes = self._checkpoint.get_seen_hashes()

        worker_cfg = WorkerConfig(
            min_tokens=self._cfg.min_tokens,
            max_tokens=self._cfg.max_tokens,
            max_chars=self._cfg.max_chars,
            ocr_only=self._cfg.ocr_only,
            verify_language=self._cfg.lang if self._cfg.verify_language else None,
            seen_hashes=seen_hashes,
        )

        raw_stream = _open_dataset_stream(
            dataset_name=self._app_cfg.dataset_name,
            lang=self._cfg.lang,
            hf_token=self._app_cfg.hf_token,
            cache_dir=self._app_cfg.hf_cache_dir,
            skip=already_done,
        )

        total_target = self._cfg.max_docs
        remaining = (total_target - already_done) if total_target else None

        session_written = 0
        batch_size = self._app_cfg.batch_size

        desc = f"[{self._cfg.lang}] downloading"
        pbar = tqdm(
            total=total_target,
            initial=already_done,
            unit="doc",
            desc=desc,
            dynamic_ncols=True,
            smoothing=0.05,
        )

        try:
            with mp.Pool(processes=self._cfg.workers) as pool:
                for raw_batch in batched(raw_stream, batch_size):
                    if shutdown_handler and shutdown_handler.requested:
                        logger.info("Graceful shutdown requested — stopping.")
                        break

                    if remaining is not None and not raw_batch:
                        break

                    # Trim batch if we're near the max_docs limit
                    if remaining is not None:
                        raw_batch = raw_batch[:remaining]

                    # Parallel processing
                    docs = _process_batch((raw_batch, worker_cfg))

                    if docs:
                        self._writer.enqueue(docs)
                        new_hashes = [text_hash(d.text) for d in docs]
                        self._checkpoint.add_seen_hashes(new_hashes)
                        session_written += len(docs)
                        pbar.update(len(docs))

                    self._checkpoint.processed = already_done + session_written
                    self._checkpoint.save()

                    if remaining is not None:
                        remaining -= len(raw_batch)
                        if remaining <= 0:
                            break

        finally:
            pbar.close()

        logger.info(
            "Session complete — written %d documents (total incl. resumed: %d).",
            session_written,
            self._checkpoint.processed,
        )
        return session_written
