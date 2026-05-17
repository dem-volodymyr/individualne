"""
Output writers for txt, jsonl, and csv formats.

Supports two modes:
  - single file: all documents appended to one file
  - per-document: each document saved as an individual file

All writes are atomic (write-to-temp then rename) and UTF-8 safe.
An async-style write queue is used so the downloader is never blocked
waiting for I/O.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import queue
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
import re

logger = logging.getLogger("finepdfs.writer")

_SENTINEL = object()  # signals the writer thread to stop


def get_safe_filename(text: str, doc_id: str, num_words: int = 5) -> str:
    """Бере перші слова тексту і робить з них безпечну назву файлу."""
    words = text.split()[:num_words]
    base_name = "_".join(words)

    # Видаляємо всі символи, які заборонені у назвах файлів (Windows/Linux)
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1F]', '', base_name).strip()

    # Якщо після очищення вийшла порожня строка
    if not safe_name:
        safe_name = "text"

    # Додаємо перші 6 символів унікального ID в кінець,
    # щоб уникнути конфлікту, якщо два різні тексти починаються однаково
    return f"{safe_name}_{doc_id[:6]}"
# ---------------------------------------------------------------------------
# Document record
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """Normalised document ready for writing."""

    doc_id: str
    text: str
    language: str
    source: str = ""
    is_ocr: bool = False
    char_count: int = 0
    token_estimate: int = 0

    def __post_init__(self) -> None:
        if not self.char_count:
            self.char_count = len(self.text)


# ---------------------------------------------------------------------------
# Abstract base writer
# ---------------------------------------------------------------------------

class BaseWriter(ABC):
    """Interface for all output writers."""

    def __init__(self, output_path: Path, per_document: bool = False) -> None:
        self.output_path = output_path
        self.per_document = per_document
        self._count = 0

    @abstractmethod
    def write_batch(self, documents: list[Document]) -> None:
        """Persist a batch of documents."""

    def write_one(self, doc: Document) -> None:
        self.write_batch([doc])

    @property
    def written(self) -> int:
        return self._count

    def close(self) -> None:  # noqa: B027  (intentionally empty default)
        pass


# ---------------------------------------------------------------------------
# TXT writer
# ---------------------------------------------------------------------------

class TxtWriter(BaseWriter):
    """
    Plain-text output.

    Single-file mode: documents separated by a blank line.
    Per-document mode: each doc saved as <doc_id>.txt
    """

    _SEPARATOR = "\n\n---\n\n"

    def __init__(self, output_path: Path, per_document: bool = False) -> None:
        super().__init__(output_path, per_document)
        if not per_document:
            output_path.parent.mkdir(parents=True, exist_ok=True)

    def write_batch(self, documents: list[Document]) -> None:
        if self.per_document:
            for doc in documents:
                self._write_single(doc)
        else:
            self._write_append(documents)
        self._count += len(documents)

    def _write_single(self, doc: Document) -> None:
        safe_name = get_safe_filename(doc.text, doc.doc_id)
        dest = self.output_path / f"{safe_name}.txt"

        dest.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(dest, doc.text)

    def _write_append(self, documents: list[Document]) -> None:
        with self.output_path.open("a", encoding="utf-8", errors="replace") as fh:
            for doc in documents:
                fh.write(doc.text)
                fh.write(self._SEPARATOR)


# ---------------------------------------------------------------------------
# JSONL writer
# ---------------------------------------------------------------------------

class JsonlWriter(BaseWriter):
    """
    JSON Lines output (one JSON object per line).

    Per-document mode: each doc saved as <doc_id>.jsonl (single-line)
    """

    def write_batch(self, documents: list[Document]) -> None:
        if self.per_document:
            for doc in documents:
                self._write_single(doc)
        else:
            self._write_append(documents)
        self._count += len(documents)

    def _doc_to_dict(self, doc: Document) -> dict:
        return {
            "id": doc.doc_id,
            "text": doc.text,
            "language": doc.language,
            "source": doc.source,
            "is_ocr": doc.is_ocr,
            "char_count": doc.char_count,
            "token_estimate": doc.token_estimate,
        }

    def _write_single(self, doc: Document) -> None:
        dest = self.output_path / f"{doc.doc_id}.jsonl"
        dest.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(dest, json.dumps(self._doc_to_dict(doc), ensure_ascii=False))

    def _write_append(self, documents: list[Document]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a", encoding="utf-8", errors="replace") as fh:
            for doc in documents:
                fh.write(json.dumps(self._doc_to_dict(doc), ensure_ascii=False))
                fh.write("\n")


# ---------------------------------------------------------------------------
# CSV writer
# ---------------------------------------------------------------------------

_CSV_FIELDS = ["id", "language", "source", "is_ocr", "char_count", "token_estimate", "text"]


class CsvWriter(BaseWriter):
    """
    CSV output with proper quoting and UTF-8 BOM for Excel compatibility.

    Per-document mode: each doc saved as <doc_id>.csv (header + one row)
    """

    def __init__(self, output_path: Path, per_document: bool = False) -> None:
        super().__init__(output_path, per_document)
        self._header_written = False
        if not per_document:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Check if file already exists (resume scenario)
            self._header_written = output_path.exists() and output_path.stat().st_size > 0

    def write_batch(self, documents: list[Document]) -> None:
        if self.per_document:
            for doc in documents:
                self._write_single(doc)
        else:
            self._write_append(documents)
        self._count += len(documents)

    def _row(self, doc: Document) -> dict:
        return {
            "id": doc.doc_id,
            "language": doc.language,
            "source": doc.source,
            "is_ocr": doc.is_ocr,
            "char_count": doc.char_count,
            "token_estimate": doc.token_estimate,
            "text": doc.text,
        }

    def _write_single(self, doc: Document) -> None:
        dest = self.output_path / f"{doc.doc_id}.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=_CSV_FIELDS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerow(self._row(doc))
        _atomic_write_text(dest, buf.getvalue())

    def _write_append(self, documents: list[Document]) -> None:
        with self.output_path.open("a", encoding="utf-8", errors="replace", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, quoting=csv.QUOTE_ALL)
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            for doc in documents:
                writer.writerow(self._row(doc))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_writer(
    fmt: str,
    output: Path,
    per_document: bool = False,
) -> BaseWriter:
    """
    Instantiate the correct writer for *fmt*.

    Args:
        fmt: One of "txt", "jsonl", "csv".
        output: File path (single mode) or directory (per-document mode).
        per_document: If True, write each document to its own file.
    """
    fmt = fmt.lower()
    if per_document:
        output.mkdir(parents=True, exist_ok=True)

    mapping: dict[str, type[BaseWriter]] = {
        "txt": TxtWriter,
        "jsonl": JsonlWriter,
        "csv": CsvWriter,
    }
    if fmt not in mapping:
        raise ValueError(f"Unsupported format '{fmt}'. Choose from: {', '.join(mapping)}")
    return mapping[fmt](output, per_document=per_document)


# ---------------------------------------------------------------------------
# Async buffered writer (runs in a background thread)
# ---------------------------------------------------------------------------

class AsyncBufferedWriter:
    """
    Wraps a BaseWriter and offloads I/O to a daemon thread.

    The main thread enqueues batches; the background thread drains and
    writes them.  This prevents the downloader from stalling on disk I/O.
    """

    def __init__(self, writer: BaseWriter, maxsize: int = 2000) -> None:
        self._writer = writer
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._worker, daemon=True, name="writer-thread")
        self._error: Optional[Exception] = None
        self._thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enqueue(self, documents: Iterable[Document]) -> None:
        """Add documents to the write queue (blocks if queue is full)."""
        self._raise_if_error()
        batch = list(documents)
        if batch:
            self._queue.put(batch)

    def flush_and_close(self, timeout: float = 120.0) -> None:
        """Block until all queued documents are written, then stop."""
        self._queue.put(_SENTINEL)
        self._thread.join(timeout=timeout)
        self._raise_if_error()
        self._writer.close()

    @property
    def written(self) -> int:
        return self._writer.written

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if item is _SENTINEL:
                self._queue.task_done()
                break

            try:
                self._writer.write_batch(item)
            except Exception as exc:  # noqa: BLE001
                logger.error("Writer thread error: %s", exc)
                self._error = exc
                break
            finally:
                self._queue.task_done()

    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Writer thread failed: {self._error}") from self._error


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, content: str) -> None:
    """Write *content* to *path* atomically using a sibling temp file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(content, encoding="utf-8", errors="replace")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
