"""
Shared utilities: logging setup, checkpoint management, retry decorator,
progress helpers, and miscellaneous helpers.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Generator, Iterator, Optional, TypeVar

from config import get_config

F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure root logger with file + console handlers."""
    cfg = get_config()
    level = logging.DEBUG if verbose else getattr(logging, cfg.log_level, logging.INFO)

    log_file = cfg.log_dir / "downloader.log"
    fmt = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"

    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    # Silence noisy third-party loggers
    for noisy in ("urllib3", "filelock", "datasets", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return logging.getLogger("finepdfs")


logger = logging.getLogger("finepdfs.utils")

# ---------------------------------------------------------------------------
# Retry decorator
# ---------------------------------------------------------------------------

def retry(
    max_attempts: Optional[int] = None,
    delay: Optional[float] = None,
    backoff: Optional[float] = None,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """
    Exponential-backoff retry decorator.

    Args:
        max_attempts: Override config.max_retries.
        delay: Initial sleep in seconds.
        backoff: Multiplier applied after each failure.
        exceptions: Exception types to catch and retry.
    """

    def decorator(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            cfg = get_config()
            attempts = max_attempts or cfg.max_retries
            wait = delay if delay is not None else cfg.retry_delay
            mult = backoff if backoff is not None else cfg.retry_backoff

            last_exc: Optional[Exception] = None
            for attempt in range(1, attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt == attempts:
                        break
                    sleep_time = wait * (mult ** (attempt - 1))
                    logger.warning(
                        "Attempt %d/%d failed for %s: %s — retrying in %.1fs",
                        attempt,
                        attempts,
                        fn.__name__,
                        exc,
                        sleep_time,
                    )
                    time.sleep(sleep_time)

            logger.error("All %d attempts failed for %s.", attempts, fn.__name__)
            raise last_exc  # type: ignore[misc]

        return wrapper  # type: ignore[return-value]

    return decorator


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Persist and restore the number of processed documents so a run can
    resume after an interruption.
    """

    def __init__(self, run_id: str) -> None:
        cfg = get_config()
        self._path = cfg.checkpoint_dir / f"{run_id}.json"
        self._data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self._path.exists():
            try:
                with self._path.open(encoding="utf-8") as fh:
                    data = json.load(fh)
                logger.info("Resumed from checkpoint %s (docs=%d)", self._path, data.get("processed", 0))
                return data
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Corrupt checkpoint %s — starting fresh: %s", self._path, exc)
        return {"processed": 0, "seen_hashes": []}

    def save(self) -> None:
        """Atomically write checkpoint to disk."""
        tmp = self._path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(self._data, fh)
        tmp.replace(self._path)

    @property
    def processed(self) -> int:
        return int(self._data.get("processed", 0))

    @processed.setter
    def processed(self, value: int) -> None:
        self._data["processed"] = value

    def get_seen_hashes(self) -> set[str]:
        return set(self._data.get("seen_hashes", []))

    def add_seen_hashes(self, hashes: list[str]) -> None:
        existing: list[str] = self._data.setdefault("seen_hashes", [])
        existing.extend(hashes)
        # Keep memory bounded — store only last 500 k hashes
        if len(existing) > 500_000:
            self._data["seen_hashes"] = existing[-500_000:]


def build_run_id(lang: str, output_format: str, output: str) -> str:
    """Stable identifier for a (lang, format, output) combination."""
    key = f"{lang}_{output_format}_{output}"
    return hashlib.md5(key.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

class ShutdownHandler:
    """Context manager that catches SIGINT / SIGTERM and sets a flag."""

    def __init__(self) -> None:
        self.requested = False

    def __enter__(self) -> "ShutdownHandler":
        signal.signal(signal.SIGINT, self._handler)
        signal.signal(signal.SIGTERM, self._handler)
        return self

    def __exit__(self, *_: Any) -> None:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    def _handler(self, signum: int, frame: Any) -> None:  # noqa: ARG002
        logger.warning("Shutdown signal received — finishing current batch…")
        self.requested = True


# ---------------------------------------------------------------------------
# Text / token helpers
# ---------------------------------------------------------------------------

def approximate_token_count(text: str) -> int:
    """
    Fast approximation: 1 token ≈ 4 characters for Latin scripts,
    ~2 characters for CJK / Cyrillic-heavy text.
    """
    return max(1, len(text) // 3)


def truncate_text(text: str, max_chars: int) -> str:
    """Truncate *text* to at most *max_chars* characters at a word boundary."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    return truncated[:last_space] if last_space > max_chars * 0.8 else truncated


def text_hash(text: str) -> str:
    """MD5 hex digest of UTF-8 encoded text (fast enough for dedup)."""
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()


def clean_text(text: str) -> str:
    """
    Remove null bytes and normalize line endings.
    Does NOT strip content — filtering is handled by filters.py.
    """
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


# ---------------------------------------------------------------------------
# Lazy batching
# ---------------------------------------------------------------------------

def batched(iterable: Iterator[Any], size: int) -> Generator[list[Any], None, None]:
    """Yield successive *size*-element lists from *iterable*."""
    batch: list[Any] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
