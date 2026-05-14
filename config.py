"""
Configuration management for finepdfs downloader.
Loads settings from environment variables and .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Central configuration for the downloader pipeline."""

    # HuggingFace
    dataset_name: str = "HuggingFaceFW/finepdfs"
    hf_token: Optional[str] = field(default_factory=lambda: os.getenv("HF_TOKEN"))
    hf_cache_dir: Optional[str] = field(
        default_factory=lambda: os.getenv("HF_CACHE_DIR")
    )

    # Network
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "5"))
    )
    retry_delay: float = field(
        default_factory=lambda: float(os.getenv("RETRY_DELAY", "2.0"))
    )
    retry_backoff: float = field(
        default_factory=lambda: float(os.getenv("RETRY_BACKOFF", "2.0"))
    )
    request_timeout: int = field(
        default_factory=lambda: int(os.getenv("REQUEST_TIMEOUT", "60"))
    )

    # Processing
    batch_size: int = field(
        default_factory=lambda: int(os.getenv("BATCH_SIZE", "500"))
    )
    write_buffer_size: int = field(
        default_factory=lambda: int(os.getenv("WRITE_BUFFER_SIZE", "1000"))
    )
    queue_maxsize: int = field(
        default_factory=lambda: int(os.getenv("QUEUE_MAXSIZE", "2000"))
    )

    # Filtering defaults
    default_min_tokens: int = field(
        default_factory=lambda: int(os.getenv("MIN_TOKENS", "10"))
    )
    default_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS", "100000"))
    )

    # Paths
    output_dir: Path = field(
        default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "outputs"))
    )
    checkpoint_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CHECKPOINT_DIR", ".checkpoints"))
    )
    log_dir: Path = field(
        default_factory=lambda: Path(os.getenv("LOG_DIR", "logs"))
    )

    # Logging
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


# Singleton
_config: Optional[Config] = None


def get_config() -> Config:
    """Return the global Config singleton."""
    global _config
    if _config is None:
        _config = Config()
    return _config
