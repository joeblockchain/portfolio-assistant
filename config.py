"""Configuration management for the RAG job-search assistant.

Loads environment variables (optionally from a local ``.env`` file) and
exposes a single :class:`Config` object holding every tunable parameter
used by the application.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Project root is the directory that contains this file.
BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env if it exists (harmless when it does not).
load_dotenv(BASE_DIR / ".env")


def _get_int(name: str, default: int) -> int:
    """Read an integer environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    """Read a float environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Central configuration for the application.

    Every value can be overridden through environment variables or a
    ``.env`` file placed next to this module.
    """

    # --- DeepSeek API -------------------------------------------------
    deepseek_api_key: str = field(
        default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", "")
    )
    deepseek_base_url: str = field(
        default_factory=lambda: os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
        )
    )
    # Embedding backend: "local" (sentence-transformers, fully offline after
    # the first model download) or "api" (DeepSeek /embeddings endpoint).
    embedding_backend: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_BACKEND", "local").lower()
    )
    # Model used by the active embedding backend:
    #   local -> a sentence-transformers model (e.g. all-MiniLM-L6-v2)
    #   api   -> a DeepSeek embedding model name
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    # Chat model for answer generation (must be a DeepSeek chat model).
    chat_model: str = field(
        default_factory=lambda: os.getenv("CHAT_MODEL", "deepseek-v4-flash")
    )
    request_timeout: int = field(
        default_factory=lambda: _get_int("REQUEST_TIMEOUT", 60)
    )

    # --- Data source --------------------------------------------------
    portfolio_file: Path = field(
        default_factory=lambda: Path(
            os.getenv("PORTFOLIO_FILE", str(BASE_DIR / "my_portfolio.txt"))
        )
    )

    # --- Local Qdrant ------------------------------------------------
    # Qdrant runs in embedded (local) mode and persists data to this
    # directory. No separate Qdrant server or Docker installation is
    # required - the directory is created automatically on first use.
    qdrant_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_data"))
        )
    )
    collection_name: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION", "portfolio")
    )

    # --- Chunking & retrieval ----------------------------------------
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 500))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 50))
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 24))
    score_threshold: float = field(
        default_factory=lambda: _get_float("SCORE_THRESHOLD", 0.0)
    )
    embed_batch_size: int = field(
        default_factory=lambda: _get_int("EMBED_BATCH_SIZE", 16)
    )


def get_config() -> Config:
    """Return the application-wide configuration."""
    return Config()
