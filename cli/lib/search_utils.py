import argparse
import json
import logging
import os
import string
import sys
from typing import Any

from lib.constants import (
    DEFAULT_LOG_DATEFMT,
    DEFAULT_LOG_FORMAT,
    MOVIES_PATH,
    STOPWORDS_PATH,
)

logger = logging.getLogger(__name__)


class SearchError(Exception):
    """Base exception for all search-related errors."""


class DataLoadError(SearchError):
    """Raised when required dataset files are missing, unreadable, or malformed."""


class IndexNotFoundError(SearchError, FileNotFoundError):
    """Raised when a required search index or cache file does not exist."""


class ConfigurationError(SearchError):
    """Raised when required environment variables or settings are invalid/missing."""


class ModelLoadError(SearchError):
    """Raised when an ML embedding or re-ranking model fails to load or run."""


class ExternalAPIError(SearchError):
    """Raised when an external LLM API request fails."""


def add_logging_arguments(
    parser: argparse.ArgumentParser, *, suppress_defaults: bool = False
) -> None:
    """Attach standard verbosity and log-file options to a parser or subparser."""
    group = parser.add_argument_group("logging options")
    default_false = argparse.SUPPRESS if suppress_defaults else False
    default_none = argparse.SUPPRESS if suppress_defaults else None

    group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=default_false,
        help="Enable INFO-level operational logs on stderr",
    )
    group.add_argument(
        "--debug",
        action="store_true",
        default=default_false,
        help="Enable DEBUG-level logs and full error tracebacks on stderr",
    )
    group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=default_false,
        help="Suppress WARNING logs (only show ERROR and above)",
    )
    group.add_argument(
        "--log-file",
        type=str,
        default=default_none,
        metavar="PATH",
        help="Optional file path to write logs in addition to stderr",
    )


def configure_logging(
    *,
    verbose: bool = False,
    debug: bool = False,
    quiet: bool = False,
    log_file: str | None = None,
) -> None:
    """Configure root logging to stderr (keeping stdout clean for CLI output)."""
    if debug:
        level = logging.DEBUG
    elif verbose:
        level = logging.INFO
    elif quiet:
        level = logging.ERROR
    else:
        level = logging.WARNING

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        try:
            log_dir = os.path.dirname(log_file)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        except OSError as err:
            print(
                f"Warning: could not open log file '{log_file}': {err}",
                file=sys.stderr,
            )

    logging.basicConfig(
        level=level,
        format=DEFAULT_LOG_FORMAT,
        datefmt=DEFAULT_LOG_DATEFMT,
        handlers=handlers,
        force=True,
    )

    # Keep noisy third-party libraries calm unless debugging
    if level > logging.DEBUG:
        for noisy_logger in (
            "httpx",
            "httpcore",
            "openai",
            "sentence_transformers",
            "transformers",
            "urllib3",
        ):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def extract_movies_list(movies_data: Any) -> list[dict[str, Any]]:
    """Normalize movie JSON payload into a validated list of movie dictionaries."""
    if isinstance(movies_data, dict) and isinstance(movies_data.get("movies"), list):
        movies = movies_data["movies"]
    elif isinstance(movies_data, list):
        movies = movies_data
    else:
        raise DataLoadError(
            "Invalid movies dataset format: expected a list or a dict with a 'movies' list."
        )

    return movies


def load_movies(path: str = MOVIES_PATH) -> dict[str, Any] | list[dict[str, Any]]:
    """Load movie records from JSON with clear error reporting."""
    logger.debug("Loading movies from %s", path)
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError as err:
        raise DataLoadError(
            f"Movies dataset not found at '{path}'. Ensure the data directory is present."
        ) from err
    except json.JSONDecodeError as err:
        raise DataLoadError(
            f"Movies dataset at '{path}' contains invalid JSON (line {err.lineno}): {err.msg}"
        ) from err
    except OSError as err:
        raise DataLoadError(f"Failed to read movies dataset at '{path}': {err}") from err

    # Validate structure early
    movies_list = extract_movies_list(data)
    logger.info("Loaded %d movie records from %s", len(movies_list), path)
    return data


def load_stopwords(path: str = STOPWORDS_PATH) -> list[str]:
    """Load and normalize stopwords from a newline-delimited text file."""
    logger.debug("Loading stopwords from %s", path)
    table = str.maketrans("", "", string.punctuation)
    try:
        with open(path, "r", encoding="utf-8") as file:
            stopwords = [
                line.strip().lower().translate(table)
                for line in file.read().splitlines()
                if line.strip()
            ]
    except FileNotFoundError as err:
        raise DataLoadError(
            f"Stopwords file not found at '{path}'. Ensure the data directory is present."
        ) from err
    except OSError as err:
        raise DataLoadError(f"Failed to read stopwords file at '{path}': {err}") from err

    logger.debug("Loaded %d stopwords", len(stopwords))
    return stopwords
