import os

# Paths
DATA_DIR = os.environ.get("SEARCH_DATA_DIR", "data")
CACHE_DIR = os.environ.get("SEARCH_CACHE_DIR", "cache")
MOVIES_PATH = os.path.join(DATA_DIR, "movies.json")
STOPWORDS_PATH = os.path.join(DATA_DIR, "stopwords.txt")

# BM25 defaults
BM25_K1 = 1.5
BM25_B = 0.75

# Search defaults
DEFAULT_LIMIT = 5
DEFAULT_ALPHA = 0.5
DEFAULT_RRF_K = 60
CANDIDATE_MULTIPLIER = 500
RERANK_CANDIDATE_MULTIPLIER = 5

# Models
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
CROSS_ENCODER_MODEL_NAME = os.environ.get(
    "CROSS_ENCODER_MODEL_NAME", "cross-encoder/ms-marco-TinyBERT-L2-v2"
)

# OpenRouter / LLM settings
OPENROUTER_BASE_URL = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "30.0"))
LLM_MAX_RETRIES = 3
LLM_RETRY_SLEEP_SECONDS = 3.0

# Logging
DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
