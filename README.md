# Movie Search Engine

CLI search engine over a movie catalog combining BM25 keyword retrieval, chunked semantic search, Reciprocal Rank Fusion (RRF), and LLM or cross-encoder re-ranking.

## Setup

Install dependencies (`nltk`, `numpy`, `sentence-transformers`, `openai`, `python-dotenv`), then add an OpenRouter key to `.env` if you plan to use query enhancement or LLM re-ranking:

```bash
OPENROUTER_API_KEY=your_key_here
```

Build the local inverted index and chunk embeddings (stored in `cache/`):

```bash
python -m cli.keyword_search_cli build
python -m cli.semantic_search_cli embed-chunks
```

## Usage

### Keyword Search (BM25 / TF-IDF)

```bash
python -m cli.keyword_search_cli search "space exploration"
python -m cli.keyword_search_cli bm25search "space exploration" --limit 5
python -m cli.keyword_search_cli tfidf 12 "space"
```

### Semantic Search

Uses `all-MiniLM-L6-v2` over 4-sentence overlapping chunks.

```bash
python -m cli.semantic_search_cli search-chunked "family animated bear movie" --limit 5
python -m cli.semantic_search_cli verify
```

### Hybrid Search & Re-ranking

Weighted score fusion:

```bash
python -m cli.hybrid_search_cli weighted-search "heist in paris" --alpha 0.5 --limit 5
```

Reciprocal Rank Fusion with optional query enhancement (`spell`, `rewrite`) and re-ranking (`individual`, `batch`, `cross_encoder`):

```bash
python -m cli.hybrid_search_cli rrf-search "bear in london with marmalade" -k 60 --limit 5
python -m cli.hybrid_search_cli rrf-search "bear in london" --enhance rewrite --rerank-method batch
python -m cli.hybrid_search_cli rrf-search "scary shark movie" --rerank-method cross_encoder
```

Cross-encoder re-ranking runs locally via `cross-encoder/ms-marco-TinyBERT-L2-v2` and does not require an API key.

## Structure

```text
cli/
  keyword_search_cli.py   # Index build, TF/IDF, and BM25 commands
  semantic_search_cli.py  # Chunking, embedding, and vector search commands
  hybrid_search_cli.py    # Weighted fusion, RRF, query enhancement, and re-ranking
lib/
  keyword_search.py       # InvertedIndex, stemming/tokenization, BM25 scoring
  semantic_search.py      # Sentence chunking and vectorized cosine search
  hybrid_search.py        # Normalization, RRF, OpenRouter calls, CrossEncoder
  search_utils.py         # Movie dataset and stopword loaders
  constants.py            # BM25 parameters and cache paths
cache/                    # Pickled index files and .npy/.json chunk embeddings
```
