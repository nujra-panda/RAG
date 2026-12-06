import json
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from lib.keyword_search import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"
_cross_encoder_cache: dict[str, Any] = {}


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if max_score == min_score:
        return [1.0 for _ in scores]

    spread = max_score - min_score
    return [(score - min_score) / spread for score in scores]


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score


def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


def _get_openrouter_client() -> OpenAI:
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def _get_cross_encoder(model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> Any:
    if model_name not in _cross_encoder_cache:
        from sentence_transformers import CrossEncoder

        _cross_encoder_cache[model_name] = CrossEncoder(model_name)
    return _cross_encoder_cache[model_name]


def enhance_query(query: str, method: str) -> str:
    client = _get_openrouter_client()

    match method:
        case "spell":
            prompt = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.

User query: "{query}"
"""
        case "rewrite":
            prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (fewer than 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""
        case _:
            raise ValueError(f"Unknown query enhancement method: {method}")

    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )

    enhanced = (response.choices[0].message.content or "").strip()
    if len(enhanced) >= 2 and enhanced[0] == enhanced[-1] and enhanced[0] in ('"', "'"):
        enhanced = enhanced[1:-1].strip()

    return enhanced if enhanced else query


def _parse_rerank_score(text: str) -> float:
    cleaned = text.strip()
    match = re.search(r"\b(10(?:\.0+)?|[0-9](?:\.[0-9]+)?)\b", cleaned)
    if not match:
        raise ValueError(f"Could not parse numeric 0-10 score from response: {text!r}")
    return float(match.group(1))


def _parse_batch_ranking(text: str, valid_ids: set[int]) -> list[int]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())

    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\[[^\]]*\]", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not locate JSON list in response: {text!r}")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON list of document IDs, got {type(parsed).__name__}")

    ranked_ids: list[int] = []
    seen: set[int] = set()
    for item in parsed:
        try:
            doc_id = int(item)
        except (TypeError, ValueError):
            continue
        if doc_id in valid_ids and doc_id not in seen:
            seen.add(doc_id)
            ranked_ids.append(doc_id)

    if valid_ids and not ranked_ids:
        raise ValueError(f"No valid document IDs found in response: {text!r}")

    return ranked_ids


def rerank_individual(
    query: str,
    results: list[dict],
    sleep_seconds: float = 3.0,
    max_retries: int = 5,
) -> list[dict]:
    if not results:
        return []

    client = _get_openrouter_client()
    scored_results: list[dict] = []

    for idx, doc in enumerate(results):
        if idx > 0 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

        prompt = f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]

        llm_score = 0.0
        for attempt in range(max_retries):
            try:
                response = client.chat.completions.create(
                    model="openrouter/free",
                    messages=messages,
                )
                raw_content = response.choices[0].message.content or ""
                llm_score = _parse_rerank_score(raw_content)
                break
            except Exception:
                if attempt < max_retries - 1:
                    time.sleep(sleep_seconds)

        updated = dict(doc)
        updated["rerank_score"] = llm_score
        scored_results.append(updated)

    scored_results.sort(
        key=lambda item: (item["rerank_score"], item.get("rrf_score", 0.0)),
        reverse=True,
    )
    return scored_results


def rerank_batch(
    query: str,
    results: list[dict],
    sleep_seconds: float = 3.0,
    max_retries: int = 5,
) -> list[dict]:
    if not results:
        return []

    client = _get_openrouter_client()
    doc_by_id = {doc["id"]: doc for doc in results}
    valid_ids = set(doc_by_id.keys())

    doc_list_str = "\n".join(
        f"ID: {doc['id']} - {doc.get('title', '')}: {doc.get('document', '')}"
        for doc in results
    )

    prompt = f"""Rank these movies by relevance to the search query.

Query: "{query}"

Movies:
{doc_list_str}

Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

[75, 12, 34, 2, 1]
"""

    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]

    ranked_ids: list[int] = []
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="openrouter/free",
                messages=messages,
            )
            raw_content = response.choices[0].message.content or ""
            ranked_ids = _parse_batch_ranking(raw_content, valid_ids)
            break
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(sleep_seconds)

    # Append any candidates omitted by the LLM while preserving original RRF order
    seen = set(ranked_ids)
    for doc in results:
        if doc["id"] not in seen:
            ranked_ids.append(doc["id"])

    reranked: list[dict] = []
    for rank, doc_id in enumerate(ranked_ids, start=1):
        updated = dict(doc_by_id[doc_id])
        updated["rerank_rank"] = rank
        reranked.append(updated)

    return reranked


def rerank_cross_encoder(
    query: str,
    results: list[dict],
    model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
) -> list[dict]:
    if not results:
        return []

    cross_encoder = _get_cross_encoder(model_name)
    pairs = [
        [query, f"{doc.get('title', '')} - {doc.get('document', '')}"]
        for doc in results
    ]
    scores = cross_encoder.predict(pairs)

    scored_results: list[dict] = []
    for doc, score in zip(results, scores):
        updated = dict(doc)
        updated["cross_encoder_score"] = float(score)
        scored_results.append(updated)

    scored_results.sort(
        key=lambda item: (item["cross_encoder_score"], item.get("rrf_score", 0.0)),
        reverse=True,
    )
    return scored_results


def rerank_results(query: str, results: list[dict], method: str) -> list[dict]:
    match method:
        case "individual":
            return rerank_individual(query, results)
        case "batch":
            return rerank_batch(query, results)
        case "cross_encoder":
            return rerank_cross_encoder(query, results)
        case _:
            raise ValueError(f"Unknown rerank method: {method}")


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()
        else:
            self.idx.load()

    def normalize(self, scores: list[float]) -> list[float]:
        return normalize_scores(scores)

    def _resolve_doc_fields(self, doc_id: int, fallback: dict) -> tuple[str, str]:
        full_doc = self.document_map.get(doc_id)
        if full_doc:
            return full_doc["title"], full_doc.get("description", "")
        return fallback.get("title", ""), fallback.get(
            "description", fallback.get("document", "")
        )

    def _bm25_search(self, query: str, limit: int) -> list[tuple[dict, float]]:
        return self.idx.bm25_search(query, limit)

    def _semantic_search(self, query: str, limit: int) -> list[dict]:
        if hasattr(self.semantic_search, "search"):
            return self.semantic_search.search(query, limit=limit)
        return self.semantic_search.search_chunks(query, limit=limit)

    def weighted_search(
        self, query: str, alpha: float = 0.5, limit: int = 5
    ) -> list[dict]:
        candidate_limit = limit * 500

        bm25_results = self._bm25_search(query, candidate_limit)
        semantic_results = self._semantic_search(query, candidate_limit)

        bm25_norm_scores = self.normalize([score for _, score in bm25_results])
        semantic_norm_scores = self.normalize(
            [item["score"] for item in semantic_results]
        )

        combined: dict[int, dict] = {}

        for (doc, _), norm_score in zip(bm25_results, bm25_norm_scores):
            doc_id = doc["id"]
            title, description = self._resolve_doc_fields(doc_id, doc)
            combined[doc_id] = {
                "id": doc_id,
                "title": title,
                "document": description,
                "bm25_score": norm_score,
                "semantic_score": 0.0,
                "score": 0.0,
            }

        for item, norm_score in zip(semantic_results, semantic_norm_scores):
            doc_id = item["id"]
            if doc_id not in combined:
                title, description = self._resolve_doc_fields(doc_id, item)
                combined[doc_id] = {
                    "id": doc_id,
                    "title": title,
                    "document": description,
                    "bm25_score": 0.0,
                    "semantic_score": norm_score,
                    "score": 0.0,
                }
            else:
                combined[doc_id]["semantic_score"] = norm_score

        for entry in combined.values():
            entry["score"] = hybrid_score(
                entry["bm25_score"], entry["semantic_score"], alpha=alpha
            )

        ranked = sorted(
            combined.values(), key=lambda item: item["score"], reverse=True
        )
        return ranked[:limit]

    def rrf_search(self, query: str, k: int = 60, limit: int = 5) -> list[dict]:
        candidate_limit = limit * 500

        bm25_results = self._bm25_search(query, candidate_limit)
        semantic_results = self._semantic_search(query, candidate_limit)

        combined: dict[int, dict] = {}

        for rank, (doc, _) in enumerate(bm25_results, start=1):
            doc_id = doc["id"]
            score = rrf_score(rank, k=k)
            if doc_id not in combined:
                title, description = self._resolve_doc_fields(doc_id, doc)
                combined[doc_id] = {
                    "id": doc_id,
                    "title": title,
                    "document": description,
                    "bm25_rank": rank,
                    "semantic_rank": None,
                    "rrf_score": score,
                }
            else:
                combined[doc_id]["bm25_rank"] = rank
                combined[doc_id]["rrf_score"] += score

        for rank, item in enumerate(semantic_results, start=1):
            doc_id = item["id"]
            score = rrf_score(rank, k=k)
            if doc_id not in combined:
                title, description = self._resolve_doc_fields(doc_id, item)
                combined[doc_id] = {
                    "id": doc_id,
                    "title": title,
                    "document": description,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf_score": score,
                }
            else:
                combined[doc_id]["semantic_rank"] = rank
                combined[doc_id]["rrf_score"] += score

        ranked = sorted(
            combined.values(), key=lambda entry: entry["rrf_score"], reverse=True
        )
        return ranked[:limit]
