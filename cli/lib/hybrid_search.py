import os

from lib.keyword_search import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch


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

    def normalize(self, scores: list[float]) -> list[float]:
        return normalize_scores(scores)

    def _bm25_search(self, query: str, limit: int) -> list[tuple[dict, float]]:
        self.idx.load()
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

        bm25_raw_scores = [score for _, score in bm25_results]
        semantic_raw_scores = [item["score"] for item in semantic_results]

        bm25_norm_scores = self.normalize(bm25_raw_scores)
        semantic_norm_scores = self.normalize(semantic_raw_scores)

        combined: dict[int, dict] = {}

        for (doc, _), norm_score in zip(bm25_results, bm25_norm_scores):
            doc_id = doc["id"]
            full_doc = self.document_map.get(doc_id, doc)
            combined[doc_id] = {
                "id": doc_id,
                "title": full_doc["title"],
                "document": full_doc.get("description", ""),
                "bm25_score": norm_score,
                "semantic_score": 0.0,
                "score": 0.0,
            }

        for item, norm_score in zip(semantic_results, semantic_norm_scores):
            doc_id = item["id"]
            full_doc = self.document_map.get(doc_id)
            title = full_doc["title"] if full_doc else item["title"]
            description = (
                full_doc.get("description", "")
                if full_doc
                else item.get("document", "")
            )

            if doc_id not in combined:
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
            full_doc = self.document_map.get(doc_id, doc)
            score = rrf_score(rank, k=k)
            if doc_id not in combined:
                combined[doc_id] = {
                    "id": doc_id,
                    "title": full_doc["title"],
                    "document": full_doc.get("description", ""),
                    "bm25_rank": rank,
                    "semantic_rank": None,
                    "rrf_score": score,
                }
            else:
                combined[doc_id]["bm25_rank"] = rank
                combined[doc_id]["rrf_score"] += score

        for rank, item in enumerate(semantic_results, start=1):
            doc_id = item["id"]
            full_doc = self.document_map.get(doc_id)
            title = full_doc["title"] if full_doc else item["title"]
            description = (
                full_doc.get("description", "")
                if full_doc
                else item.get("document", "")
            )
            score = rrf_score(rank, k=k)
            if doc_id not in combined:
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
