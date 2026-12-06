import json
import os
import re
from typing import TypedDict

import numpy as np
from sentence_transformers import SentenceTransformer

from lib.constants import CACHE_DIR


class ChunkMetadata(TypedDict):
    movie_idx: int
    chunk_idx: int
    total_chunks: int


def semantic_chunk(
    text: str, max_chunk_size: int = 4, overlap: int = 0
) -> list[str]:
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")
    if overlap >= max_chunk_size:
        raise ValueError("overlap must be smaller than max_chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", cleaned)
        if sentence.strip()
    ]
    if not sentences:
        return []

    step = max_chunk_size - overlap
    chunks: list[str] = []
    start = 0

    while start < len(sentences):
        end = start + max_chunk_size
        chunks.append(" ".join(sentences[start:end]))
        if end >= len(sentences):
            break
        start += step

    return chunks


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.documents: list[dict] = []
        self.document_map: dict[int, dict] = {}

    def _set_documents(self, documents: list[dict]) -> None:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

    def generate_embedding(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise ValueError("Cannot generate embedding for empty text")
        embeddings = self.model.encode([text], show_progress_bar=False)
        return np.asarray(embeddings[0])


def verify_model() -> None:
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings: np.ndarray | None = None
        self.chunk_metadata: list[ChunkMetadata] | None = None
        self.chunk_embeddings_path = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
        self.chunk_metadata_path = os.path.join(CACHE_DIR, "chunk_metadata.json")

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self._set_documents(documents)

        all_chunks: list[str] = []
        chunk_metadata: list[ChunkMetadata] = []

        for movie_idx, doc in enumerate(self.documents):
            description = doc.get("description", "")
            if not description or not description.strip():
                continue

            doc_chunks = semantic_chunk(description, max_chunk_size=4, overlap=1)
            total_chunks = len(doc_chunks)

            for chunk_idx, chunk in enumerate(doc_chunks):
                all_chunks.append(chunk)
                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": total_chunks,
                    }
                )

        embeddings = self.model.encode(all_chunks, show_progress_bar=False)
        self.chunk_embeddings = np.asarray(embeddings)
        self.chunk_metadata = chunk_metadata

        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(self.chunk_embeddings_path, self.chunk_embeddings)
        with open(self.chunk_metadata_path, "w") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)},
                f,
                indent=2,
            )

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self._set_documents(documents)

        if os.path.exists(self.chunk_embeddings_path) and os.path.exists(
            self.chunk_metadata_path
        ):
            self.chunk_embeddings = np.load(self.chunk_embeddings_path)
            with open(self.chunk_metadata_path, "r") as f:
                metadata_payload = json.load(f)
            self.chunk_metadata = metadata_payload.get("chunks", [])
            return self.chunk_embeddings

        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError("Chunk embeddings and metadata must be loaded before searching")

        query_embedding = self.generate_embedding(query)
        chunk_scores: list[dict] = []

        for idx, chunk_embedding in enumerate(self.chunk_embeddings):
            meta = self.chunk_metadata[idx]
            score = cosine_similarity(chunk_embedding, query_embedding)
            chunk_scores.append(
                {
                    "chunk_idx": meta["chunk_idx"],
                    "movie_idx": meta["movie_idx"],
                    "score": score,
                }
            )

        best_movie_scores: dict[int, float] = {}
        for item in chunk_scores:
            movie_idx = item["movie_idx"]
            score = item["score"]
            if movie_idx not in best_movie_scores or score > best_movie_scores[movie_idx]:
                best_movie_scores[movie_idx] = score

        sorted_movies = sorted(
            best_movie_scores.items(), key=lambda pair: pair[1], reverse=True
        )[:limit]

        results: list[dict] = []
        for movie_idx, score in sorted_movies:
            doc = self.documents[movie_idx]
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc.get("description", "")[:100],
                    "score": round(score, 3),
                }
            )

        return results
