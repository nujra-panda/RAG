import collections
import math
import os
import pickle
import string
from collections.abc import Collection

from nltk.stem import PorterStemmer

from lib.constants import BM25_B, BM25_K1, CACHE_DIR
from lib.search_utils import load_movies, load_stopwords

_STEMMER = PorterStemmer()
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def tokenize_text(text: str, stopwords: Collection[str]) -> list[str]:
    stopword_set = stopwords if isinstance(stopwords, (set, frozenset)) else set(stopwords)
    cleaned = text.lower().translate(_PUNCTUATION_TABLE)
    return [
        _STEMMER.stem(word)
        for word in cleaned.split()
        if word not in stopword_set
    ]


def tokenize_term(term: str) -> str:
    tokens = tokenize_text(term, ())
    if len(tokens) != 1:
        raise ValueError(
            f"Expected exactly 1 token for term {term!r}, got {len(tokens)}"
        )
    return tokens[0]


class InvertedIndex:
    def __init__(self) -> None:
        self.index: dict[str, set[int]] = {}
        self.docmap: dict[int, dict] = {}
        self.term_frequencies: dict[int, collections.Counter[str]] = {}
        self.doc_lengths: dict[int, int] = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def _cache_files(self) -> tuple[tuple[str, str], ...]:
        return (
            (self.index_path, "index"),
            (self.docmap_path, "docmap"),
            (self.tf_path, "term_frequencies"),
            (self.doc_lengths_path, "doc_lengths"),
        )

    def __add_document(self, doc_id: int, text: str) -> None:
        counter = self.term_frequencies.setdefault(doc_id, collections.Counter())
        tokens = tokenize_text(text, ())
        self.doc_lengths[doc_id] = len(tokens)

        for token in tokens:
            self.index.setdefault(token, set()).add(doc_id)

        counter.update(tokens)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term: str) -> list[int]:
        if term not in self.index:
            return []
        return sorted(self.index[term])

    def get_tf(self, doc_id: int, term: str) -> int:
        counter = self.term_frequencies.get(doc_id)
        return counter[term] if counter else 0

    def get_bm25_tf(
        self,
        doc_id: int,
        term: str,
        k1: float = BM25_K1,
        b: float = BM25_B,
        avg_doc_length: float | None = None,
    ) -> float:
        tf = self.get_tf(doc_id, term)
        if tf == 0:
            return 0.0

        avg_len = (
            self.__get_avg_doc_length() if avg_doc_length is None else avg_doc_length
        )
        doc_length = self.doc_lengths.get(doc_id, 0)
        length_norm = 1 - b + b * (doc_length / avg_len) if avg_len > 0 else 1.0

        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_idf(self, term: str) -> float:
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index.get(term, ()))
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))

    def get_bm25_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        df = len(self.index.get(term, ()))
        return math.log((doc_count - df + 0.5) / (df + 0.5) + 1)

    def bm25(self, doc_id: int, term: str) -> float:
        return self.get_bm25_tf(doc_id, term) * self.get_bm25_idf(term)

    def bm25_search(self, query: str, limit: int = 5) -> list[tuple[dict, float]]:
        stopwords = load_stopwords()
        query_tokens = tokenize_text(query, stopwords)
        if not query_tokens:
            return []

        avg_doc_length = self.__get_avg_doc_length()
        scores: dict[int, float] = collections.defaultdict(float)

        for token in query_tokens:
            matching_docs = self.index.get(token)
            if not matching_docs:
                continue
            idf = self.get_bm25_idf(token)
            for doc_id in matching_docs:
                tf_score = self.get_bm25_tf(
                    doc_id, token, avg_doc_length=avg_doc_length
                )
                scores[doc_id] += tf_score * idf

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [(self.docmap[doc_id], score) for doc_id, score in ranked[:limit]]

    def build(self) -> None:
        movies = load_movies()
        movie_list = (
            movies["movies"]
            if isinstance(movies, dict) and "movies" in movies
            else movies
        )
        for movie in movie_list:
            doc_id = movie["id"]
            self.docmap[doc_id] = movie
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id, text)

    def save(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        for path, attr_name in self._cache_files():
            with open(path, "wb") as file:
                pickle.dump(getattr(self, attr_name), file)

    def load(self) -> None:
        for path, attr_name in self._cache_files():
            with open(path, "rb") as file:
                setattr(self, attr_name, pickle.load(file))


def _load_index() -> InvertedIndex:
    inverted_index = InvertedIndex()
    inverted_index.load()
    return inverted_index


def build_command() -> None:
    inverted_index = InvertedIndex()
    inverted_index.build()
    inverted_index.save()


def tf_command(doc_id: int, term: str) -> int:
    tokenized_term = tokenize_term(term)
    return _load_index().get_tf(doc_id, tokenized_term)


def bm25_tf_command(
    doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B
) -> float:
    tokenized_term = tokenize_term(term)
    return _load_index().get_bm25_tf(doc_id, tokenized_term, k1=k1, b=b)


def idf_command(term: str) -> float:
    tokenized_term = tokenize_term(term)
    return _load_index().get_idf(tokenized_term)


def bm25_idf_command(term: str) -> float:
    tokenized_term = tokenize_term(term)
    return _load_index().get_bm25_idf(tokenized_term)


def tfidf_command(document_id: int, term: str) -> float:
    tokenized_term = tokenize_term(term)
    inverted_index = _load_index()
    return inverted_index.get_tf(document_id, tokenized_term) * inverted_index.get_idf(
        tokenized_term
    )


def bm25_search_command(query: str, limit: int = 5) -> list[tuple[dict, float]]:
    return _load_index().bm25_search(query, limit=limit)


def search_command(
    query: str, stopwords: Collection[str], limit: int = 5
) -> list[dict]:
    inverted_index = _load_index()
    query_tokens = tokenize_text(query, stopwords)
    seen_ids: set[int] = set()
    results: list[dict] = []

    for token in query_tokens:
        for doc_id in inverted_index.get_documents(token):
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                results.append(inverted_index.docmap[doc_id])
                if len(results) >= limit:
                    return results

    return results
