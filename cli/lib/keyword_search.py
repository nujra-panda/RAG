import collections
import math
import os
import pickle
import string

from nltk.stem import PorterStemmer

from lib.constants import BM25_B, BM25_K1, CACHE_DIR
from lib.search_utils import load_movies, load_stopwords

stemmer = PorterStemmer()


def tokenize_text(text, stopwords):
    table = str.maketrans("", "", string.punctuation)

    text = text.lower()
    text = text.translate(table)

    tokens = text.split()

    tokens = [word for word in tokens if word not in stopwords]
    tokens = [stemmer.stem(word) for word in tokens]

    return tokens


def tokenize_term(term):
    tokens = tokenize_text(term, [])
    if len(tokens) != 1:
        raise ValueError(
            f"Expected exactly 1 token for term {term!r}, got {len(tokens)}"
        )
    return tokens[0]


class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.tf_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id, text):
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = collections.Counter()
        counter = self.term_frequencies[doc_id]

        tokens = tokenize_text(text, [])
        self.doc_lengths[doc_id] = len(tokens)

        for token in tokens:
            if token not in self.index:
                self.index[token] = set()

            self.index[token].add(doc_id)

        counter.update(tokens)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_documents(self, term):
        if term not in self.index:
            return []

        return sorted(self.index[term])

    def get_tf(self, doc_id, term):
        counter = self.term_frequencies.get(doc_id)
        return counter[term] if counter else 0

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        tf = self.get_tf(doc_id, term)
        avg_doc_length = self.__get_avg_doc_length()
        doc_length = self.doc_lengths.get(doc_id, 0)

        if avg_doc_length > 0:
            length_norm = 1 - b + b * (doc_length / avg_doc_length)
        else:
            length_norm = 1.0

        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def get_idf(self, term):
        total_doc_count = len(self.docmap)
        matching_docs = self.index.get(term, set())
        term_match_doc_count = len(matching_docs)
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))

    def get_bm25_idf(self, term: str) -> float:
        doc_count = len(self.docmap)
        df = len(self.index.get(term, set()))
        return math.log((doc_count - df + 0.5) / (df + 0.5) + 1)

    def bm25(self, doc_id, term):
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)
        return bm25_tf * bm25_idf

    def bm25_search(self, query, limit=5):
        stopwords = load_stopwords()
        query_tokens = tokenize_text(query, stopwords)
        scores = {}

        for doc_id in self.docmap:
            total_score = 0.0
            for token in query_tokens:
                total_score += self.bm25(doc_id, token)
            scores[doc_id] = total_score

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results = []
        for doc_id, score in ranked[:limit]:
            results.append((self.docmap[doc_id], score))

        return results

    def build(self):
        movies = load_movies()

        for movie in movies["movies"]:
            doc_id = movie["id"]

            self.docmap[doc_id] = movie

            text = f"{movie['title']} {movie['description']}"

            self.__add_document(doc_id, text)

    def save(self):
        os.makedirs(CACHE_DIR, exist_ok=True)

        with open(self.index_path, "wb") as file:
            pickle.dump(self.index, file)

        with open(self.docmap_path, "wb") as file:
            pickle.dump(self.docmap, file)

        with open(self.tf_path, "wb") as file:
            pickle.dump(self.term_frequencies, file)

        with open(self.doc_lengths_path, "wb") as file:
            pickle.dump(self.doc_lengths, file)

    def load(self):
        with open(self.index_path, "rb") as file:
            self.index = pickle.load(file)
        with open(self.docmap_path, "rb") as file:
            self.docmap = pickle.load(file)
        with open(self.tf_path, "rb") as file:
            self.term_frequencies = pickle.load(file)
        with open(self.doc_lengths_path, "rb") as file:
            self.doc_lengths = pickle.load(file)


def build_command():
    inverted_index = InvertedIndex()

    inverted_index.build()
    inverted_index.save()


def tf_command(doc_id, term):
    tokenized_term = tokenize_term(term)

    inverted_index = InvertedIndex()
    inverted_index.load()

    return inverted_index.get_tf(doc_id, tokenized_term)


def bm25_tf_command(doc_id, term, k1=BM25_K1, b=BM25_B):
    inverted_index = InvertedIndex()
    inverted_index.load()

    tokenized_term = tokenize_term(term)
    return inverted_index.get_bm25_tf(doc_id, tokenized_term, k1=k1, b=b)


def idf_command(term):
    tokenized_term = tokenize_term(term)

    inverted_index = InvertedIndex()
    inverted_index.load()

    return inverted_index.get_idf(tokenized_term)


def bm25_idf_command(term: str) -> float:
    inverted_index = InvertedIndex()
    inverted_index.load()

    tokenized_term = tokenize_term(term)
    return inverted_index.get_bm25_idf(tokenized_term)


def tfidf_command(document_id, term):
    tokenized_term = tokenize_term(term)

    inverted_index = InvertedIndex()
    inverted_index.load()

    tf = inverted_index.get_tf(document_id, tokenized_term)
    idf = inverted_index.get_idf(tokenized_term)
    return tf * idf


def bm25_search_command(query, limit=5):
    inverted_index = InvertedIndex()
    inverted_index.load()

    return inverted_index.bm25_search(query, limit=limit)


def search_command(query, stopwords, limit=5):
    inverted_index = InvertedIndex()
    inverted_index.load()

    query_tokens = tokenize_text(query, stopwords)
    seen_ids = set()
    results = []

    for token in query_tokens:
        doc_ids = inverted_index.get_documents(token)
        for doc_id in doc_ids:
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                results.append(inverted_index.docmap[doc_id])
                if len(results) >= limit:
                    return results

    return results
