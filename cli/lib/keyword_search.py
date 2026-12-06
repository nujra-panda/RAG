import collections
import math
import pickle
import string
from pathlib import Path

from nltk.stem import PorterStemmer

from lib.search_utils import load_movies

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

    def __add_document(self, doc_id, text):
        if doc_id not in self.term_frequencies:
            self.term_frequencies[doc_id] = collections.Counter()
        counter = self.term_frequencies[doc_id]

        tokens = tokenize_text(text, [])

        for token in tokens:
            if token not in self.index:
                self.index[token] = set()

            self.index[token].add(doc_id)

        counter.update(tokens)

    def get_documents(self, term):
        if term not in self.index:
            return []

        return sorted(self.index[term])

    def get_tf(self, doc_id, term):
        counter = self.term_frequencies.get(doc_id)
        return counter[term] if counter else 0

    def get_idf(self, term):
        total_doc_count = len(self.docmap)
        matching_docs = self.index.get(term, set())
        term_match_doc_count = len(matching_docs)
        return math.log((total_doc_count + 1) / (term_match_doc_count + 1))

    def get_bm25_idf(self, term):
        doc_count = len(self.docmap)
        df = len(self.index.get(term, set()))
        return math.log((doc_count - df + 0.5) / (df + 0.5) + 1)

    def build(self):
        movies = load_movies()

        for movie in movies["movies"]:
            doc_id = movie["id"]

            self.docmap[doc_id] = movie

            text = f"{movie['title']} {movie['description']}"

            self.__add_document(doc_id, text)

    def save(self):
        Path("cache").mkdir(exist_ok=True)

        with open("cache/index.pkl", "wb") as file:
            pickle.dump(self.index, file)

        with open("cache/docmap.pkl", "wb") as file:
            pickle.dump(self.docmap, file)

        with open("cache/term_frequencies.pkl", "wb") as file:
            pickle.dump(self.term_frequencies, file)

    def load(self):
        with open("cache/index.pkl", "rb") as file:
            self.index = pickle.load(file)
        with open("cache/docmap.pkl", "rb") as file:
            self.docmap = pickle.load(file)
        with open("cache/term_frequencies.pkl", "rb") as file:
            self.term_frequencies = pickle.load(file)


def build_command():
    inverted_index = InvertedIndex()

    inverted_index.build()
    inverted_index.save()


def tf_command(doc_id, term):
    tokenized_term = tokenize_term(term)

    inverted_index = InvertedIndex()
    inverted_index.load()

    return inverted_index.get_tf(doc_id, tokenized_term)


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
