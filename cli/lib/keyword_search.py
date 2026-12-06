import string
import pickle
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


class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}

    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text, [])

        for token in tokens:
            if token not in self.index:
                self.index[token] = set()

            self.index[token].add(doc_id)

    def get_documents(self, term):
        if term not in self.index:
            return []

        return sorted(self.index[term])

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

    def load(self):
        with open("cache/index.pkl", "rb") as file:
            self.index = pickle.load(file)
        with open("cache/docmap.pkl", "rb") as file:
            self.docmap = pickle.load(file)


def build_command():
    inverted_index = InvertedIndex()

    inverted_index.build()
    inverted_index.save()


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
