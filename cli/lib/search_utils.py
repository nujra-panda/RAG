import json
import string


def load_movies():
    with open("data/movies.json", "r") as file:
        movies = json.load(file)

    return movies


def load_stopwords():
    table = str.maketrans("", "", string.punctuation)
    with open("data/stopwords.txt", "r") as file:
        return [
            line.strip().lower().translate(table)
            for line in file.read().splitlines()
            if line.strip()
        ]
