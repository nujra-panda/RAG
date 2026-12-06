import json


def load_movies():
    with open("data/movies.json", "r") as file:
        movies = json.load(file)

    return movies


def load_stopwords():
    with open("data/stopwords.txt", "r") as file:
        stopwords = file.read().splitlines()

    return stopwords
