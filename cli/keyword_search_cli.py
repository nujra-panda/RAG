import argparse

from lib.keyword_search import (
    bm25_idf_command,
    build_command,
    idf_command,
    search_command,
    tf_command,
    tfidf_command,
)

from lib.search_utils import load_stopwords


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")

    subparsers = parser.add_subparsers(dest="command")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query", type=str)

    build_parser = subparsers.add_parser("build")

    tf_parser = subparsers.add_parser("tf")
    tf_parser.add_argument("document_id", type=int)
    tf_parser.add_argument("term", type=str)

    idf_parser = subparsers.add_parser("idf")
    idf_parser.add_argument("term", type=str)

    tfidf_parser = subparsers.add_parser("tfidf")
    tfidf_parser.add_argument("document_id", type=int)
    tfidf_parser.add_argument("term", type=str)

    bm25_idf_parser = subparsers.add_parser("bm25idf")
    bm25_idf_parser.add_argument("term", type=str)

    args = parser.parse_args()

    match args.command:
        case "search":
            stopwords = load_stopwords()

            try:
                results = search_command(args.query, stopwords, limit=5)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return

            print(f"Searching for: {args.query}")

            for index, movie in enumerate(results, start=1):
                print(f"{index}. {movie['title']} (ID: {movie['id']})")

        case "build":
            build_command()

        case "tf":
            try:
                tf = tf_command(args.document_id, args.term)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return
            except ValueError as err:
                print(f"Error: {err}")
                return
            print(f"Term frequency for {args.term} in {args.document_id} is {tf}")

        case "idf":
            try:
                idf = idf_command(args.term)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return
            except ValueError as err:
                print(f"Error: {err}")
                return

            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")

        case "tfidf":
            try:
                tfidf = tfidf_command(args.document_id, args.term)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return
            except ValueError as err:
                print(f"Error: {err}")
                return
            print(f"TF-IDF score of '{args.term}' in document '{args.document_id}': {tfidf:.2f}")

        case "bm25idf":
            try:
                bm25idf = bm25_idf_command(args.term)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return
            except ValueError as err:
                print(f"Error: {err}")
                return

            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
