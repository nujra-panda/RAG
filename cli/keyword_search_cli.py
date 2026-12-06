import argparse

from lib.constants import BM25_B, BM25_K1
from lib.keyword_search import (
    bm25_idf_command,
    bm25_search_command,
    bm25_tf_command,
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

    bm25_idf_parser = subparsers.add_parser(
        "bm25idf", help="Get BM25 IDF score for a given term"
    )
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser(
        "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument(
        "k1",
        type=float,
        nargs="?",
        default=BM25_K1,
        help="Tunable BM25 K1 parameter",
    )
    bm25_tf_parser.add_argument(
        "b",
        type=float,
        nargs="?",
        default=BM25_B,
        help="Tunable BM25 b parameter",
    )

    bm25search_parser = subparsers.add_parser(
        "bm25search", help="Search movies using full BM25 scoring"
    )
    bm25search_parser.add_argument("query", type=str, help="Search query")
    bm25search_parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results to return",
    )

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
            print(
                f"TF-IDF score of '{args.term}' in document '{args.document_id}': {tfidf:.2f}"
            )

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

        case "bm25tf":
            try:
                bm25tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return
            except ValueError as err:
                print(f"Error: {err}")
                return

            print(
                f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}"
            )

        case "bm25search":
            try:
                results = bm25_search_command(args.query, limit=args.limit)
            except FileNotFoundError:
                print("Error: index cache not found. Run 'build' first.")
                return

            for rank, (movie, score) in enumerate(results, start=1):
                print(f"{rank}. ({movie['id']}) {movie['title']} - Score: {score:.2f}")

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
