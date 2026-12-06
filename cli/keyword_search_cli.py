import argparse

from lib.search_utils import load_stopwords
from lib.keyword_search import build_command, search_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")

    subparsers = parser.add_subparsers(dest="command")

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("query", type=str)

    build_parser = subparsers.add_parser("build")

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

        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
