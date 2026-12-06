import argparse

from lib.hybrid_search import HybridSearch, normalize_scores
from lib.search_utils import load_movies


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser(
        "normalize", help="Normalize scores using min-max normalization"
    )
    normalize_parser.add_argument(
        "scores",
        type=float,
        nargs="*",
        help="Scores to normalize",
    )

    weighted_parser = subparsers.add_parser(
        "weighted-search",
        help="Perform weighted hybrid search using BM25 and semantic scores",
    )
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Weighting factor between BM25 (1.0) and semantic (0.0) scores (default: 0.5)",
    )
    weighted_parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results to return (default: 5)",
    )

    rrf_parser = subparsers.add_parser(
        "rrf-search",
        help="Perform hybrid search using Reciprocal Rank Fusion (RRF)",
    )
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument(
        "-k",
        type=int,
        default=60,
        help="RRF ranking constant k (default: 60)",
    )
    rrf_parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results to return (default: 5)",
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized = normalize_scores(args.scores)
            for score in normalized:
                print(f"* {score:.4f}")
        case "weighted-search":
            movies_data = load_movies()
            documents = (
                movies_data["movies"]
                if isinstance(movies_data, dict) and "movies" in movies_data
                else movies_data
            )
            hybrid_search = HybridSearch(documents)
            results = hybrid_search.weighted_search(
                args.query, alpha=args.alpha, limit=args.limit
            )
            for rank, res in enumerate(results, start=1):
                print(f"{rank}. {res['title']}")
                print(
                    f"   Hybrid Score: {res['score']:.3f}  "
                    f"BM25: {res['bm25_score']:.3f}, Semantic: {res['semantic_score']:.3f}"
                )
                print(f"   {res['document'][:100]}...")
        case "rrf-search":
            movies_data = load_movies()
            documents = (
                movies_data["movies"]
                if isinstance(movies_data, dict) and "movies" in movies_data
                else movies_data
            )
            hybrid_search = HybridSearch(documents)
            results = hybrid_search.rrf_search(
                args.query, k=args.k, limit=args.limit
            )
            for rank, res in enumerate(results, start=1):
                bm25_rank_display = (
                    res["bm25_rank"] if res["bm25_rank"] is not None else "N/A"
                )
                semantic_rank_display = (
                    res["semantic_rank"] if res["semantic_rank"] is not None else "N/A"
                )
                print(f"{rank}. {res['title']}")
                print(
                    f"   RRF Score: {res['rrf_score']:.3f}  "
                    f"BM25 Rank: {bm25_rank_display}, Semantic Rank: {semantic_rank_display}"
                )
                print(f"   {res['document'][:100]}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
