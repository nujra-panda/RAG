import argparse

from lib.hybrid_search import (
    HybridSearch,
    enhance_query,
    normalize_scores,
    rerank_results,
)
from lib.search_utils import load_movies


def _load_movie_documents() -> list[dict]:
    movies_data = load_movies()
    if isinstance(movies_data, dict) and "movies" in movies_data:
        return movies_data["movies"]
    return movies_data


def build_parser() -> argparse.ArgumentParser:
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
    rrf_parser.add_argument(
        "--enhance",
        type=str,
        choices=["spell", "rewrite"],
        help="Query enhancement method",
    )
    rrf_parser.add_argument(
        "--rerank-method",
        type=str,
        choices=["individual", "batch", "cross_encoder"],
        help="Re-ranking method to apply to RRF results",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        match args.command:
            case "normalize":
                normalized = normalize_scores(args.scores)
                for score in normalized:
                    print(f"* {score:.4f}")

            case "weighted-search":
                if args.limit <= 0:
                    raise ValueError("limit must be greater than 0")
                documents = _load_movie_documents()
                hybrid_search = HybridSearch(documents)
                results = hybrid_search.weighted_search(
                    args.query, alpha=args.alpha, limit=args.limit
                )
                for rank, res in enumerate(results, start=1):
                    print(f"{rank}. {res['title']}")
                    print(
                        f"   Hybrid Score: {res['score']:.3f} "
                        f"BM25: {res['bm25_score']:.3f}, Semantic: {res['semantic_score']:.3f}"
                    )
                    print(f"   {res['document'][:100]}...")

            case "rrf-search":
                if args.limit <= 0:
                    raise ValueError("limit must be greater than 0")

                search_query = args.query
                if args.enhance:
                    enhanced_query = enhance_query(args.query, args.enhance)
                    if enhanced_query != args.query:
                        print(
                            f"Enhanced query ({args.enhance}): '{args.query}' -> '{enhanced_query}'\n"
                        )
                    search_query = enhanced_query

                documents = _load_movie_documents()
                hybrid_search = HybridSearch(documents)

                initial_limit = args.limit * 5 if args.rerank_method else args.limit
                results = hybrid_search.rrf_search(
                    search_query, k=args.k, limit=initial_limit
                )

                if args.rerank_method:
                    print(
                        f"Re-ranking top {args.limit} results using {args.rerank_method} method..."
                    )
                    results = rerank_results(search_query, results, args.rerank_method)
                    results = results[: args.limit]

                print(
                    f"Reciprocal Rank Fusion Results for '{search_query}' (k={args.k}):\n"
                )

                for rank, res in enumerate(results, start=1):
                    bm25_rank_display = (
                        res["bm25_rank"] if res["bm25_rank"] is not None else "N/A"
                    )
                    semantic_rank_display = (
                        res["semantic_rank"]
                        if res["semantic_rank"] is not None
                        else "N/A"
                    )
                    print(f"{rank}. {res['title']}")
                    if "rerank_score" in res:
                        print(f"   Re-rank Score: {res['rerank_score']:.3f}/10")
                    elif "rerank_rank" in res:
                        print(f"   Re-rank Rank: {res['rerank_rank']}")
                    elif "cross_encoder_score" in res:
                        print(
                            f"   Cross Encoder Score: {res['cross_encoder_score']:.3f}"
                        )
                    print(f"   RRF Score: {res['rrf_score']:.3f}")
                    print(
                        f"   BM25 Rank: {bm25_rank_display}, Semantic Rank: {semantic_rank_display}"
                    )
                    print(f"   {res['document'][:100]}...")

            case _:
                parser.print_help()
    except ValueError as err:
        print(f"Error: {err}")


if __name__ == "__main__":
    main()
