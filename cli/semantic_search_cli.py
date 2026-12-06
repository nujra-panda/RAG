import argparse

from lib.search_utils import load_movies
from lib.semantic_search import ChunkedSemanticSearch, semantic_chunk, verify_model


def _load_movie_documents() -> list[dict]:
    movies_data = load_movies()
    if isinstance(movies_data, dict) and "movies" in movies_data:
        return movies_data["movies"]
    return movies_data


def chunk_text(
    text: str, chunk_size: int = 200, overlap: int = 0
) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step

    return chunks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    subparsers.add_parser("verify", help="Verify the loaded embedding model")

    chunk_parser = subparsers.add_parser(
        "chunk", help="Split text into fixed-size word chunks"
    )
    chunk_parser.add_argument("text", type=str, help="Text to chunk")
    chunk_parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Number of words per chunk (default: 200)",
    )
    chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="Number of overlapping words between consecutive chunks (default: 0)",
    )

    semantic_chunk_parser = subparsers.add_parser(
        "semantic-chunk", help="Split text into sentence-based semantic chunks"
    )
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=4,
        help="Maximum number of sentences per chunk (default: 4)",
    )
    semantic_chunk_parser.add_argument(
        "--overlap",
        type=int,
        default=0,
        help="Number of overlapping sentences between consecutive chunks (default: 0)",
    )

    subparsers.add_parser(
        "embed-chunks", help="Build or load embeddings for semantic movie chunks"
    )

    search_chunked_parser = subparsers.add_parser(
        "search-chunked", help="Search movies using chunked semantic embeddings"
    )
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results to return (default: 5)",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        match args.command:
            case "verify":
                verify_model()

            case "chunk":
                chunks = chunk_text(args.text, args.chunk_size, args.overlap)
                print(f"Chunking {len(args.text)} characters")
                for idx, chunk in enumerate(chunks, start=1):
                    print(f"{idx}. {chunk}")

            case "semantic-chunk":
                chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
                print(f"Semantically chunking {len(args.text)} characters")
                for idx, chunk in enumerate(chunks, start=1):
                    print(f"{idx}. {chunk}")

            case "embed-chunks":
                documents = _load_movie_documents()
                searcher = ChunkedSemanticSearch()
                embeddings = searcher.load_or_create_chunk_embeddings(documents)
                print(f"Generated {len(embeddings)} chunked embeddings")

            case "search-chunked":
                if args.limit <= 0:
                    raise ValueError("limit must be greater than 0")
                documents = _load_movie_documents()
                searcher = ChunkedSemanticSearch()
                searcher.load_or_create_chunk_embeddings(documents)
                results = searcher.search_chunks(args.query, limit=args.limit)
                for i, res in enumerate(results, start=1):
                    print(f"\n{i}. {res['title']} (score: {res['score']:.4f})")
                    print(f"   {res['document']}...")

            case _:
                parser.print_help()
    except ValueError as err:
        print(f"Error: {err}")


if __name__ == "__main__":
    main()
