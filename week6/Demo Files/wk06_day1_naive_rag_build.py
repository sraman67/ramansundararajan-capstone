from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

import wk06_helpers as h

ChunkingMode = Literal["character", "sentence", "section"]

DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_PATH = DEMO_DIR / "demo_embeddings.json"
INDEX_CACHE_DIR = DEMO_DIR / ".rag_indexes"


@dataclass(frozen=True)
class RagSettings:
    chunking: ChunkingMode = "character"
    chunk_size: int = 500
    overlap: int = 50
    embed_model: str = h.EMBED_MODEL
    chat_model: str = h.CHAT_MODEL
    top_k: int = 3
    temperature: float = 0.0
    system_prompt: str = h.SYSTEM_PROMPT


def validate_settings(settings: RagSettings) -> None:
    if settings.chunking not in ("character", "sentence", "section"):
        raise ValueError(f"Unknown chunking method: {settings.chunking}")
    if settings.chunking == "character":
        if settings.chunk_size < 1:
            raise ValueError("Chunk size must be at least 1 character.")
        if not 0 <= settings.overlap < settings.chunk_size:
            raise ValueError("Overlap must be non-negative and smaller than chunk size.")
    if settings.top_k < 1:
        raise ValueError("Top-K must be at least 1.")
    if not 0.0 <= settings.temperature <= 2.0:
        raise ValueError("Temperature must be between 0 and 2.")
    if not settings.embed_model.strip() or not settings.chat_model.strip():
        raise ValueError("Embedding and chat model names cannot be blank.")


def chunk_documents(
    docs: dict[str, str], settings: RagSettings
) -> list[dict[str, str]]:
    validate_settings(settings)
    chunks: list[dict[str, str]] = []
    for doc_id, text in docs.items():
        if settings.chunking == "character":
            pieces = h.chunk_text(text, settings.chunk_size, settings.overlap)
        elif settings.chunking == "sentence":
            pieces = h.chunk_by_sentence(text)
        else:
            pieces = h.chunk_by_section(text)
        chunks.extend(
            {"chunk_id": f"{doc_id}#{index}", "source": doc_id, "text": piece}
            for index, piece in enumerate(pieces)
        )
    return chunks


def index_signature(settings: RagSettings) -> str:
    validate_settings(settings)
    signature = {
        "chunking": settings.chunking,
        "chunk_size": settings.chunk_size if settings.chunking == "character" else None,
        "overlap": settings.overlap if settings.chunking == "character" else None,
        "embed_model": settings.embed_model,
        "corpus_sha256": h.corpus_sha256(h.POLICIES),
    }
    return json.dumps(signature, sort_keys=True)


def index_cache_path(settings: RagSettings) -> Path:
    if (
        settings.chunking == "character"
        and settings.chunk_size == 500
        and settings.overlap == 50
        and settings.embed_model == h.EMBED_MODEL
    ):
        return DEFAULT_INDEX_PATH
    digest = hashlib.sha256(index_signature(settings).encode("utf-8")).hexdigest()[:16]
    return INDEX_CACHE_DIR / f"{digest}.json"


def load_cached_index(settings: RagSettings) -> list[dict] | None:
    path = index_cache_path(settings)
    if not path.is_file():
        return None

    metadata = h.index_info(path)
    expected_size = settings.chunk_size if settings.chunking == "character" else None
    expected_overlap = settings.overlap if settings.chunking == "character" else None
    if (
        metadata.get("embed_model") != settings.embed_model
        or metadata.get("chunk_size") != expected_size
        or metadata.get("overlap") != expected_overlap
        or metadata.get("chunking", "character") != settings.chunking
        or metadata.get("corpus_sha256") != h.corpus_sha256(h.POLICIES)
    ):
        return None
    return h.load_index(path, expect_model=settings.embed_model, docs=h.POLICIES)


def build_index(settings: RagSettings) -> list[dict]:
    chunks = chunk_documents(h.POLICIES, settings)
    return h.build_index(chunks, model=settings.embed_model)


def save_cached_index(settings: RagSettings, index: list[dict]) -> Path:
    path = index_cache_path(settings)
    size = settings.chunk_size if settings.chunking == "character" else None
    overlap = settings.overlap if settings.chunking == "character" else None
    h.save_index(
        index,
        path,
        model=settings.embed_model,
        size=size,
        overlap=overlap,
        docs=h.POLICIES,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["meta"]["chunking"] = settings.chunking
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def retrieve(
    question: str, index: list[dict], top_k: int, embed_model: str
) -> tuple[list[dict], int]:
    if not question.strip():
        raise ValueError("Question cannot be blank.")
    if not index:
        raise ValueError("The index is empty. Build an index before prompting.")

    response = h.get_client().embeddings.create(model=embed_model, input=[question])
    if not response.data:
        raise RuntimeError("The embedding service returned no query vector.")
    query_vector = np.asarray(response.data[0].embedding, dtype=float)
    vectors = np.asarray([chunk["embedding"] for chunk in index], dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != query_vector.shape[0]:
        raise ValueError("The query and index embeddings have incompatible dimensions.")

    denominators = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
    if np.any(denominators == 0):
        raise ValueError("The index contains a zero-length embedding.")
    scores = (vectors @ query_vector) / denominators
    best = np.argsort(scores)[::-1][:top_k]
    hits = [{**index[i], "score": float(scores[i])} for i in best]
    embed_tokens = response.usage.prompt_tokens if response.usage else 0
    return hits, embed_tokens


def ask_rag(question: str, index: list[dict], settings: RagSettings) -> dict:
    validate_settings(settings)
    started = time.perf_counter()
    hits, embed_tokens = retrieve(
        question, index, settings.top_k, settings.embed_model
    )
    retrieved_at = time.perf_counter()
    messages = h.build_prompt(question, hits, settings.system_prompt)
    completion = h.get_client().chat.completions.create(
        model=settings.chat_model,
        temperature=settings.temperature,
        messages=messages,
    )
    if not completion.choices:
        raise RuntimeError("The chat service returned no answer.")
    answer = completion.choices[0].message.content
    if answer is None:
        raise RuntimeError("The chat service returned an empty answer.")
    usage = completion.usage
    tokens_in = usage.prompt_tokens if usage else 0
    tokens_out = usage.completion_tokens if usage else 0
    finished_at = time.perf_counter()
    source_ids = [hit["chunk_id"] for hit in hits]
    return {
        "answer": answer,
        "hits": [
            {
                "chunk_id": hit["chunk_id"],
                "source": hit["source"],
                "text": hit["text"],
                "score": hit["score"],
            }
            for hit in hits
        ],
        "prompt": messages[1]["content"],
        "system_prompt": settings.system_prompt,
        "embed_tokens": embed_tokens,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "retrieval_s": round(retrieved_at - started, 3),
        "generation_s": round(finished_at - retrieved_at, 3),
        "latency_s": round(finished_at - started, 3),
        "cost_usd": h.price(settings.embed_model, embed_tokens)
        + h.price(settings.chat_model, tokens_in, tokens_out),
        "checks": h.grounding_checks(answer, source_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Week 6 Day 1 naive RAG pipeline from the command line."
    )
    parser.add_argument("--query", help="Question to ask; prompts once if omitted.")
    parser.add_argument(
        "--chunking",
        choices=("character", "sentence", "section"),
        default="character",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embed-model", default=h.EMBED_MODEL)
    parser.add_argument("--chat-model", default=h.CHAT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--system-prompt", default=h.SYSTEM_PROMPT)
    args = parser.parse_args()

    settings = RagSettings(
        chunking=args.chunking,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        embed_model=args.embed_model,
        chat_model=args.chat_model,
        top_k=args.top_k,
        temperature=args.temperature,
        system_prompt=args.system_prompt,
    )
    validate_settings(settings)
    index = load_cached_index(settings)
    if index is None:
        print("No matching local index; building embeddings may incur API charges.")
        index = build_index(settings)
        print(f"Saved index: {save_cached_index(settings, index)}")
    else:
        print(f"Loaded cached index: {index_cache_path(settings)}")

    question = args.query
    if question is None:
        if not sys.stdin.isatty():
            parser.error("Provide --query when running without an interactive terminal.")
        question = input("Ask a question about the Acme policies: ")
    if not question.strip():
        parser.error("Question cannot be blank.")

    result = ask_rag(question, index, settings)
    print(f"\nAnswer: {result['answer']}")
    print("\nRetrieved chunks:")
    for hit in result["hits"]:
        print(f"  {hit['score']:.3f}  {hit['chunk_id']}")
    print(
        f"\nTokens: query embedding {result['embed_tokens']}, "
        f"chat {result['tokens_in']} in / {result['tokens_out']} out"
    )
    print(
        f"Latency: {result['latency_s']:.2f}s "
        f"(retrieval {result['retrieval_s']:.2f}s, "
        f"generation {result['generation_s']:.2f}s)"
    )
    print(f"Approx. cost using wk06_helpers.py rates: ${result['cost_usd']:.6f}")


if __name__ == "__main__":
    main()
