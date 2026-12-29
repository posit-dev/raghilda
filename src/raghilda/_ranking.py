"""Rank candidates across retrieval methods and select passages for the caller."""

from collections import defaultdict
from math import isfinite
from typing import TypeVar

from ._deoverlap import deoverlap_chunks
from .chunk import Metric, RetrievedChunk
from .reranker import Reranker

T = TypeVar("T", bound=RetrievedChunk)


def candidate_count(
    top_k: int, reranker: Reranker | None, *, hybrid: bool = False
) -> int:
    """Look beyond the requested hits only when a second ranking step can use them."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if top_k and (hybrid or reranker is not None):
        return max(20, top_k)
    return top_k


def fuse(keywords: list[T], vectors: list[T]) -> list[T]:
    """Combine keyword and vector ranks without comparing their raw scores."""
    hits: dict[tuple[str | None, int], T] = {}
    scores: dict[tuple[str | None, int], float] = defaultdict(float)
    # Favor the vector ranking, but let the best keyword match compete for
    # a place in the default top three. Stable sorting breaks ties by keyword rank.
    for chunks, weight in ((keywords, 1.0), (vectors, 2.0)):
        for rank, chunk in enumerate(chunks, start=1):
            key = (chunk.origin, chunk.chunk_ids[0])
            scores[key] += weight / (1 + rank)
            if key in hits:
                # Preserve the existing vector-then-keyword metric order.
                chunk.metrics.extend(hits[key].metrics)
            hits[key] = chunk

    for key, chunk in hits.items():
        chunk.metrics.append(Metric("rrf", scores[key]))
    return [hits[key] for key in sorted(hits, key=scores.__getitem__, reverse=True)]


def select_chunks(
    query: str,
    chunks: list[T],
    top_k: int,
    *,
    reranker: Reranker | None,
    deoverlap: bool,
) -> list[T]:
    """Rerank the candidate pool, then merge overlaps only among the selected hits."""
    if chunks and reranker is not None:
        scores = reranker(query, [chunk.text for chunk in chunks])
        if len(scores) != len(chunks):
            raise ValueError("A reranker must return one score per passage")
        for chunk, score in zip(chunks, scores, strict=True):
            if not isfinite(score):
                raise ValueError("Reranker scores must be finite")
            chunk.metrics.append(Metric("rerank", float(score)))
        chunks.sort(key=lambda chunk: chunk.metrics[-1].value, reverse=True)

    selected = chunks[:top_k]
    if deoverlap:
        return deoverlap_chunks(selected, key=lambda chunk: chunk.origin)
    return selected
