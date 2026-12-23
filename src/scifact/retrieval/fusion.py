"""Combine several rankings of the same corpus. Nothing here is trained.

Two different jobs, kept apart because they answer different questions:

* `union_pool` builds the SHORTLIST a reranker reads. Order does not matter, coverage does: an
  abstract missing here can never be recovered later, so its hit rate is the reranker's ceiling.
* `reciprocal_rank_fusion` produces a RANKING. It is the control a trained reranker has to beat:
  if adding up ranks does as well as a model, the model has not earned its cost.
"""

from __future__ import annotations

from collections.abc import Sequence

RRF_K = 60  # Cormack, Clarke and Buettcher 2009. Kept at the published value, never tuned here.


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Score each document by the sum of 1 / (k + rank) over the rankings that contain it.

    Uses ranks and ignores scores, because BM25 scores and cosine similarities are on unrelated
    scales. Ties break on document id, so the output is deterministic.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: (-scores[d], d))


def union_pool(rankings: Sequence[Sequence[int]], depth: int) -> list[int]:
    """Every document in the top `depth` of any ranking, without duplicates."""
    if depth < 1:
        raise ValueError("depth must be at least 1")
    seen: dict[int, None] = {}
    for ranking in rankings:
        for doc in ranking[:depth]:
            seen.setdefault(doc)
    return list(seen)
