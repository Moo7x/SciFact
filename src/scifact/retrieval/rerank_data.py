"""Training pairs for the reranker: (claim, abstract) -> relevant or not.

Positives are gold evidence abstracts. Negatives come from two sources of different quality, and
every pair records which one it came from:

* `verified`: abstracts the claim cites that annotators read and judged to hold no evidence
  (OQ-007). True negatives, but few.
* `assumed`: abstracts the first stage ranked high that nobody annotated for this claim. These are
  the confusions the reranker exists to fix, but some may be relevant and unlabelled. The plan
  names this trap, so the share of assumed negatives is always reported.

`cited_doc_ids` is read here to build TRAINING LABELS on the training side only. It is never an
input at prediction time.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from scifact.data.schema import Claim, Document

Source = Literal["gold", "verified", "assumed"]


@dataclass(frozen=True)
class RerankPair:
    claim_id: int
    doc_id: int
    claim: str
    passage: str
    source: Source

    @property
    def label(self) -> float:
        return 1.0 if self.source == "gold" else 0.0


def passage_text(doc: Document) -> str:
    return f"{doc.title} {' '.join(doc.abstract)}"


def build_rerank_pairs(
    claims: Sequence[Claim],
    corpus: Mapping[int, Document],
    shortlists: Mapping[int, Sequence[int]],
    n_assumed: int = 4,
    seed: int = 0,
) -> list[RerankPair]:
    """Assumed negatives are drawn only for claims that have a gold abstract.

    A claim with no gold abstract would otherwise contribute nothing but unverified "wrong"
    labels. Its verified negatives are still used.
    """
    rng = random.Random(seed)  # noqa: S311
    pairs: list[RerankPair] = []
    for c in claims:
        gold = sorted(c.evidence)
        verified = sorted(set(c.cited_doc_ids) - set(gold))
        assumed: list[int] = []
        if gold:
            pool = [d for d in shortlists[c.id] if d not in c.evidence and d not in verified]
            assumed = rng.sample(pool, min(n_assumed, len(pool)))
        chosen: list[tuple[int, Source]] = [
            *((d, "gold") for d in gold),
            *((d, "verified") for d in verified),
            *((d, "assumed") for d in assumed),
        ]
        pairs += [
            RerankPair(c.id, d, c.claim, passage_text(corpus[d]), source) for d, source in chosen
        ]
    return pairs


def source_counts(pairs: Sequence[RerankPair]) -> dict[str, int]:
    counts = Counter(p.source for p in pairs)
    return {s: counts[s] for s in ("gold", "verified", "assumed")}
