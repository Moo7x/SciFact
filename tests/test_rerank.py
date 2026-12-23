"""Fusion, grouped folds and reranker training pairs. No model is loaded, so these run in CI."""

from __future__ import annotations

import pytest

from scifact.data.schema import Claim, Document, Rationale
from scifact.data.splits import group_folds
from scifact.retrieval.fusion import reciprocal_rank_fusion, union_pool
from scifact.retrieval.rerank_data import build_rerank_pairs, source_counts
from scifact.retrieval.reranker import order_by_score

RATIONALE = (Rationale(sentences=(0,), label="SUPPORT"),)


def make_claim(cid: int, gold: list[int], cited: list[int]) -> Claim:
    return Claim(cid, f"claim {cid}", {d: RATIONALE for d in gold}, tuple(cited))


CORPUS = {i: Document(i, f"title {i}", ("a sentence.",), False) for i in range(20)}


def test_rrf_rewards_agreement_over_one_high_rank() -> None:
    # 2 is second in both lists: 2/62 = 0.0323. 1 and 3 each lead one list only: 1/61 = 0.0164.
    assert reciprocal_rank_fusion([[1, 2], [3, 2]]) == [2, 1, 3]


def test_rrf_breaks_ties_by_id() -> None:
    assert reciprocal_rank_fusion([[9], [4]]) == [4, 9]


def test_union_pool_takes_the_top_of_each_list_once() -> None:
    assert union_pool([[1, 2, 3], [2, 4, 5]], depth=2) == [1, 2, 4]
    with pytest.raises(ValueError):
        union_pool([[1]], depth=0)


def test_grouped_folds_never_separate_claims_sharing_an_abstract() -> None:
    # 0-1 share abstract 1, 1-2 share abstract 2: a chain, so all three belong together.
    chain = [make_claim(0, [1], [1]), make_claim(1, [1], [1, 2]), make_claim(2, [2], [2])]
    others = [make_claim(i, [i], [i]) for i in range(3, 15)]
    claims = [*chain, *others]
    folds = group_folds(claims, n_folds=3)
    assert sorted(c.id for f in folds for c in f) == [c.id for c in claims]
    assert sum({0, 1, 2} <= {c.id for c in f} for f in folds) == 1
    assert folds == group_folds(claims, n_folds=3)


def test_no_gold_or_verified_abstract_becomes_an_assumed_negative() -> None:
    claim = make_claim(1, gold=[5], cited=[5, 6])
    pairs = build_rerank_pairs([claim], CORPUS, {1: [5, 6, 7, 8]}, n_assumed=10)
    assert {(p.doc_id, p.source, p.label) for p in pairs} == {
        (5, "gold", 1.0),
        (6, "verified", 0.0),
        (7, "assumed", 0.0),
        (8, "assumed", 0.0),
    }


def test_claims_without_evidence_contribute_only_verified_negatives() -> None:
    pairs = build_rerank_pairs([make_claim(1, [], [6])], CORPUS, {1: [7, 8]})
    assert source_counts(pairs) == {"gold": 0, "verified": 1, "assumed": 0}


def test_order_by_score_is_deterministic() -> None:
    assert order_by_score([3, 1, 2], [0.5, 0.5, 0.9]) == [2, 1, 3]
