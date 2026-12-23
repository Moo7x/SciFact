"""Deterministic splits.

`train` is divided into `train_fit` and `train_tune`. Every hyperparameter is chosen on
`train_tune`. The official `dev` split is the holdout and is touched once per stage.

Stratified on whether a claim carries evidence (37.6% do not), so both halves keep the same
abstention balance. Seed is fixed and recorded; the split is a pure function of it.
"""

from __future__ import annotations

import random

from scifact.data.schema import Claim

SPLIT_SEED = 20260919
TUNE_FRACTION = 0.20


def split_train(
    claims: list[Claim], seed: int = SPLIT_SEED, tune_fraction: float = TUNE_FRACTION
) -> tuple[list[Claim], list[Claim]]:
    """Return (train_fit, train_tune), stratified by whether the claim has evidence."""
    rng = random.Random(seed)  # noqa: S311

    fit: list[Claim] = []
    tune: list[Claim] = []
    for has_ev in (True, False):
        group = sorted((c for c in claims if c.has_evidence is has_ev), key=lambda c: c.id)
        rng.shuffle(group)
        cut = round(len(group) * tune_fraction)
        tune.extend(group[:cut])
        fit.extend(group[cut:])

    fit.sort(key=lambda c: c.id)
    tune.sort(key=lambda c: c.id)
    return fit, tune


def claim_groups(claims: list[Claim]) -> list[list[Claim]]:
    """Group claims connected through any shared abstract, directly or through a chain.

    SciFact's negated claims cite the same abstracts as the originals (OQ-009), so the members of
    a group are not independent of each other.

    `cited_doc_ids` is used only to decide who belongs together. It never reaches a model.
    """
    parent = {c.id: c.id for c in claims}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_claim: dict[int, int] = {}
    for c in claims:
        for doc in {*c.cited_doc_ids, *c.evidence}:
            parent[find(c.id)] = find(first_claim.setdefault(doc, c.id))

    groups: dict[int, list[Claim]] = {}
    for c in sorted(claims, key=lambda c: c.id):
        groups.setdefault(find(c.id), []).append(c)
    return list(groups.values())


def group_folds(claims: list[Claim], n_folds: int = 5, seed: int = SPLIT_SEED) -> list[list[Claim]]:
    """Divide claims into folds, keeping every group of related claims in one fold.

    Under a random split, a model trained on one twin has already been shown the answer to the
    other. Largest groups are placed first, each into the fold with the fewest evidence-bearing
    claims, because those are the claims retrieval metrics are computed on.
    """
    ordered = claim_groups(claims)
    random.Random(seed).shuffle(ordered)  # noqa: S311
    ordered.sort(key=len, reverse=True)  # stable: random order within one size

    folds: list[list[Claim]] = [[] for _ in range(n_folds)]
    for group in ordered:
        target = min(folds, key=lambda f: (sum(c.has_evidence for c in f), len(f)))
        target.extend(group)
    return [sorted(f, key=lambda c: c.id) for f in folds]
