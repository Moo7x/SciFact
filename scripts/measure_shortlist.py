"""How good can a reranker possibly be, and is our tuning split fair to a trained one?

Part 1 -- the ceiling. A reranker only reorders its shortlist, so the share of claims whose
shortlist contains a gold abstract bounds hit@k from above. Reported per depth, next to how many
abstracts the reranker must read per claim, which is what that ceiling costs.

Part 2 -- shared abstracts across train_fit / train_tune (OQ-009).

Part 3 (--chunks) -- chunking, measured with MedCPT itself. Docs/concepts/11 found sentence chunks
better than whole abstracts, but with an encoder that reads 256 tokens. MedCPT reads 512.

Nothing is trained. All 809 train claims are used; dev is untouched.

    python scripts/measure_shortlist.py            # also caches the rankings used downstream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import faiss  # noqa: E402
import numpy as np  # noqa: E402

from scifact.data.schema import load_claims, load_corpus  # noqa: E402
from scifact.data.splits import group_folds, split_train  # noqa: E402
from scifact.eval.metrics import bootstrap, hit_at_k, reciprocal_rank  # noqa: E402
from scifact.retrieval.bm25 import build_index  # noqa: E402
from scifact.retrieval.dense import SPECS, DenseIndex, Encoder  # noqa: E402
from scifact.retrieval.fusion import reciprocal_rank_fusion, union_pool  # noqa: E402

DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "outputs"
KEEP = 100
DEPTHS = (5, 10, 20, 50)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", action="store_true", help="also run part 3 (slow first time)")
    args = parser.parse_args()

    corpus = load_corpus(DATA / "corpus.jsonl")
    claims = load_claims(DATA / "claims_train.jsonl")
    doc_ids = sorted(corpus)
    texts = [f"{corpus[i].title} {' '.join(corpus[i].abstract)}" for i in doc_ids]

    bm25 = build_index(doc_ids, texts)
    encoder = Encoder(spec=SPECS["MedCPT"])
    vecs = np.load(OUT / "corpus_vectors_MedCPT.npy")
    dense = DenseIndex(encoder, doc_ids, vecs)
    queries = encoder.encode([c.claim for c in claims], "query")
    _s, positions = dense.search_vectors(queries, KEEP)

    ranks: dict[int, dict[str, list[int]]] = {}
    for c, row in zip(claims, positions, strict=True):
        ranks[c.id] = {
            "bm25": bm25.rank(c.claim, k=KEEP),
            "medcpt": [doc_ids[p] for p in row],
        }
    OUT.mkdir(exist_ok=True)
    (OUT / "first_stage_train.json").write_text(json.dumps(ranks), encoding="utf-8")

    scored = [c for c in claims if c.has_evidence]
    print("=" * 84)
    print(f"PART 1 -- first stage and shortlist ceiling   train, n={len(scored)} with evidence")
    print("=" * 84)
    print(f"  {'method':<12} {'hit@1':>22} {'hit@10':>22} {'MRR':>7}")
    for name in ("bm25", "medcpt", "RRF"):
        h1, h10, rr = [], [], []
        for c in scored:
            pair = [ranks[c.id]["bm25"], ranks[c.id]["medcpt"]]
            order = reciprocal_rank_fusion(pair) if name == "RRF" else ranks[c.id][name]
            gold = set(c.evidence)
            h1.append(hit_at_k(order, gold, 1))
            h10.append(hit_at_k(order, gold, 10))
            rr.append(reciprocal_rank(order, gold))
        print(
            f"  {name:<12} {bootstrap(h1)!s:>22} {bootstrap(h10)!s:>22} {bootstrap(rr).value:>7.3f}"
        )

    print(f"\n  {'depth':>5} {'BM25 only':>10} {'MedCPT only':>12} {'union':>22} {'docs read':>10}")
    for depth in DEPTHS:
        row_b, row_m, row_u, size = [], [], [], []
        for c in scored:
            b, m = ranks[c.id]["bm25"], ranks[c.id]["medcpt"]
            pool, gold = union_pool([b, m], depth), set(c.evidence)
            row_b.append(hit_at_k(b, gold, depth))
            row_m.append(hit_at_k(m, gold, depth))
            row_u.append(hit_at_k(pool, gold, len(pool)))
            size.append(len(pool))
        print(
            f"  {depth:>5} {np.mean(row_b):>10.1%} {np.mean(row_m):>12.1%} "
            f"{bootstrap(row_u)!s:>22} {np.mean(size):>10.1f}"
        )

    print("\n" + "=" * 84 + "\nPART 2 -- is train_tune fair to a trained reranker?\n" + "=" * 84)
    fit, tune = split_train(claims)
    fit_gold = {d for c in fit for d in c.evidence}
    tune_ev = [c for c in tune if c.has_evidence]
    leaked = [c for c in tune_ev if fit_gold & set(c.evidence)]
    print(
        f"  train_tune claims with evidence: {len(tune_ev)}. Gold abstract also a training "
        f"positive in train_fit: {len(leaked)} ({len(leaked) / len(tune_ev):.1%})"
    )
    folds = group_folds(claims)
    for i, f in enumerate(folds):
        rest = {d for j, g in enumerate(folds) if j != i for c in g for d in c.evidence}
        shared = sum(bool(rest & set(c.evidence)) for c in f)
        print(
            f"  grouped fold {i}: {len(f):>3} claims, {sum(c.has_evidence for c in f):>3} with "
            f"evidence, {shared} sharing a gold abstract with another fold"
        )
    if not args.chunks:
        return 0

    print("\n" + "=" * 84 + "\nPART 3 -- chunk size with MedCPT\n" + "=" * 84)
    chunks: list[tuple[str, str]] = []
    owners: list[int] = []
    for i in doc_ids:
        for sentence in corpus[i].abstract:
            chunks.append((corpus[i].title, sentence))
            owners.append(i)
    cache = OUT / "chunk_vectors_MedCPT_sentence.npy"
    if cache.exists():
        cvecs = np.load(cache)
    else:
        # Longest-with-longest batches: one long sentence would otherwise pad its whole batch,
        # and on a 4 GB card that spills into system RAM and runs many times slower.
        by_len = sorted(range(len(chunks)), key=lambda n: len(chunks[n][0]) + len(chunks[n][1]))
        encoded = encoder.encode([chunks[n] for n in by_len], "doc", batch_size=64)
        cvecs = np.empty_like(encoded)
        cvecs[by_len] = encoded
        np.save(cache, cvecs)
    index = faiss.IndexFlatIP(cvecs.shape[1])
    index.add(cvecs)
    _s, cpos = index.search(queries, 1000)
    by_chunk = {
        c.id: list(dict.fromkeys(owners[p] for p in row))
        for c, row in zip(claims, cpos, strict=True)
    }
    per: dict[str, dict[str, list[float]]] = {}
    for label in ("whole abstract", "sentence + title"):
        store = per.setdefault(label, {"h1": [], "h10": [], "rr": []})
        for c in scored:
            order = ranks[c.id]["medcpt"] if label == "whole abstract" else by_chunk[c.id]
            gold = set(c.evidence)
            store["h1"].append(hit_at_k(order, gold, 1))
            store["h10"].append(hit_at_k(order, gold, 10))
            store["rr"].append(reciprocal_rank(order, gold))
        n_vec = len(doc_ids) if label == "whole abstract" else len(chunks)
        print(
            f"  {label:<18} vectors {n_vec:>6,}   hit@1 {bootstrap(store['h1'])}   "
            f"hit@10 {bootstrap(store['h10'])}   MRR {bootstrap(store['rr']).value:.3f}"
        )
    for metric in ("h1", "h10", "rr"):
        by_sent, whole = per["sentence + title"][metric], per["whole abstract"][metric]
        diff = bootstrap([x - y for x, y in zip(by_sent, whole, strict=True)])
        print(f"  paired difference, sentence minus whole, {metric:<4} {diff}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
