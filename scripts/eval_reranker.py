"""Does training on our data earn its place? Every pipeline on the same claims, with PAIRED gaps.

Comparing two methods by whether their separate intervals overlap throws information away: both
were scored on the same claims, and most claims are easy or hard for both. The paired difference
(method A minus method B, claim by claim) cancels that shared part, so its interval answers the
actual question.

Intervals here resample GROUPS of claims that share an abstract, not single claims, because twins
succeed and fail together and counting them as independent would make intervals too narrow.

    python scripts/eval_reranker.py --tuned tuned_s0 tuned_s1 tuned_s2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from scifact.data.schema import Claim, load_claims  # noqa: E402
from scifact.data.splits import claim_groups, split_train  # noqa: E402
from scifact.eval.metrics import hit_at_k, reciprocal_rank  # noqa: E402
from scifact.retrieval.fusion import reciprocal_rank_fusion, union_pool  # noqa: E402
from scifact.retrieval.reranker import order_by_score  # noqa: E402

DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "outputs"
METRICS = ("hit@1", "hit@3", "hit@10", "MRR")
Rows = dict[str, np.ndarray]


def per_claim(order: list[int], gold: set[int]) -> list[float]:
    return [
        hit_at_k(order, gold, 1),
        hit_at_k(order, gold, 3),
        hit_at_k(order, gold, 10),
        reciprocal_rank(order, gold),
    ]


def interval(values: np.ndarray, group_of: np.ndarray, resamples: int = 2000) -> tuple[float, ...]:
    """(mean, low, high) by percentile bootstrap over groups of related claims."""
    rng = np.random.default_rng(12345)
    n = int(group_of.max()) + 1
    total = np.bincount(group_of, weights=values, minlength=n)
    size = np.bincount(group_of, minlength=n)
    pick = rng.integers(0, n, size=(resamples, n))
    means = total[pick].sum(axis=1) / size[pick].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuned", nargs="+", required=True, help="tags of grouped runs (seeds)")
    parser.add_argument("--depths", nargs="+", type=int, default=[10, 20])
    args = parser.parse_args()

    all_claims = load_claims(DATA / "claims_train.jsonl")
    claims = [c for c in all_claims if c.has_evidence]
    group_ids = {c.id: i for i, g in enumerate(claim_groups(claims)) for c in g}
    group_of = np.array([group_ids[c.id] for c in claims])
    first = json.loads((OUT / "first_stage_train.json").read_text(encoding="utf-8"))

    def load(tag: str) -> dict[str, dict[str, float]]:
        text = (OUT / "rerank" / f"{tag}.json").read_text(encoding="utf-8")
        scores: dict[str, dict[str, float]] = json.loads(text)["scores"]
        return scores

    def lists(c: Claim) -> list[list[int]]:
        return [first[str(c.id)]["bm25"], first[str(c.id)]["medcpt"]]

    def reranked(tag: str, depth: int, subset: list[Claim]) -> np.ndarray:
        scores = load(tag)
        rows = []
        for c in subset:
            pool = union_pool(lists(c), depth)
            order = order_by_score(pool, [scores[str(c.id)][str(d)] for d in pool])
            rows.append(per_claim(order, set(c.evidence)))
        return np.array(rows)

    base: Rows = {
        "BM25": np.array([per_claim(lists(c)[0], set(c.evidence)) for c in claims]),
        "MedCPT": np.array([per_claim(lists(c)[1], set(c.evidence)) for c in claims]),
        "RRF fusion": np.array(
            [per_claim(reciprocal_rank_fusion(lists(c)), set(c.evidence)) for c in claims]
        ),
    }

    print(f"train, n={len(claims)} claims with evidence in {group_of.max() + 1} related groups")
    print("95% intervals, bootstrap over groups. Tuned = out-of-fold, mean over seeds.\n")
    for depth in args.depths:
        arms: Rows = dict(base)
        for label, tag in (("zero-shot MiniLM", "zs_minilm"), ("zero-shot MedCPT-CE", "zs_medcpt")):
            if (OUT / "rerank" / f"{tag}.json").exists():
                arms[label] = reranked(tag, depth, claims)
        seeds = [reranked(t, depth, claims) for t in args.tuned]
        arms["tuned MiniLM"] = np.mean(seeds, axis=0)
        reads = np.mean([len(union_pool(lists(c), depth)) for c in claims])

        print(f"=== shortlist depth {depth}: {reads:.1f} abstracts read per claim ===")
        for name, rows in arms.items():
            cells = []
            for j, metric in enumerate(METRICS):
                m, lo, hi = interval(rows[:, j], group_of)
                cells.append(f"{metric} {m:.3f} [{lo:.3f}, {hi:.3f}]")
            print(f"  {name:<20} " + "  ".join(cells))
        spread = [f"{s[:, 0].mean():.3f}" for s in seeds]
        print(f"  tuned hit@1 by seed: {', '.join(spread)}")
        print("  paired gap, tuned minus:")
        for name, rows in arms.items():
            if name == "tuned MiniLM":
                continue
            cells = []
            for j in (0, 3):
                m, lo, hi = interval(arms["tuned MiniLM"][:, j] - rows[:, j], group_of)
                mark = "*" if lo > 0 or hi < 0 else " "
                cells.append(f"{METRICS[j]} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{mark}")
            print(f"    {name:<20} " + "  ".join(cells))
        print()

    if (OUT / "rerank" / "protocol_s0.json").exists():
        fit, tune = split_train(all_claims)
        subset = [c for c in tune if c.has_evidence]
        fit_gold = {d for c in fit for d in c.evidence}
        seen = np.array([bool(fit_gold & set(c.evidence)) for c in subset])
        random_split = reranked("protocol_s0", 20, subset)[:, 0]
        grouped = reranked("tuned_s0", 20, subset)[:, 0]
        print("LEAKAGE CHECK, depth 20, the same train_tune claims scored by two models:")
        print(f"  {'':<34} {'n':>4} {'random split':>13} {'grouped folds':>14}   (hit@1)")
        for label, mask in (("gold abstract seen in training", seen), ("not seen", ~seen)):
            print(
                f"  {label:<34} {mask.sum():>4} {random_split[mask].mean():>13.3f} "
                f"{grouped[mask].mean():>14.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
