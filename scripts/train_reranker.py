"""Fine-tune a cross-encoder reranker and score every claim with a model that never saw it.

Configuration fixed BEFORE the first run, so no result was used to choose it: ms-marco-MiniLM-L6-v2,
pointwise binary cross-entropy, 3 epochs, lr 2e-5, batch 16, 4 assumed negatives per claim drawn
from the depth-20 shortlist, and the final checkpoint (no picking the best epoch).

    --scheme grouped   5 folds of `train`. Claims sharing an abstract stay together, so all 505
                       evidence-bearing claims get an out-of-fold score with no twin in training.
    --scheme protocol  fit on train_fit, score train_tune (docs/EVALUATION.md section 1).
    --scheme none      no training: score every claim with --model as it ships. The control.

Scores are written to outputs/rerank/<tag>.json for scripts/eval_reranker.py. Dev is never loaded.

    python scripts/train_reranker.py --scheme grouped --tag tuned_s0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from scifact.data.schema import Claim, load_claims, load_corpus  # noqa: E402
from scifact.data.splits import group_folds, split_train  # noqa: E402
from scifact.retrieval.fusion import union_pool  # noqa: E402
from scifact.retrieval.rerank_data import (  # noqa: E402
    RerankPair,
    build_rerank_pairs,
    passage_text,
    source_counts,
)
from scifact.retrieval.reranker import CrossEncoderReranker  # noqa: E402

DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "outputs"
BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
TRAIN_DEPTH = 20  # assumed negatives come from this shortlist
SCORE_DEPTH = 20  # depth 50 has the same 99.8% ceiling and reads 2.5x more (measure_shortlist.py)


def train(pairs: list[RerankPair], args: argparse.Namespace) -> CrossEncoderReranker:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    ranker = CrossEncoderReranker(args.model)
    model = ranker.model
    model.train()
    bf16 = ranker.device.type == "cuda" and torch.cuda.is_bf16_supported()

    steps = math.ceil(len(pairs) / args.batch_size) * args.epochs
    warmup = max(1, steps // 10)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: s / warmup if s < warmup else max(0.0, (steps - s) / max(1, steps - warmup)),
    )

    for epoch in range(1, args.epochs + 1):
        order = random.sample(range(len(pairs)), len(pairs))
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = [pairs[i] for i in order[start : start + args.batch_size]]
            enc = ranker.encode([p.claim for p in batch], [p.passage for p in batch])
            labels = torch.tensor([p.label for p in batch], device=ranker.device)
            with torch.autocast(ranker.device.type, dtype=torch.bfloat16, enabled=bf16):
                logits = model(**enc).logits
            # Pointwise: each pair is its own yes/no question, blind to the claim's other pairs.
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float().squeeze(-1), labels
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item() * len(batch)
        print(f"    epoch {epoch}  mean train loss {total / len(pairs):.4f}", flush=True)
    model.eval()
    return ranker


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=["grouped", "protocol", "none"], required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--n-assumed", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    corpus = load_corpus(DATA / "corpus.jsonl")
    claims = load_claims(DATA / "claims_train.jsonl")
    first = json.loads((OUT / "first_stage_train.json").read_text(encoding="utf-8"))

    def pool(claim: Claim, depth: int) -> list[int]:
        return union_pool([first[str(claim.id)]["bm25"], first[str(claim.id)]["medcpt"]], depth)

    if args.scheme == "grouped":
        folds = group_folds(claims)
        runs = [([c for g in folds if g is not f for c in g], f) for f in folds]
    elif args.scheme == "protocol":
        runs = [split_train(claims)]
    else:
        runs = [([], claims)]

    scores: dict[str, dict[str, float]] = {}
    t0 = time.perf_counter()
    for i, (fit, held_out) in enumerate(runs):
        if fit:
            pairs = build_rerank_pairs(
                fit, corpus, {c.id: pool(c, TRAIN_DEPTH) for c in fit}, args.n_assumed, args.seed
            )
            counts = source_counts(pairs)
            print(
                f"  run {i + 1}/{len(runs)}: {len(pairs)} pairs {counts}, assumed = "
                f"{counts['assumed'] / (len(pairs) - counts['gold']):.0%} of negatives",
                flush=True,
            )
            ranker = train(pairs, args)
        else:
            ranker = CrossEncoderReranker(args.model)

        rows = [(c, d) for c in held_out if c.has_evidence for d in pool(c, SCORE_DEPTH)]
        values = ranker.score_pairs(
            [c.claim for c, _ in rows], [passage_text(corpus[d]) for _, d in rows]
        )
        for (c, d), v in zip(rows, values, strict=True):
            scores.setdefault(str(c.id), {})[str(d)] = v
        del ranker
        torch.cuda.empty_cache()
        print(f"  scored {len(rows):,} pairs, {time.perf_counter() - t0:.0f}s elapsed", flush=True)

    out = OUT / "rerank" / f"{args.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": vars(args), "scores": scores}), encoding="utf-8")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
