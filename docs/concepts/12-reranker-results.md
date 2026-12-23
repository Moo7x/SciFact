# Stage 3 part 2: did training a reranker earn its place?

Train split only, n=505 evidence-bearing claims in 323 groups of related claims. Dev untouched.
Intervals are 95% bootstraps over groups. "Tuned" is out-of-fold: 5 grouped folds, 3 seeds,
configuration fixed before the first run. Reproduce with `scripts/measure_shortlist.py`,
`scripts/train_reranker.py` and `scripts/eval_reranker.py`.

## Result, shortlist depth 10 (16.3 abstracts read per claim)

| method | trained by us | hit@1 | MRR |
|---|---|---|---|
| BM25 | no | 0.749 [0.701, 0.794] | 0.813 |
| MedCPT retriever | no | 0.780 [0.738, 0.819] | 0.857 |
| RRF of the two | no | 0.810 [0.769, 0.849] | 0.874 |
| ms-marco-MiniLM reranker, as shipped | no | 0.798 [0.754, 0.839] | 0.868 |
| ms-marco-MiniLM reranker, fine-tuned | **yes** | 0.827 [0.787, 0.867] | 0.888 |
| MedCPT cross-encoder, as shipped | no | **0.853** [0.817, 0.889] | **0.907** |

Paired gaps in hit@1:

| comparison | gap | reading |
|---|---|---|
| tuned minus the same model untrained | +0.029 [+0.009, +0.051] | training helped |
| tuned minus RRF | +0.017 [-0.015, +0.051] | not shown to beat free rank fusion |
| tuned minus MedCPT cross-encoder | -0.026 [-0.057, +0.002] at depth 10; -0.032 [-0.064, -0.003] at depth 20 | a larger biomedical model, untrained, is ahead |
| MedCPT cross-encoder minus RRF | +0.044 [+0.008, +0.078] | the only reranker shown to beat fusion |

Six methods and two depths were compared, so the smaller gaps deserve caution. Seeds: 0.826,
0.818, 0.838. The two rerankers differ in size (23M vs 109M) as well as domain, so this does not
isolate domain as the cause.

## Shortlist depth

The union of BM25 and MedCPT contains a gold abstract for 99.2% of claims at depth 10 (16 read),
99.8% at 20 (33 read) and 99.8% at 50 (84 read). No reranker improved from depth 10 to 20 beyond
noise, so depth 10 costs half as much for the same result.

## Chunking, repeated with MedCPT

Concept 11 found sentence chunks better than whole abstracts (76.4% vs 68.7%) using an encoder
that reads 256 tokens. With MedCPT, which reads 512, the gain is gone: sentence minus whole is
-1.0% [-4.0%, +1.8%] in hit@1, for 9 times more vectors. Whole abstracts are used. This fits
truncation being the reason chunks helped before, though the encoders differ in other ways too.

## Negatives

84% of training negatives are assumed, not verified. Of the 74 claims where the best reranker's
first pick is not gold, none of the picks is an abstract annotators rejected: every one is
unlabelled. Some may be correct answers nobody marked. That is what enhancement A would check.

## Memory limit measured for the 109M model (512 tokens, bf16, 4 GB card)

| batch | peak GB reserved | seconds per step |
|---|---|---|
| 8 | 3.09 | 0.32 |
| 16 | 4.79 (spills into system RAM) | 12.71 |

Contamination: neither reranker's model card mentions SciFact, BEIR or MTEB. That is "not stated",
not proof of absence.
