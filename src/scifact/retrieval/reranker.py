"""Cross-encoder reranker: reads a claim and an abstract TOGETHER and returns one score.

The bi-encoder in `dense.py` turns each text into a vector alone, so abstracts can be encoded
ahead of time. Here every word of the claim can attend to every word of the abstract, which is
more accurate, but nothing can be computed before the claim arrives. That is why it reads a
shortlist instead of the corpus.

The score is a raw logit. Only the order within one claim matters for ranking; the values are not
calibrated probabilities and must not be thresholded as if they were (Stage 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 512


class CrossEncoderReranker:
    def __init__(self, model: Path | str, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer: Any = AutoTokenizer.from_pretrained(model)
        self.model: Any = AutoModelForSequenceClassification.from_pretrained(model)
        if self.model.config.num_labels != 1:
            raise ValueError(f"{model}: a reranker needs one output, not a classification head")
        self.model.to(self.device).eval()

    def encode(self, claims: Sequence[str], passages: Sequence[str]) -> Any:
        return self.tokenizer(
            list(claims),
            list(passages),
            truncation="only_second",  # never cut the claim
            max_length=MAX_LENGTH,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

    @torch.no_grad()
    def score_pairs(
        self, claims: Sequence[str], passages: Sequence[str], batch_size: int = 32
    ) -> list[float]:
        """One score per pair, in input order.

        Pairs are batched by length so that short ones are not padded to the longest text.
        """
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = [0.0] * len(passages)
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = self.encode([claims[i] for i in idx], [passages[i] for i in idx])
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model(**enc).logits
            for i, s in zip(idx, logits.float().squeeze(-1).tolist(), strict=True):
                scores[i] = s
        return scores


def order_by_score(doc_ids: Sequence[int], scores: Sequence[float]) -> list[int]:
    """Best first, ties broken by document id so that reruns agree."""
    ranked = sorted(zip(doc_ids, scores, strict=True), key=lambda x: (-x[1], x[0]))
    return [d for d, _ in ranked]
