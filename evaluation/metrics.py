"""Pure metric functions; no network."""

import re
from math import log2


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def retrieval_metrics(retrieved: list[str], corpus: list[str], evidence: list[str]) -> dict:
    """A chunk is relevant if it contains any evidence string. `retrieved` is in rank order."""
    needles = [normalize(e) for e in evidence]
    is_relevant = lambda chunk: any(n in normalize(chunk) for n in needles)
    relevance = [is_relevant(chunk) for chunk in retrieved]
    found = sum(any(n in normalize(chunk) for chunk in retrieved) for n in needles)
    total_relevant = sum(map(is_relevant, corpus))
    dcg = sum(rel / log2(rank + 2) for rank, rel in enumerate(relevance))
    ideal = sum(1 / log2(rank + 2) for rank in range(min(total_relevant, len(retrieved))))
    first = next((rank for rank, rel in enumerate(relevance, 1) if rel), None)
    return {
        "hit_rate": float(any(relevance)),
        "recall": found / len(needles),
        "precision": sum(relevance) / len(retrieved) if retrieved else 0.0,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def has_facts(answer: str, facts: list[str]) -> bool:
    """Deterministic cross-check of the LLM judge: every key fact appears as a whole token."""
    text = normalize(answer).replace(",", "")
    return all(re.search(rf"(?<![\w.:]){re.escape(f)}(?![\w:]|\.\d)", text) for f in facts)


def is_abstention(answer: str) -> bool:
    """The prompt tells the model to say it doesn't know; the LLM judge detected this unreliably."""
    return bool(re.search(r"\b(don't|don’t|do not) know\b", normalize(answer)))


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
