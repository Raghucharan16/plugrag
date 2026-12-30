"""Evaluation (book ch. 22): measure, then decide which techniques to keep.

An eval case is a question plus what a correct result looks like:
``relevant`` (substrings that a relevant chunk contains, or chunk/doc ids) and,
optionally, ``answer`` (substrings the answer must contain).

``hit_rate`` is 1 as soon as *one* relevant chunk is found. For questions that
need several pieces of evidence, list each in ``relevant`` and read ``recall``,
the share of them that was found.

Retrieval metrics need no LLM, so comparing chunkers/retrievers/rerankers is
cheap and deterministic.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core import Hit
from .pipeline import Pipeline


@dataclass
class Case:
    question: str
    relevant: list[str] = field(default_factory=list)
    answer: list[str] = field(default_factory=list)


def load_cases(path: str | Path) -> list[Case]:
    """JSONL: ``{"question": ..., "relevant": [...], "answer": [...]}`` per line."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            cases.append(Case(d["question"], list(d.get("relevant", [])), list(d.get("answer", []))))
    return cases


def _matches(hit: Hit, relevant: str) -> bool:
    ids = (hit.chunk.id, hit.chunk.doc_id, *hit.chunk.metadata.get("chunk_ids", ()))
    return relevant in ids or relevant.lower() in hit.chunk.text.lower()


def score_case(hits: list[Hit], case: Case, answer: str | None = None) -> dict[str, float]:
    flags = [any(_matches(h, r) for r in case.relevant) for h in hits]
    first = next((i for i, f in enumerate(flags) if f), None)
    out = {
        "hit_rate": 1.0 if first is not None else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
        "precision": sum(flags) / len(flags) if flags else 0.0,
    }
    if case.relevant:
        found = sum(any(_matches(h, r) for h in hits) for r in case.relevant)
        out["recall"] = found / len(case.relevant)
    if answer is not None and case.answer:
        a = answer.lower()
        out["answer_match"] = sum(x.lower() in a for x in case.answer) / len(case.answer)
    return out


def ndcg_at_k(ranked: list[str], relevance: dict[str, int], k: int = 10) -> float:
    """Normalised discounted cumulative gain: rewards relevant ids near the top,
    more so for higher grades. Gain is the grade itself, as in trec_eval, so
    scores are comparable with published BEIR results."""

    def dcg(grades: list[int]) -> float:
        return sum(g / math.log2(i + 2) for i, g in enumerate(grades[:k]))

    ideal = dcg(sorted(relevance.values(), reverse=True))
    return dcg([relevance.get(d, 0) for d in ranked]) / ideal if ideal else 0.0


def recall_at_k(ranked: list[str], relevance: dict[str, int], k: int = 100) -> float:
    """Share of the relevant ids found in the top ``k``."""
    wanted = {d for d, grade in relevance.items() if grade > 0}
    return len(wanted & set(ranked[:k])) / len(wanted) if wanted else 0.0


def evaluate(pipeline: Pipeline, cases: list[Case], generate: bool = False) -> dict[str, float]:
    """Mean metrics over the cases. ``generate=True`` also runs generation and
    verification and scores the answers (slower, needs a real LLM to mean much)."""
    rows = []
    for c in cases:
        if generate:
            ans = pipeline.ask(c.question)
            row = score_case(ans.hits, c, ans.text)
            if ans.supported is not None:
                row["supported"] = float(ans.supported)
        else:
            row = score_case(pipeline.retrieve(c.question), c)
        rows.append(row)
    keys = sorted({k for r in rows for k in r})
    return {k: round(sum(r.get(k, 0.0) for r in rows) / len(rows), 4) for k in keys} if rows else {}


def compare(configs: dict[str, dict[str, Any]], cases: list[Case],
            setup: Callable[[Pipeline], Pipeline], generate: bool = False,
            **pipeline_kwargs: Any) -> dict[str, dict[str, float]]:
    """Build one pipeline per named config with the same ``setup`` (adding the
    same sources) and evaluate each on the same cases."""
    results = {}
    for name, cfg in configs.items():
        p = setup(Pipeline.from_config(cfg, **pipeline_kwargs))
        results[name] = evaluate(p, cases, generate=generate)
    return results


def format_table(results: dict[str, dict[str, float]]) -> str:
    metrics = sorted({m for r in results.values() for m in r})
    head = "| config | " + " | ".join(metrics) + " |"
    sep = "|---|" + "---|" * len(metrics)
    lines = [head, sep]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r.get(m, 0):.3f}" for m in metrics) + " |")
    return "\n".join(lines)
