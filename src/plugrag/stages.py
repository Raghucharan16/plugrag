"""Query transforms (ch. 5, 6), rerankers (ch. 13), generation, and
verification (ch. 3, Reliable RAG)."""

from __future__ import annotations

import re

from . import prompts
from .core import LLM, Hit
from .registry import register

# ---- query transforms --------------------------------------------------------


@register("query", "identity")
class Identity:
    def transform(self, query: str) -> list[str]:
        return [query]


@register("query", "hyde")
class HyDE:
    """Ch. 6: Hypothetical Document Embedding.

    Questions and answers look different ("What causes X?" vs "X is caused
    by..."), so search with an LLM-written *hypothetical answer* instead of the
    question. Its facts may be wrong, but its wording sits close to real
    answering passages. ``keep_original`` also searches with the question.
    """

    def __init__(self, llm: LLM, chars: int = 500, keep_original: bool = True):
        self.llm = llm
        self.chars = chars
        self.keep_original = keep_original

    def transform(self, query: str) -> list[str]:
        doc = self.llm.complete(prompts.hyde(query, self.chars)).strip()
        return ([query] if self.keep_original else []) + ([doc] if doc else [])


_LIST_MARKER = re.compile(
    r"^(?:[-*\u2022]|\(?\d+[.)]|(?:sub-?|search |rewritten )?(?:query|question)\s*\d*\s*[:.])\s+", re.I
)


def parse_queries(reply: str, limit: int) -> list[str]:
    """Read one query per line from an LLM reply, tolerating the usual extras:
    numbering, bullets, quotes, a "Here are the questions:" lead-in, repeats."""
    out: list[str] = []
    seen: set[str] = set()
    for line in reply.splitlines():
        q = _LIST_MARKER.sub("", line.replace("**", "").strip()).strip("\"'` ")
        if not q or q.endswith(":") or q.lower() in seen:
            continue
        seen.add(q.lower())
        out.append(q)
    return out[:limit]


def _with_original(query: str, new: list[str], keep: bool) -> list[str]:
    """Never return nothing: a failed transform falls back to the question."""
    return [query] + [q for q in new if q != query] if keep or not new else new


@register("query", "rewrite")
class Rewrite:
    """Ch. 5: make a vague question more specific before searching.

    The rewrite replaces the question for retrieval only; reranking and
    generation still see what the user asked. ``keep_original`` searches with
    both, which protects against a rewrite that drifts off topic.
    """

    def __init__(self, llm: LLM, keep_original: bool = False):
        self.llm = llm
        self.keep_original = keep_original

    def transform(self, query: str) -> list[str]:
        new = parse_queries(self.llm.complete(prompts.rewrite(query)), 1)
        return _with_original(query, new, self.keep_original)


@register("query", "step_back")
class StepBack:
    """Ch. 5: also search with a broader question, to fetch the background a
    specific question depends on. The original finds the direct evidence, so it
    is kept by default."""

    def __init__(self, llm: LLM, keep_original: bool = True):
        self.llm = llm
        self.keep_original = keep_original

    def transform(self, query: str) -> list[str]:
        new = parse_queries(self.llm.complete(prompts.step_back(query)), 1)
        return _with_original(query, new, self.keep_original)


@register("query", "decompose")
class Decompose:
    """Ch. 5: split a multi-part question into sub-queries, one search each.

    If one part dominates the results, try ``"merge": "interleave"``, which
    gives every sub-query a share of the final ``k``. Read ``recall``, not
    ``hit_rate``, to see whether all parts were covered.
    """

    def __init__(self, llm: LLM, max_queries: int = 4, keep_original: bool = True):
        if max_queries < 2:
            raise ValueError("max_queries must be at least 2")
        self.llm = llm
        self.max_queries = max_queries
        self.keep_original = keep_original

    def transform(self, query: str) -> list[str]:
        new = parse_queries(self.llm.complete(prompts.decompose(query, self.max_queries)), self.max_queries)
        return _with_original(query, new, self.keep_original)


# ---- rerankers ----------------------------------------------------------------


@register("reranker", "none")
class NoRerank:
    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        return hits[:k]


@register("reranker", "cross_encoder")
class CrossEncoderReranker:
    """Ch. 13: score each (question, chunk) pair jointly with a cross-encoder.
    Slower than the first-stage retriever, so it only sees the top candidates.
    ``pip install plugrag[st]``."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self._model.predict([(query, h.chunk.text) for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda p: -float(p[1]))
        return [Hit(h.chunk, float(s)) for h, s in ranked[:k]]


@register("reranker", "llm")
class LLMReranker:
    """Ch. 13: ask the LLM to rate each candidate 0-10 and sort by that.
    Ties keep the retriever's order."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def _score(self, query: str, text: str) -> float:
        m = re.search(r"\d+(?:\.\d+)?", self.llm.complete(prompts.rerank_score(query, text)))
        return min(float(m.group()), 10.0) if m else 0.0

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        scored = [Hit(h.chunk, self._score(query, h.chunk.text)) for h in hits]
        return sorted(scored, key=lambda h: -h.score)[:k]  # sorted() is stable


# ---- generation ---------------------------------------------------------------


@register("generator", "llm")
class LLMGenerator:
    def __init__(self, llm: LLM):
        self.llm = llm

    def generate(self, query: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know."
        return self.llm.complete(prompts.answer(query, [h.chunk.text for h in hits]))


# ---- verification -------------------------------------------------------------


def _yes(reply: str) -> bool:
    return reply.strip().lower().lstrip("*'\" ").startswith("yes")


@register("verifier", "none")
class NoVerify:
    def filter_hits(self, query: str, hits: list[Hit]) -> list[Hit]:
        return hits

    def check(self, query: str, answer: str, hits: list[Hit]) -> bool | None:  # type: ignore[override]
        return None


@register("verifier", "reliable")
class ReliableRAG:
    """Ch. 3: verify before and after generating.

    1. Grade every retrieved chunk for relevance and drop the irrelevant ones,
       so the model is not handed distractors.
    2. Check the answer is grounded in the remaining chunks; the pipeline marks
       unsupported answers (``Answer.supported = False``).
    """

    def __init__(self, llm: LLM, grade_hits: bool = True, check_answer: bool = True):
        self.llm = llm
        self.grade_hits = grade_hits
        self.check_answer = check_answer

    def filter_hits(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not self.grade_hits:
            return hits
        return [h for h in hits if _yes(self.llm.complete(prompts.relevance(query, h.chunk.text)))]

    def check(self, query: str, answer: str, hits: list[Hit]) -> bool | None:  # type: ignore[override]
        if not self.check_answer:
            return None
        if not hits:
            return False
        return _yes(self.llm.complete(prompts.grounded(query, answer, [h.chunk.text for h in hits])))
