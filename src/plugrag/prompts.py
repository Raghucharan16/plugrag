"""Prompt templates. Every prompt that carries retrieved text uses the same
``Context:`` / ``Question:`` layout so offline stand-ins can parse it."""

from __future__ import annotations


def context_block(texts: list[str]) -> str:
    return "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))


def answer(question: str, contexts: list[str]) -> str:
    return (
        "Answer the question using only the context. Cite sources like [1]. "
        "If the context does not contain the answer, say \"I don't know.\"\n\n"
        f"Context:\n{context_block(contexts)}\n\n"
        f"Question: {question.strip()}\n"
        "Answer:"
    )


def hyde(question: str, chars: int) -> str:
    return (
        f"Write a passage of about {chars} characters that directly answers the question, "
        "as it would appear in a reference document. Output only the passage.\n\n"
        f"Question: {question.strip()}\n"
    )


def rewrite(question: str) -> str:
    return (
        "Rewrite the question as one search query that is more specific and spells out details the "
        "question leaves implicit. Keep its meaning. Output only the rewritten query.\n\n"
        f"Question: {_one_line(question)}\n"
    )


def step_back(question: str) -> str:
    return (
        "Write one broader, more general question whose answer gives the background needed for the "
        "question below. Output only the broader question.\n\n"
        f"Question: {_one_line(question)}\n"
    )


def decompose(question: str, max_queries: int) -> str:
    return (
        f"Split the question into 2 to {max_queries} simpler questions that can each be searched on "
        "their own and together cover it. If it is already simple, repeat it unchanged. "
        "Output one question per line and nothing else.\n\n"
        f"Question: {_one_line(question)}\n"
    )


def text_to_sql(question: str, schema: str, error: tuple[str, str] | None = None) -> str:
    retry = f"Your previous query failed.\nQuery: {error[0]}\nError: {error[1]}\n\n" if error else ""
    return (
        "Write one SQLite SELECT query that answers the question using only these tables. "
        "Output only the SQL. If the tables cannot answer the question, output only NONE.\n\n"
        f"{schema}\n\n{retry}"
        f"Question: {_one_line(question)}\n"
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())


def relevance(question: str, passage: str) -> str:
    return (
        "Is the context relevant to the question? Reply with exactly 'yes' or 'no'.\n\n"
        f"Context:\n{passage}\n\n"
        f"Question: {question.strip()}\n"
    )


def grounded(question: str, answer_text: str, contexts: list[str]) -> str:
    return (
        "Is every claim in the answer supported by the context? Reply with exactly 'yes' or 'no'.\n\n"
        f"Context:\n{context_block(contexts)}\n\n"
        f"Question: {question.strip()}\n"
        f"Answer to check: {answer_text.strip()}\n"
    )


def rerank_score(question: str, passage: str) -> str:
    return (
        "Rate from 0 to 10 how useful the context is for answering the question. "
        "Reply with the number only.\n\n"
        f"Context:\n{passage}\n\n"
        f"Question: {question.strip()}\n"
    )


def document_title(text: str) -> str:
    return (
        "Give a short descriptive title (max 10 words) for this document. Output only the title.\n\n"
        f"Context:\n{text[:4000]}\n\nQuestion: title\n"
    )
