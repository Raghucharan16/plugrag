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
