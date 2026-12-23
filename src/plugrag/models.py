"""Embedders and LLM clients.

Offline defaults (``HashingEmbedder``, ``ExtractiveLLM``) need no downloads or
API keys, so every pipeline runs and is testable out of the box. Swap in real
models for real quality.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class HashingEmbedder:
    """Bag of words + character trigrams, hashed into a fixed-size vector.

    Not semantic, but deterministic and dependency-free. Good for tests and as a
    baseline that real embedders should beat.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feature: str) -> int:
        return int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=4).digest(), "little") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in tokenize(text):
                out[i, self._bucket(tok)] += 1.0
                padded = f"#{tok}#"
                for j in range(len(padded) - 2):
                    out[i, self._bucket(padded[j : j + 3])] += 0.3
        return _normalise(out)


class SentenceTransformerEmbedder:
    """Any sentence-transformers model. ``pip install plugrag[st]``."""

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


class OpenAICompatibleLLM:
    """Chat completions over HTTP: OpenAI, Ollama, vLLM, LM Studio, Groq, ...

    For Ollama: ``OpenAICompatibleLLM("llama3.1", base_url="http://localhost:11434/v1")``.
    """

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key: str | None = None, temperature: float = 0.0, timeout: float = 60):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)["choices"][0]["message"]["content"].strip()


class ExtractiveLLM:
    """A stand-in "LLM" that answers by picking the context sentence with the
    most word overlap with the question. Lets pipelines run offline; techniques
    that need real reasoning (HyDE, LLM grading) degrade gracefully with it."""

    def complete(self, prompt: str) -> str:
        question = _section(prompt, "Question:")
        context = _section(prompt, "Context:")
        ctx_tokens = set(tokenize(context))
        if "Reply with exactly 'yes' or 'no'" in prompt:
            m = re.search(r"^Answer to check:[ \t]*(.*)$", prompt, re.M)
            claim = set(tokenize(m.group(1) if m else question))
            if not claim:
                return "no"
            return "yes" if len(claim & ctx_tokens) / len(claim) >= 0.5 else "no"
        if "Rate from 0 to 10" in prompt:
            q = set(tokenize(question))
            return str(round(10 * len(q & ctx_tokens) / max(len(q), 1)))
        if not context:
            return question
        q = set(tokenize(question))
        sentences = [re.sub(r"^\[\d+\]\s*", "", s).strip()
                     for s in re.split(r"(?<=[.!?])\s+|\n+", context) if s.strip()]
        sentences = [s for s in sentences if s]
        if not sentences:
            return "I don't know."
        best = max(sentences, key=lambda s: len(q & set(tokenize(s))))
        return best if q & set(tokenize(best)) else "I don't know."


def _section(prompt: str, header: str) -> str:
    """Parse the prompts built by ``plugrag.prompts``: ``Context:`` runs until the
    ``Question:`` line, ``Question:`` is a single line."""
    if header == "Context:":
        m = re.search(r"^Context:\n(.*?)\n\nQuestion:", prompt, re.S | re.M)
    else:
        m = re.search(r"^Question:[ \t]*(.*)$", prompt, re.M)
    return m.group(1).strip() if m else ""
