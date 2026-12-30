"""plugrag: plug-and-play RAG where every technique is a swappable, measurable plugin."""

from . import chunkers, context, retrievers, sources, stages, text2sql  # noqa: F401  (register plugins)
from .core import Answer, Chunk, Document, Hit
from .evaluate import Case, compare, evaluate, format_table, load_cases
from .models import ExtractiveLLM, HashingEmbedder, OpenAICompatibleLLM, SentenceTransformerEmbedder
from .pipeline import DEFAULT_CONFIG, Pipeline
from .registry import available, register

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_CONFIG", "Answer", "Case", "Chunk", "Document", "ExtractiveLLM", "HashingEmbedder", "Hit",
    "OpenAICompatibleLLM", "Pipeline", "SentenceTransformerEmbedder", "available", "compare", "evaluate",
    "format_table", "load_cases", "register",
]
