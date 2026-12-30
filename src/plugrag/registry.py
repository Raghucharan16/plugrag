"""Name -> plugin registry, so pipelines can be described as plain config.

    @register("retriever", "bm25")
    class BM25Retriever: ...

    build("retriever", {"name": "bm25", "k1": 1.2}, deps)
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

STAGES = ("source", "chunker", "query", "retriever", "reranker", "context", "generator", "verifier")

_REGISTRY: dict[str, dict[str, type]] = {stage: {} for stage in STAGES}


def register(stage: str, name: str) -> Callable[[type], type]:
    if stage not in _REGISTRY:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")

    def deco(cls: type) -> type:
        if name in _REGISTRY[stage]:
            raise ValueError(f"{stage} plugin {name!r} is already registered")
        _REGISTRY[stage][name] = cls
        return cls

    return deco


def available(stage: str | None = None) -> dict[str, list[str]]:
    stages = [stage] if stage else list(STAGES)
    return {s: sorted(_REGISTRY[s]) for s in stages}


def build(stage: str, spec: str | dict[str, Any], deps: dict[str, Any]) -> Any:
    """Instantiate a plugin from ``"name"`` or ``{"name": ..., **options}``.

    ``deps`` holds shared objects (``embedder``, ``llm``). They are passed only to
    constructors that declare a parameter of that name, so a plugin asks for what
    it needs and nothing else.
    """
    if isinstance(spec, str):
        spec = {"name": spec}
    options = dict(spec)
    name = options.pop("name")
    try:
        cls = _REGISTRY[stage][name]
    except KeyError:
        raise ValueError(
            f"no {stage} plugin named {name!r}; available: {sorted(_REGISTRY[stage])}"
        ) from None
    params = inspect.signature(cls).parameters
    for dep, value in deps.items():
        if dep in params and dep not in options:
            options[dep] = value
    # nested specs, e.g. fusion retriever wrapping two retrievers
    for key, value in list(options.items()):
        if key in params and isinstance(value, dict) and "stage" in value:
            sub = dict(value)
            options[key] = build(sub.pop("stage"), sub, deps)
    return cls(**options)
