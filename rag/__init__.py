"""RAG -- the application layer that composes `datastores` and `llm`.

REQUIRES:   datastores/ (Postgres read + Redis), llm/ (embed + chat)
PROVIDES:   RAGPipeline, RAGConfig, Answer
DELETE IF:  never. This is the query flow the rest of the project exists for.

    from datastores import Datastores
    from llm import LLM
    from rag import RAGConfig, RAGPipeline
    from rag.cache import QACache
    from rag.reranker import NullReranker

    with Datastores.from_env() as stores, LLM.from_env() as model:
        pipeline = RAGPipeline(
            stores, model, RAGConfig.from_env(),
            cache=QACache(stores.redis), reranker=NullReranker(),
        )
        result = pipeline.ask("What is the depreciation policy?")
        print(result.answer)
"""

from __future__ import annotations

from .config import RAGConfig
from .pipeline import Answer, RAGPipeline

__all__ = ["RAGPipeline", "RAGConfig", "Answer"]
